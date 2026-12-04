"""Covariance-aware PnP: a camera pose from landmarks with their covariances and a motion prior.

Nothing here commits state; the proposal carries a ``reason`` for rejection diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import numpy.typing as npt

from .camera import Camera
from .frames import Config
from .motion import as_pixels, rotation_from_vector, vector_from_rotation
from .rigid import LOCAL_FRAME_ID, Rigid, skew

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]


@dataclass(frozen=True, slots=True)
class PoseProposal:
    """A camera pose with inliers gated by the Mahalanobis distance of each residual."""

    accepted: bool
    reason: str
    pose: Rigid | None = None
    inliers: BoolArray | None = None
    median_residual_px: float = float("nan")
    median_mahalanobis: float = float("nan")
    median_depth: float = float("nan")
    mahalanobis2: FloatArray | None = None  # squared distance of every association
    image_sigma_px: float = float("inf")  # largest pose-induced pixel sigma over the image
    prior_share: float = 0.0  # share of the posterior pose information supplied by the prior
    # Smallest eigenvalue of the posterior pose information and the share of its
    # eigenvector that is rotation: which direction, and of what kind, the frame does not
    # determine.  1.0 means the weak direction is pure rotation, 0.0 pure translation.
    weakest_information: float = float("nan")
    weakest_rotation_share: float = float("nan")


def centre_jacobian(rotation: FloatArray, translation: FloatArray) -> FloatArray:
    """``A = d(phi, dc) / d(phi, tau)`` for a ``T_CL`` pose ``(R, t)``, centre ``c = -R^T t``.

    The pose fit perturbs ``R <- exp(phi) R``, ``t <- t + tau``; to first order
    ``c' = -R^T exp(-phi) (t + tau) = c - R^T [t]x phi - R^T tau``, so
    ``A = [[I, 0], [-R^T [t]x, -R^T]]``.  A covariance of ``(phi, tau)`` maps to the
    orientation / camera-centre covariance as ``A Sigma A^T``.
    """
    jacobian = np.zeros((6, 6))
    jacobian[:3, :3] = np.eye(3)
    jacobian[3:, :3] = -rotation.T @ skew(np.asarray(translation, np.float64))
    jacobian[3:, 3:] = -rotation.T
    return jacobian


@dataclass(frozen=True, slots=True)
class PosePrior:
    """A Gaussian prior on a camera's orientation and centre.

    ``pose`` is the predicted ``T_CL``.  ``rotation_sigma`` [rad per axis] is the
    predicted orientation's error, as the left perturbation ``exp(phi) R``;
    ``centre_sigma`` [map units per axis] is the predicted camera *centre*'s error,
    ``c = -R^T t`` in the local frame.  Both are *measured* prediction errors of the motion
    model (see ``Estimator._prior``: the centre distance and turn by which the one-step
    prediction missed), not tuning constants.  The information is diagonal in
    ``(phi, dc)`` because the model says nothing about correlations between the six
    directions beyond what the image supplies.

    The prior is expressed in those quantities, not in ``t``: ``t = -R c`` mixes the
    orientation with the distance to the local origin, so a prior on ``t`` with a
    centre-sized sigma would make the rotation stiffness depend on where the map's origin
    happens to be (``|t|`` of 10 map units inflated it ~40x).

    The pose fit perturbs ``R <- exp(phi) R``, ``t <- t + tau``.  Then
    ``c' = -R^T exp(-phi) (t + tau) = c - R^T [t]x phi - R^T tau`` to first order, i.e.::

        (phi, dc) = A (phi, tau),    A = [[I, 0], [-R^T [t]x, -R^T]],
        A^-1 = [[I, 0], [-[t]x, -R]],

    evaluated at the current pose.  The fit's information is ``A^T diag(sigma_r^-2 I,
    sigma_c^-2 I) A`` and its offset is ``A^-1 e`` for the residual
    ``e = (log(R_p R^T), c_p - c)`` that takes the current pose onto the prior, so that
    ``offset^T information offset = e^T diag(.) e`` exactly and the offset shrinks by the
    step, ``A^-1 e(delta) = A^-1 e - delta``, to first order.
    """

    pose: Rigid
    rotation_sigma: float
    centre_sigma: float

    def __post_init__(self) -> None:
        if not (np.isfinite(self.rotation_sigma) and self.rotation_sigma > 0.0):
            raise ValueError("rotation_sigma must be finite and positive")
        if not (np.isfinite(self.centre_sigma) and self.centre_sigma > 0.0):
            raise ValueError("centre_sigma must be finite and positive")

    def information(self, rotation: FloatArray, translation: FloatArray) -> FloatArray:
        """The prior's 6x6 information in the fit's ``(phi, tau)`` at the given pose."""
        diagonal = np.concatenate(
            (np.full(3, 1.0 / self.rotation_sigma**2), np.full(3, 1.0 / self.centre_sigma**2))
        )
        jacobian = centre_jacobian(rotation, translation)
        return np.asarray(jacobian.T @ (diagonal[:, None] * jacobian), np.float64)

    def offset(self, rotation: FloatArray, translation: FloatArray) -> FloatArray:
        """The ``(phi, tau)`` that moves the pose onto the prior: ``A^-1 e``."""
        phi = vector_from_rotation(self.pose.R @ rotation.T)
        centre = -rotation.T @ translation
        dc = self.pose.origin_in_target() - centre
        tau = -skew(np.asarray(translation, np.float64)) @ phi - rotation @ dc
        return np.concatenate((phi, tau))


def pose_residuals(
    rotation: FloatArray,
    translation: FloatArray,
    points: FloatArray,
    covariances: FloatArray,
    pixels: FloatArray,
    camera: Camera,
    pixel_sigma: float,
) -> tuple[FloatArray, FloatArray, FloatArray, BoolArray]:
    """Whitened residuals, squared Mahalanobis distances, whitened 2x6 Jacobians and validity.

    The residual ``r = u - pi(K (R X + t))`` has covariance
    ``S = J_X Sigma_X J_X^T + sigma^2 I`` with ``J_X = J_pi R``.  With the
    closed-form Cholesky factor ``S = C C^T`` the whitened residual is ``C^-1 r``
    (so ``|C^-1 r|^2 = r^T S^-1 r``).  Pose perturbation: ``R <- exp(phi) R``,
    ``t <- t + tau``.  Points behind the camera or with a non-finite ``S`` are
    invalid: zero whitened rows and infinite distance.
    """
    p = points @ rotation.T
    xc = p + translation
    z = xc[:, 2]
    zs = np.where(z > 1e-9, z, 1.0)
    projected, j_pi = camera.linearize(xc, zs)
    r = pixels - projected
    j_x = j_pi @ rotation
    s = j_x @ covariances @ np.transpose(j_x, (0, 2, 1)) + pixel_sigma**2 * np.eye(2)
    a, b, c = s[:, 0, 0], s[:, 0, 1], s[:, 1, 1]
    with np.errstate(invalid="ignore", divide="ignore"):
        l11 = np.sqrt(a)
        l21 = b / l11
        l22 = np.sqrt(c - l21 * l21)
    valid = (
        (z > 1e-9)
        & np.isfinite(l11)
        & np.isfinite(l22)
        & (l11 > 0)
        & (l22 > 0)
        & np.all(np.isfinite(r), axis=1)
    )
    l11, l21, l22 = np.where(valid, l11, 1.0), np.where(valid, l21, 0.0), np.where(valid, l22, 1.0)
    c_inv = np.zeros((points.shape[0], 2, 2))
    c_inv[:, 0, 0] = 1.0 / l11
    c_inv[:, 1, 0] = -l21 / (l11 * l22)
    c_inv[:, 1, 1] = 1.0 / l22
    j_pose = np.concatenate((j_pi @ skew(p), -j_pi), axis=2)  # d r / d (phi, tau)
    rw = np.einsum("nij,nj->ni", c_inv, np.where(valid[:, None], r, 0.0))
    jw = c_inv @ np.where(valid[:, None, None], j_pose, 0.0)
    d2 = np.where(valid, np.sum(rw * rw, axis=1), np.inf)
    return rw, d2, jw, valid


def refine_pose(
    pose: Rigid,
    points: FloatArray,
    covariances: FloatArray,
    pixels: FloatArray,
    camera: Camera,
    config: Config,
    iterations: int = 12,
    prior: PosePrior | None = None,
) -> tuple[Rigid, FloatArray]:
    """Motion-only refinement: robust IRLS on image residuals plus an optional prior.

    With ``prior`` the estimate is the maximum a posteriori pose: it minimises the
    robust image cost plus ``|phi / sigma_r|^2 + |dc / sigma_c|^2`` where ``(phi, dc)`` is
    the orientation and camera-centre offset from the current pose to the prior
    (Gaussian, measured sigmas; see :class:`PosePrior`).  This is what
    makes a pose determined even when some direction is weakly observed: the image
    information and the prior information add, and the prior fills only the directions
    the image leaves empty.  Without a prior the behaviour is the plain image fit.

    Returns the refined pose and the final squared Mahalanobis distances.
    """
    rotation, translation = pose.R.copy(), pose.t.copy()
    huber = np.sqrt(config.chi2_2dof)
    damping = 1e-4

    def cost(d2: FloatArray) -> float:
        d = np.sqrt(np.minimum(d2, 1e12))
        return float(np.sum(np.where(d <= huber, d2, 2.0 * huber * d - huber**2)))

    def penalty(r: FloatArray, t: FloatArray) -> float:
        if prior is None:
            return 0.0
        offset = prior.offset(r, t)
        return float(offset @ prior.information(r, t) @ offset)

    rw, d2, jw, front = pose_residuals(
        rotation, translation, points, covariances, pixels, camera, config.pixel_sigma_px
    )
    current = cost(d2) + penalty(rotation, translation)
    for _ in range(iterations):
        d = np.sqrt(np.minimum(d2, 1e12))
        weight = np.where(front, np.where(d <= huber, 1.0, huber / np.maximum(d, 1e-12)), 0.0)
        h = np.einsum("n,nki,nkj->ij", weight, jw, jw)
        g = np.einsum("n,nki,nk->i", weight, jw, rw)
        if prior is not None:
            # The offset shrinks by the step (r_p(pose + delta) = r_p - delta), so the
            # prior enters the gradient with the opposite sign to the image residual.
            lam = prior.information(rotation, translation)
            h = h + lam
            g = g - lam @ prior.offset(rotation, translation)
        try:
            # rw(delta) ~ rw + Jw delta  =>  delta = -(Jw^T W Jw + Lambda)^-1 (...)
            step = -np.linalg.solve(h + damping * np.diag(np.diag(h) + 1e-12), g)
        except np.linalg.LinAlgError:
            break
        trial_r = rotation_from_vector(step[:3]) @ rotation
        trial_t = translation + step[3:]
        t_rw, t_d2, t_jw, t_front = pose_residuals(
            trial_r, trial_t, points, covariances, pixels, camera, config.pixel_sigma_px
        )
        trial = cost(t_d2) + penalty(trial_r, trial_t)
        if trial < current:
            rotation, translation, rw, d2, jw, front, current = (
                trial_r,
                trial_t,
                t_rw,
                t_d2,
                t_jw,
                t_front,
                trial,
            )
            damping *= 0.3
            if float(np.linalg.norm(step)) < 1e-10:
                break
        else:
            damping *= 10.0
            if damping > 1e6:
                break
    refined = Rigid(source=pose.source, target=pose.target, R=rotation, t=translation)
    return refined, d2


def pose_information(
    pose: Rigid,
    points: FloatArray,
    covariances: FloatArray,
    pixels: FloatArray,
    camera: Camera,
    config: Config,
) -> FloatArray:
    """Whitened Gauss-Newton information ``J^T J`` (6x6) of a pose's image residuals."""
    _, _, jacobian, front = pose_residuals(
        pose.R, pose.t, points, covariances, pixels, camera, config.pixel_sigma_px
    )
    return np.asarray(np.einsum("nki,nkj->ij", jacobian[front], jacobian[front]), np.float64)


def pose_image_sigma(
    pose: Rigid,
    points: FloatArray,
    covariances: FloatArray,
    pixels: FloatArray,
    camera: Camera,
    config: Config,
    information: FloatArray | None = None,
) -> float:
    """How well a pose is determined, in pixels: its uncertainty seen at its observations.

    The pose covariance is the inverse of the pose information: ``sum J^T J`` over the
    whitened residual Jacobians of the inliers (Gauss-Newton, the same model the fit
    used), plus the prior information when the pose was estimated with one.  It is
    propagated to the *observed* pixels and the largest standard deviation returned.
    A measurement is valid if it determines what it measures: evaluating over a
    synthetic full-image grid (the previous rule) punished a frame whose inliers cover
    part of the image for the directions it never observed - a test recording rejected frames
    with 111 inliers at 1.4 px median residual because an unobserved 92 % of the grid
    reached 2.0 px.  What the unobserved directions owe the *map* is the translation
    test's question (camera-centre sigma against the map's own relative precision),
    decided separately in :func:`pnp_pose`.
    """
    _, _, jacobian, front = pose_residuals(
        pose.R, pose.t, points, covariances, pixels, camera, config.pixel_sigma_px
    )
    if information is None:
        information = np.einsum("nki,nkj->ij", jacobian[front], jacobian[front])
    try:
        covariance = np.linalg.inv(information)
    except np.linalg.LinAlgError:
        return float("inf")
    # Exact points, unit pixel sigma: the "whitened" Jacobian is the pixel Jacobian itself.
    _, _, pixel_jacobian, _ = pose_residuals(
        pose.R,
        pose.t,
        points[front],
        np.zeros((int(np.count_nonzero(front)), 3, 3)),
        pixels[front],
        camera,
        1.0,
    )
    image_cov = np.einsum("nki,ij,nlj->nkl", pixel_jacobian, covariance, pixel_jacobian)
    return float(np.sqrt(np.linalg.eigvalsh(image_cov)[:, -1].max()))


def pnp_pose(
    local_points: npt.ArrayLike,
    covariances: npt.ArrayLike,
    pixels: npt.ArrayLike,
    camera: Camera,
    frame_id: int,
    config: Config,
    prior: PosePrior | None = None,
) -> PoseProposal:
    """Covariance-aware PnP with an optional motion-model prior.

    Hypotheses: a RANSAC AP3P solution (pixel threshold three times the gate,
    because uncertain landmarks reproject with more than pixel noise) and the
    motion-model ``prior``.  Each is refined by :func:`refine_pose` on the image alone;
    inliers have squared Mahalanobis distance ``<= chi2_2dof``, and the hypothesis with
    the most inliers wins.  When a prior is given the winning pose is then re-solved as
    its maximum a posteriori estimate on the gated inliers, and the determinacy gate
    uses the *posterior* information, so the prior decides only the directions the
    image leaves undetermined.  A rejected proposal still carries every measured
    quantity, so the reason is auditable downstream.
    """
    objects = np.asarray(local_points, np.float64)
    cov = np.asarray(covariances, np.float64)
    image = as_pixels(pixels, "pixels")
    n = objects.shape[0]
    if objects.shape != (image.shape[0], 3) or cov.shape != (n, 3, 3):
        raise ValueError("points (N,3), covariances (N,3,3) and pixels (N,2) must match")
    if n < config.pnp_min_inliers:
        return PoseProposal(False, "too few associations")
    hypotheses: list[Rigid] = []
    ok, rvec, tvec, idx = cv2.solvePnPRansac(
        objects,
        image,
        camera.K,
        None,
        flags=cv2.SOLVEPNP_AP3P,
        iterationsCount=1000,
        reprojectionError=3.0 * config.reprojection_gate_px,
        confidence=0.9999,
    )
    if ok and rvec is not None and idx is not None and len(idx) >= 4:
        hypotheses.append(
            Rigid(
                source=LOCAL_FRAME_ID,
                target=frame_id,
                R=rotation_from_vector(rvec),
                t=np.asarray(tvec, np.float64).reshape(3),
            )
        )
    if prior is not None:
        hypotheses.append(
            Rigid(source=LOCAL_FRAME_ID, target=frame_id, R=prior.pose.R, t=prior.pose.t)
        )
    if not hypotheses:
        return PoseProposal(False, "no PnP hypothesis")
    best: tuple[int, Rigid, FloatArray] | None = None
    for hypothesis in hypotheses:
        pose, d2 = refine_pose(hypothesis, objects, cov, image, camera, config)
        count = int(np.count_nonzero(d2 <= config.chi2_2dof))
        if best is None or count > best[0]:
            best = (count, pose, d2)
    assert best is not None
    count, pose, d2 = best
    if count < config.pnp_min_inliers:
        return PoseProposal(False, "too few PnP inliers")
    # Final least-squares refit on the gated inlier set only, then re-gate all associations.
    gated = d2 <= config.chi2_2dof
    pose, _ = refine_pose(pose, objects[gated], cov[gated], image[gated], camera, config)
    if prior is not None:
        # Maximum a posteriori pose: the image term is unchanged, the prior term fills
        # the directions the image does not constrain.  Re-gate at the posterior pose.
        pose, _ = refine_pose(
            pose, objects[gated], cov[gated], image[gated], camera, config, prior=prior
        )
    _, d2, _, _ = pose_residuals(pose.R, pose.t, objects, cov, image, camera, config.pixel_sigma_px)
    inliers = d2 <= config.chi2_2dof
    if np.count_nonzero(inliers) < config.pnp_min_inliers:
        return PoseProposal(False, "too few PnP inliers")
    information = pose_information(
        pose, objects[inliers], cov[inliers], image[inliers], camera, config
    )
    prior_share = 0.0
    if prior is not None:
        lam = prior.information(pose.R, pose.t)
        information = information + lam
        prior_share = float(np.trace(lam) / max(np.trace(information), 1e-300))
    eigenvalues, eigenvectors = np.linalg.eigh(information)
    weakest = eigenvectors[:, 0]
    weakest_information = float(eigenvalues[0])
    weakest_rotation_share = float(np.sum(weakest[:3] ** 2))
    # Image-only covariance, in the same parameter units as the information.  A singular
    # direction is inverted with a tiny floor, so its variance stays enormous and the
    # acceptance test below sees it as undetermined instead of dividing by zero.
    with np.errstate(divide="ignore"):
        inverse_values = 1.0 / np.maximum(eigenvalues, 1e-12)
    covariance = (eigenvectors * inverse_values) @ eigenvectors.T
    # The translation the gate asks about is the camera *centre* (where the camera is
    # relative to the landmarks), not the parameter ``t = -R c``: ``tau`` carries the
    # rotation uncertainty times the distance to the map origin (``-[t]x phi``), so its
    # sigma grew with the gauge (0.005 near the origin, 2.85 at |t| = 6620 for the same
    # frame) and rejected frames for where the origin happened to be.
    jacobian = centre_jacobian(pose.R, pose.t)
    centre_covariance = (jacobian @ covariance @ jacobian.T)[3:, 3:]
    translation_sigma = float(np.sqrt(max(np.linalg.eigvalsh(centre_covariance)[-1], 0.0)))
    image_sigma = pose_image_sigma(
        pose,
        objects[inliers],
        cov[inliers],
        image[inliers],
        camera,
        config,
        information=information,
    )
    cam = objects @ pose.R.T + pose.t
    projected, front = camera.project_safe(cam)
    pixel_error = np.full(n, np.inf)
    pixel_error[front] = np.linalg.norm(projected[front] - image[front], axis=1)
    # What makes a pose acceptable is that it is as precise as the map it updates, not
    # that every direction projects to under one pixel.  The weakest direction measured on
    # a test recording is *always* translation (rotation share 0.00 at p10, p50 and p90 over 139
    # frames) - the forward motion trades against landmark depth, which the map itself only
    # knows to ``max_relative_sigma``.  So the translation test is the map's own precision
    # (camera-centre sigma ``<= max_relative_sigma * median_depth``).  Orientation is judged
    # by what it does to the image: ``image_sigma``, the pose covariance propagated to the
    # inliers' pixels, must stay within ``pose_sigma_factor`` tracking pixels.  The marginal
    # rotation sigma is not that test: with a narrow field of view a rotation and a
    # translation move the image almost alike, so the rotation marginal (translation free)
    # is large for poses that predict every pixel - measured on a test recording, relocalised frames
    # with image_sigma 0.17-0.25 px were rejected as "rotation undetermined" for 370 frames.
    maximum_image = config.pose_sigma_factor * config.pixel_sigma_px
    accepted = (
        image_sigma <= maximum_image
        and translation_sigma <= config.max_relative_sigma * float(np.median(cam[inliers, 2]))
    )
    return PoseProposal(
        accepted,
        "accepted"
        if accepted
        else (
            "pose undetermined in the image"
            if image_sigma > maximum_image
            else "translation undetermined for the map precision"
        ),
        pose=pose,
        inliers=inliers,
        median_residual_px=float(np.median(pixel_error)),  # over all associations, not only inliers
        median_mahalanobis=float(np.sqrt(np.median(d2))),
        median_depth=float(np.median(cam[inliers, 2])),
        mahalanobis2=d2,
        image_sigma_px=image_sigma,
        prior_share=prior_share,
        weakest_information=weakest_information,
        weakest_rotation_share=weakest_rotation_share,
    )


__all__ = [
    "PosePrior",
    "PoseProposal",
    "centre_jacobian",
    "pnp_pose",
    "pose_image_sigma",
    "pose_information",
    "pose_residuals",
    "refine_pose",
]
