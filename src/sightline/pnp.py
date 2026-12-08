"""Covariance-aware PnP: a camera pose from landmarks with their covariances and a motion prior.

Nothing here commits state; the proposal carries a ``reason`` for rejection diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import numpy.typing as npt

from .camera import Camera
from .motion import as_pixels, rotation_from_vector, vector_from_rotation
from .noise import CHI2_2DOF, reprojection_gate
from .rigid import LOCAL_FRAME_ID, Rigid, skew

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]
IntArray = npt.NDArray[np.int64]

# A refinement step that moves the pose by less than this many of its own standard
# deviations (in the information metric) is negligible: the iteration stops after taking
# one, or after one is rejected (more damping would only shrink it further).
NEGLIGIBLE_STEP = 1e-3
# The motion prior "explains" a frame when its refinement keeps this share of the
# associations as inliers at this median Mahalanobis distance; RANSAC is then skipped.
PRIOR_EXPLAINS_SHARE = 0.85
PRIOR_EXPLAINS_MAHALANOBIS = 1.5
# The pose gate's pixel sigma is this quantile over the inliers, not their maximum: a
# correct covariance shrinks with more observations, but the largest projected sigma over
# a wider-spread inlier set can grow (a keyframe doubling the associations rejected a pose
# at 444 inliers).
IMAGE_SIGMA_QUANTILE = 90.0


def _quiet() -> np.errstate:
    """Degenerate associations make NaN / inf on their way to ``valid``."""
    return np.errstate(invalid="ignore", divide="ignore", over="ignore")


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
    translation_sigma: float = float("nan")  # camera-centre sigma (map units, largest axis)
    # Image-only Gauss-Newton information (6x6) of ``pose`` from the final inliers, without
    # the prior: the fit's (phi, tau) left perturbation (R <- exp(phi) R, t <- t + tau),
    # whitened by the measurement model (as :func:`pose_information`).
    information: FloatArray | None = None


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


class _Fit:
    """One pose evaluated against every association, component-first (columns are points).

    The whitened residual is ``C^-1 r`` with ``S = C C^T`` the residual covariance (see
    :func:`pose_residuals`); the Jacobians are formed on demand, because most trial poses
    of the refinement are only ever asked for their cost.  Degenerate associations make
    NaN/inf on the way to ``valid``: evaluate under :func:`_quiet`.
    """

    __slots__ = ("_jacobian", "_l11", "_l21", "_l22", "_p", "_scale", "_xy", "d2", "rw", "valid")

    def __init__(self, observations: _Observations, rotation: FloatArray, translation: FloatArray):
        p = rotation @ observations.points  # (3, n)
        z = p[2] + translation[2]
        valid = z > 1e-9
        inverse_z = 1.0 / np.where(valid, z, 1.0)
        xy = (p[:2] + translation[:2, None]) * inverse_z  # normalised image coordinates
        scale = observations.focal * inverse_z  # (fx / z, fy / z)
        r = observations.pixels - (observations.focal * xy + observations.centre)
        # J_X = J_pi R = diag(f / z) P R with P = [[1, 0, -x], [0, 1, -y]], so
        # S = diag(f / z) P (R Sigma R^T) P^T diag(f / z) + sigma^2 I; vec(R Sigma R^T) is
        # (R kron R) vec(Sigma), one product for every point.
        kron = (rotation[:, None, :, None] * rotation[None, :, None, :]).reshape(9, 9)
        seen = (kron @ observations.covariances).reshape(3, 3, -1)  # R Sigma R^T
        rows = seen[:2] - xy[:, None] * seen[2]  # P R Sigma R^T, (2, 3, n)
        variance = observations.variance
        s00 = scale[0] * scale[0] * (rows[0, 0] - xy[0] * rows[0, 2])
        s01 = scale[0] * scale[1] * (rows[0, 1] - xy[1] * rows[0, 2])
        s11 = scale[1] * scale[1] * (rows[1, 1] - xy[1] * rows[1, 2])
        l11 = np.sqrt(s00 + variance)
        l21 = s01 / l11
        l22 = np.sqrt(s11 + variance - l21 * l21)
        # Finite, positive factors and a finite residual (a sum is finite iff its terms are).
        valid &= np.isfinite(l11 + l22 + r[0] + r[1]) & (l11 > 0) & (l22 > 0)
        if not valid.all():
            l11, l22 = np.where(valid, l11, 1.0), np.where(valid, l22, 1.0)
            l21 = np.where(valid, l21, 0.0)
            r = np.where(valid, r, 0.0)
        rw = np.empty_like(r)
        np.divide(r[0], l11, out=rw[0])
        np.divide(r[1] - l21 * rw[0], l22, out=rw[1])
        self.rw = rw
        self.d2 = np.where(valid, rw[0] * rw[0] + rw[1] * rw[1], np.inf)
        self.valid = valid
        self._p, self._xy, self._scale = p, xy, scale
        self._l11, self._l21, self._l22 = l11, l21, l22
        self._jacobian: FloatArray | None = None

    def pixel_jacobian(self) -> FloatArray:
        """``d r / d (phi, tau)`` (6, 2, n), not whitened; zero for invalid associations."""
        p, (x, y), (a, b) = self._p, self._xy, self._scale
        j = np.empty((6, 2, x.size))
        # Rows of J_pi [p]x (cross products of the J_pi rows with p), then -J_pi.
        ax, by = a * x, b * y
        j[0, 0], j[1, 0], j[2, 0] = ax * p[1], -(ax * p[0] + a * p[2]), a * p[1]
        j[3, 0], j[4, 0], j[5, 0] = -a, 0.0, ax
        j[0, 1], j[1, 1], j[2, 1] = by * p[1] + b * p[2], -by * p[0], -b * p[0]
        j[3, 1], j[4, 1], j[5, 1] = 0.0, -b, by
        if not self.valid.all():
            j[:, :, ~self.valid] = 0.0
        return j

    def jacobian(self) -> FloatArray:
        """Whitened ``d (C^-1 r) / d (phi, tau)`` (6, 2, n); zero for invalid associations."""
        if self._jacobian is None:
            j = self.pixel_jacobian()
            j[:, 0] /= self._l11
            j[:, 1] -= self._l21 * j[:, 0]
            j[:, 1] /= self._l22
            self._jacobian = j
        return self._jacobian

    def normal_equations(self, weight: FloatArray) -> tuple[FloatArray, FloatArray]:
        """``sum w J^T J`` (6x6) and ``sum w J^T r`` (6) of the whitened residuals."""
        j = self.jacobian().reshape(6, -1)
        weighted = j * np.concatenate((weight, weight))
        return weighted @ j.T, weighted @ self.rw.reshape(-1)


class _Observations:
    """The associations of a pose fit, component-first: points (3, n), pixels (2, n)."""

    __slots__ = ("centre", "covariances", "focal", "pixels", "points", "variance")

    def __init__(
        self,
        points: FloatArray,
        covariances: FloatArray,
        pixels: FloatArray,
        camera: Camera,
        sigma_px: float | FloatArray,
    ) -> None:
        self.points = np.ascontiguousarray(np.asarray(points, np.float64).T)
        self.covariances = np.ascontiguousarray(
            np.asarray(covariances, np.float64).reshape(-1, 9).T
        )
        self.pixels = np.ascontiguousarray(np.asarray(pixels, np.float64).T)
        self.focal = np.array([[camera.fx], [camera.fy]])
        self.centre = np.array([[camera.cx], [camera.cy]])
        # One pixel noise for all, or each observation's own (a keypoint's grows with its
        # scale): (n,) broadcasts through the residual covariance like the scalar.
        self.variance: float | FloatArray = (
            float(sigma_px) ** 2
            if np.ndim(sigma_px) == 0
            else np.asarray(sigma_px, np.float64) ** 2
        )

    def select(self, which: BoolArray | IntArray) -> _Observations:
        out = object.__new__(_Observations)
        out.points = self.points[:, which]
        out.covariances = self.covariances[:, which]
        out.pixels = self.pixels[:, which]
        out.focal, out.centre = self.focal, self.centre
        out.variance = self.variance if np.ndim(self.variance) == 0 else self.variance[which]  # type: ignore[index]
        return out

    def evaluate(self, rotation: FloatArray, translation: FloatArray) -> _Fit:
        return _Fit(self, rotation, translation)


def _huber_cost(d2: FloatArray, huber: float) -> float:
    d = np.sqrt(np.minimum(d2, 1e12))
    return float(np.sum(np.where(d <= huber, d2, 2.0 * huber * d - huber**2)))


def _huber_weight(fit: _Fit, huber: float) -> FloatArray:
    d = np.sqrt(np.minimum(fit.d2, 1e12))
    return np.where(fit.valid, np.where(d <= huber, 1.0, huber / np.maximum(d, 1e-12)), 0.0)


def _prior_penalty(prior: PosePrior, rotation: FloatArray, translation: FloatArray) -> float:
    """``offset^T information offset``, which is ``e^T diag(.) e`` exactly (see PosePrior)."""
    phi = vector_from_rotation(prior.pose.R @ rotation.T)
    dc = prior.pose.origin_in_target() + rotation.T @ translation
    return float(phi @ phi / prior.rotation_sigma**2 + dc @ dc / prior.centre_sigma**2)


def _refine(
    observations: _Observations,
    rotation: FloatArray,
    translation: FloatArray,
    iterations: int,
    prior: PosePrior | None,
) -> tuple[FloatArray, FloatArray, _Fit]:
    """The iteration of :func:`refine_pose` on prepared observations: ``(R, t, fit)``."""
    huber = float(np.sqrt(CHI2_2DOF))
    damping = 1e-4
    fit = observations.evaluate(rotation, translation)
    current = _huber_cost(fit.d2, huber)
    if prior is not None:
        current += _prior_penalty(prior, rotation, translation)
    stale = True
    for _ in range(iterations):
        if stale:  # the system changes only when a step is accepted
            h, g = fit.normal_equations(_huber_weight(fit, huber))
            if prior is not None:
                # The offset shrinks by the step (r_p(pose + delta) = r_p - delta), so the
                # prior enters the gradient with the opposite sign to the image residual.
                lam = prior.information(rotation, translation)
                h = h + lam
                g = g - lam @ prior.offset(rotation, translation)
            diagonal = np.diag(np.diag(h) + 1e-12)
            stale = False
        try:
            # rw(delta) ~ rw + Jw delta  =>  delta = -(Jw^T W Jw + Lambda)^-1 (...)
            step = -np.linalg.solve(h + damping * diagonal, g)
        except np.linalg.LinAlgError:
            break
        negligible = float(step @ h @ step) < NEGLIGIBLE_STEP**2
        trial_r = rotation_from_vector(step[:3]) @ rotation
        trial_t = translation + step[3:]
        trial_fit = observations.evaluate(trial_r, trial_t)
        trial = _huber_cost(trial_fit.d2, huber)
        if prior is not None:
            trial += _prior_penalty(prior, trial_r, trial_t)
        if trial < current:
            rotation, translation, fit, current, stale = trial_r, trial_t, trial_fit, trial, True
            damping *= 0.3
            if negligible or float(np.linalg.norm(step)) < 1e-10:
                break
        else:
            damping *= 10.0
            if negligible or damping > 1e6:
                break
    return rotation, translation, fit


def _image_sigma(fit: _Fit, information: FloatArray, which: BoolArray) -> float:
    """The pose covariance ``information^-1`` seen at the chosen points: the
    ``IMAGE_SIGMA_QUANTILE`` quantile of each point's largest pixel sigma."""
    if not np.any(which):
        return float("inf")
    try:
        covariance = np.linalg.inv(information)
    except np.linalg.LinAlgError:
        return float("inf")
    # Exact points, unit pixel sigma: the "whitened" Jacobian is the pixel Jacobian itself.
    j = fit.pixel_jacobian()[:, :, which]
    cj = (covariance @ j.reshape(6, -1)).reshape(j.shape)
    a = np.einsum("kn,kn->n", j[:, 0], cj[:, 0])
    b = np.einsum("kn,kn->n", j[:, 0], cj[:, 1])
    c = np.einsum("kn,kn->n", j[:, 1], cj[:, 1])
    # Largest eigenvalue of [[a, b], [b, c]].
    largest = 0.5 * (a + c) + np.sqrt(0.25 * (a - c) ** 2 + b * b)
    return float(np.percentile(np.sqrt(np.maximum(largest, 0.0)), IMAGE_SIGMA_QUANTILE))


def pnp_pose(
    local_points: npt.ArrayLike,
    covariances: npt.ArrayLike,
    pixels: npt.ArrayLike,
    camera: Camera,
    frame_id: int,
    sigma_px: float,
    *,
    min_inliers: int,
    pose_sigma_factor: float,
    max_relative_sigma: float,
    prior: PosePrior | None = None,
) -> PoseProposal:
    """Covariance-aware PnP with an optional motion-model prior.

    Hypotheses: the motion-model ``prior`` and,
    unless the prior already explains the associations (at least ``PRIOR_EXPLAINS_SHARE``
    inliers and median Mahalanobis distance below ``PRIOR_EXPLAINS_MAHALANOBIS``), a
    RANSAC AP3P solution (pixel threshold three times the gate, because uncertain
    landmarks reproject with more than pixel noise).  Each is refined by
    :func:`refine_pose` on the image alone; inliers have squared Mahalanobis distance
    ``<= chi2_2dof``, and the hypothesis with the most inliers wins (RANSAC on a tie).
    When a prior is given the winning pose is then re-solved as its maximum a posteriori
    estimate on the gated inliers, and the determinacy gate uses the *posterior*
    information, so the prior decides only the directions the image leaves undetermined.
    A rejected proposal still carries every measured quantity, so the reason is
    auditable downstream.
    """
    objects = np.asarray(local_points, np.float64)
    cov = np.asarray(covariances, np.float64)
    image = as_pixels(pixels, "pixels")
    n = objects.shape[0]
    if objects.shape != (image.shape[0], 3) or cov.shape != (n, 3, 3):
        raise ValueError("points (N,3), covariances (N,3,3) and pixels (N,2) must match")
    if n < min_inliers:
        return PoseProposal(False, "too few associations")
    with _quiet():
        return _pnp_pose(
            objects,
            cov,
            image,
            camera,
            frame_id,
            sigma_px,
            min_inliers=min_inliers,
            pose_sigma_factor=pose_sigma_factor,
            max_relative_sigma=max_relative_sigma,
            prior=prior,
        )


def _pnp_pose(
    objects: FloatArray,
    cov: FloatArray,
    image: FloatArray,
    camera: Camera,
    frame_id: int,
    sigma_px: float,
    *,
    min_inliers: int,
    pose_sigma_factor: float,
    max_relative_sigma: float,
    prior: PosePrior | None,
) -> PoseProposal:
    n = objects.shape[0]
    every = _Observations(objects, cov, image, camera, sigma_px)
    used = np.arange(n)
    observations = every

    # The motion prior first: when it already explains the associations (as it does on
    # most frames), RANSAC would only find the same basin again.
    best: tuple[int, FloatArray, FloatArray, FloatArray] | None = None
    explained = False
    if prior is not None:
        rotation, translation, fit = _refine(observations, prior.pose.R, prior.pose.t, 12, None)
        count = int(np.count_nonzero(fit.d2 <= CHI2_2DOF))
        best = (count, rotation, translation, fit.d2)
        explained = (
            count >= PRIOR_EXPLAINS_SHARE * used.size
            and float(np.sqrt(np.median(fit.d2))) < PRIOR_EXPLAINS_MAHALANOBIS
        )
    if not explained:
        points, pixels = objects[used], image[used]
        try:  # OpenCV raises on degenerate minimal samples instead of failing
            ok, rvec, tvec, idx = cv2.solvePnPRansac(
                points,
                pixels,
                camera.K,
                None,
                flags=cv2.SOLVEPNP_AP3P,
                iterationsCount=1000,
                reprojectionError=3.0 * reprojection_gate(sigma_px),
                confidence=0.9999,
            )
        except cv2.error:
            ok, rvec, tvec, idx = False, None, None, None
        if ok and rvec is not None and idx is not None and len(idx) >= 4:
            start_t = np.asarray(tvec, np.float64).reshape(3).copy()
            rotation, translation, fit = _refine(
                observations, rotation_from_vector(rvec), start_t, 12, None
            )
            count = int(np.count_nonzero(fit.d2 <= CHI2_2DOF))
            if best is None or count >= best[0]:  # RANSAC keeps a tie with the prior
                best = (count, rotation, translation, fit.d2)
    if best is None:
        return PoseProposal(False, "no PnP hypothesis")
    count, rotation, translation, d2 = best
    if count < min_inliers:  # the distances say how far off the noise model is
        return PoseProposal(False, "too few PnP inliers", mahalanobis2=d2)
    # Final least-squares refit on the gated inlier set only, then re-gate all associations.
    gated = observations.select(d2 <= CHI2_2DOF)
    rotation, translation, _ = _refine(gated, rotation, translation, 12, None)
    if prior is not None:
        # Maximum a posteriori pose: the image term is unchanged, the prior term fills
        # the directions the image does not constrain.  Re-gate at the posterior pose.
        rotation, translation, _ = _refine(gated, rotation, translation, 12, prior)
    pose = Rigid(source=LOCAL_FRAME_ID, target=frame_id, R=rotation, t=translation)
    fit = every.evaluate(pose.R, pose.t)
    d2 = fit.d2
    inliers = d2 <= CHI2_2DOF
    if np.count_nonzero(inliers) < min_inliers:
        return PoseProposal(False, "too few PnP inliers", mahalanobis2=d2)
    # The pose's information is that of the associations it was fitted to.
    fitted = np.zeros(n, bool)
    fitted[used] = True
    fitted &= inliers
    jacobian = fit.jacobian()[:, :, fitted].reshape(6, -1)
    image_information = np.asarray(jacobian @ jacobian.T, np.float64)
    information = image_information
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
    image_sigma = _image_sigma(fit, information, fitted)
    cam = objects @ pose.R.T + pose.t
    projected, front = camera.project_safe(cam)
    pixel_error = np.full(n, np.inf)
    pixel_error[front] = np.linalg.norm(projected[front] - image[front], axis=1)
    median_depth = float(np.median(cam[inliers, 2]))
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
    maximum_image = pose_sigma_factor * sigma_px
    accepted = (
        image_sigma <= maximum_image and translation_sigma <= max_relative_sigma * median_depth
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
        median_depth=median_depth,
        mahalanobis2=d2,
        image_sigma_px=image_sigma,
        prior_share=prior_share,
        weakest_information=weakest_information,
        weakest_rotation_share=weakest_rotation_share,
        translation_sigma=translation_sigma,
        information=image_information,
    )


__all__ = [
    "PosePrior",
    "PoseProposal",
    "centre_jacobian",
    "pnp_pose",
]
