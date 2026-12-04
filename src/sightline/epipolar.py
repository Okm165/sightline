"""Epipolar geometry between two views: residuals, noise, rotation and direction from tracks."""

from __future__ import annotations

import cv2
import numpy as np
import numpy.typing as npt
from scipy.stats import f as f_distribution

from .camera import Camera
from .frames import GATE_CONFIDENCE
from .motion import HALF_NORMAL_MEDIAN, as_pixels, unit_bearings
from .rigid import skew, so3_exp

FloatArray = npt.NDArray[np.float64]


def refine_essential(
    essential: FloatArray,
    pixels_a: FloatArray,
    pixels_b: FloatArray,
    camera: Camera,
    inliers: npt.NDArray[np.bool_],
) -> FloatArray:
    """Least-squares essential matrix on the inliers of a robust fit.

    ``findEssentialMat`` returns the best *minimal-sample* model: it is consistent with 5
    points and leaves the mask's information unused, which biases both the recovered pose
    (0.2-0.5 deg rotation error on synthetic data) and the noise level read from its
    residuals (1.07-1.15x the true sigma).  An 8-point fit on the inliers uses all of them;
    projecting onto the essential manifold (singular values 1, 1, 0) restores the constraint
    that a raw 8-point fundamental matrix does not satisfy.

    The 8-point system is singular for coplanar inliers (a plane, the ambiguous case the
    bootstrap explicitly tests for), so the refit is only accepted when its median Sampson
    residual over *all* correspondences is smaller than the robust fit's: model selection
    on the same data, with no threshold of its own.  Not over the inliers: they were chosen
    for being close to the robust model, which biases that comparison in its favour.
    """
    if np.count_nonzero(inliers) < 8:
        return essential
    fundamental, _ = cv2.findFundamentalMat(pixels_a[inliers], pixels_b[inliers], cv2.FM_8POINT)
    if fundamental is None or fundamental.shape != (3, 3):
        return essential
    k = camera.K
    refined = np.asarray(k.T @ fundamental @ k, np.float64)
    u, singular, vt = np.linalg.svd(refined)
    if singular[1] <= 0.0:
        return essential
    candidate = np.asarray(u @ np.diag([singular[0], singular[0], 0.0]) @ vt, np.float64)
    k_inv = np.linalg.inv(k)
    homogeneous_a = np.column_stack((pixels_a, np.ones(pixels_a.shape[0])))
    homogeneous_b = np.column_stack((pixels_b, np.ones(pixels_b.shape[0])))

    def residual(matrix: FloatArray) -> float:
        f = k_inv.T @ matrix @ k_inv
        return float(np.median(_sampson_distance(f, homogeneous_a, homogeneous_b)))

    return candidate if residual(candidate) < residual(essential) else essential


def sampson_distance_px(
    camera: Camera,
    pixels_a: npt.ArrayLike,
    pixels_b: npt.ArrayLike,
    pose_a: FloatArray,
    pose_b: FloatArray,
) -> FloatArray:
    """Sampson (first-order geometric) epipolar distance in pixels, batched over pose pairs.

    ``pose_a`` and ``pose_b`` are (N, 3, 4) stacks of ``[R | t]`` for ``T_AL`` and
    ``T_BL``.  With i.i.d. pixel noise sigma in both views, ``d^2 / sigma^2`` is
    approximately chi-square with one degree of freedom for a static point.
    """
    a = as_pixels(pixels_a, "pixels_a")
    b = as_pixels(pixels_b, "pixels_b")
    ra, ta = pose_a[:, :, :3], pose_a[:, :, 3]
    rb, tb = pose_b[:, :, :3], pose_b[:, :, 3]
    r_ba = rb @ np.transpose(ra, (0, 2, 1))
    t_ba = tb - np.einsum("nij,nj->ni", r_ba, ta)
    k_inv = np.linalg.inv(camera.K)
    fundamental = np.transpose(k_inv)[None] @ (skew(t_ba) @ r_ba) @ k_inv[None]
    ha = np.column_stack((a, np.ones(a.shape[0])))
    hb = np.column_stack((b, np.ones(b.shape[0])))
    return _sampson_distance(fundamental, ha, hb)


def _sampson_distance(
    fundamental: FloatArray, homogeneous_a: FloatArray, homogeneous_b: FloatArray
) -> FloatArray:
    """Sampson distance of homogeneous correspondences under fundamental matrices (N, 3, 3).

    The one implementation: ``sampson_distance_px`` builds ``F`` from poses, and the
    essential-matrix refit evaluates candidate ``F`` matrices directly.
    """
    if fundamental.ndim == 2:  # one matrix for every correspondence
        fa = homogeneous_a @ fundamental.T
        ftb = homogeneous_b @ fundamental
    else:
        fa = np.einsum("nij,nj->ni", fundamental, homogeneous_a)
        ftb = np.einsum("nji,nj->ni", fundamental, homogeneous_b)
    numerator = np.einsum("ni,ni->n", homogeneous_b, fa) ** 2
    denominator = fa[:, 0] ** 2 + fa[:, 1] ** 2 + ftb[:, 0] ** 2 + ftb[:, 1] ** 2
    return np.asarray(np.sqrt(numerator / np.maximum(denominator, 1e-300)), np.float64)


def epipolar_distances_px(
    pixels_a: npt.ArrayLike, pixels_b: npt.ArrayLike, camera: Camera
) -> FloatArray | None:
    """Sampson distance of every correspondence to a robust two-view fit of them all.

    A robust essential matrix is fitted (LMedS: no threshold, so no prior noise
    level enters) and the pose recovered; for i.i.d. Gaussian noise of sigma in
    each coordinate of both views, the Sampson distance of a correct correspondence
    is ~N(0, sigma^2).  None when no essential matrix is found.
    """
    a = as_pixels(pixels_a, "pixels_a")
    b = as_pixels(pixels_b, "pixels_b")
    if a.shape[0] < 16:
        return None
    try:
        essential, mask = cv2.findEssentialMat(a, b, camera.K, method=cv2.LMEDS, prob=0.999)
    except cv2.error:
        return None  # degenerate geometry (e.g. identical images)
    if essential is None or mask is None or essential.shape != (3, 3):
        return None
    essential = refine_essential(
        np.asarray(essential, np.float64), a, b, camera, np.asarray(mask).reshape(-1).astype(bool)
    )
    _, rotation, translation, _ = cv2.recoverPose(essential, a, b, camera.K)
    pose_a = np.broadcast_to(np.column_stack((np.eye(3), np.zeros(3))), (a.shape[0], 3, 4))
    pose_b_single = np.column_stack(
        (np.asarray(rotation, np.float64), np.asarray(translation, np.float64).reshape(3))
    )
    pose_b = np.broadcast_to(pose_b_single, (a.shape[0], 3, 4))
    return sampson_distance_px(camera, a, b, pose_a, pose_b)


def epipolar_noise_sigma_px(
    pixels_a: npt.ArrayLike, pixels_b: npt.ArrayLike, camera: Camera
) -> float:
    """Per-axis pixel noise sigma of correspondences, from their two-view epipolar residuals.

    ``median |d| = 0.6745 sigma`` of :func:`epipolar_distances_px`: the median tolerates up
    to half of them being outliers, and 5 fitted parameters against hundreds of residuals
    make the fit correction negligible.  NaN when no essential matrix is found.
    """
    distances = epipolar_distances_px(pixels_a, pixels_b, camera)
    return float("nan") if distances is None else float(np.median(distances) / HALF_NORMAL_MEDIAN)


def _kabsch(a: FloatArray, b: FloatArray) -> FloatArray:
    """The rotation minimising ``sum |R a_i - b_i|^2`` over unit bearing pairs."""
    u, _, vt = np.linalg.svd(b.T @ a)
    return np.asarray(u @ np.diag([1.0, 1.0, float(np.sign(np.linalg.det(u @ vt)))]) @ vt)


def _cross(u: FloatArray, v: FloatArray) -> FloatArray:
    """``u x v`` over the last axis, broadcast (``np.cross`` without its overhead)."""
    u0, u1, u2 = u[..., 0], u[..., 1], u[..., 2]
    v0, v1, v2 = v[..., 0], v[..., 1], v[..., 2]
    return np.stack((u1 * v2 - u2 * v1, u2 * v0 - u0 * v2, u0 * v1 - u1 * v0), axis=-1)


def _tangent_bases(t: FloatArray) -> FloatArray:
    """(S, 3, 2) orthonormal bases of the planes orthogonal to the unit rows of ``t``."""
    helper = np.eye(3)[np.argmin(np.abs(t), axis=-1)]
    first = _cross(t, helper)
    first = first / np.sqrt(np.sum(first * first, axis=-1, keepdims=True))
    return np.stack((first, _cross(t, first)), axis=-1)


def _epipolar_residuals(
    rotations: FloatArray, t: FloatArray, a: FloatArray, b: FloatArray, jacobian: bool = True
) -> tuple[FloatArray, FloatArray | None]:
    """Angular epipolar residuals of S hypotheses and their Jacobians w.r.t. ``(phi, delta)``.

    ``X_b = R X_a + t`` with unit ``t``; ``rotations`` is (S, 3, 3), ``t`` (S, 3), the unit
    bearings ``a``, ``b`` (N, 3).  With ``p_i = R a_i``, ``m_i = p_i x b_i`` and
    ``q_i = t x p_i`` the epipolar constraint is ``t . m_i = b_i . q_i = 0``.  Its
    *angular* residual - the angle between ``b_i`` and the epipolar plane spanned by ``t``
    and ``p_i`` - is::

        r_i = (t . m_i) / s_i,      s_i = |q_i|,

    which carries the same bearing noise wherever the point lies, whereas the algebraic
    ``t . m_i`` shrinks by ``s_i`` towards the epipole.  Perturbations: ``R <- exp(phi) R``
    (so ``dp = phi x p``) and ``t <- normalise(t + B delta)`` with ``B`` the tangent basis
    of ``t``.  Differentiating the quotient exactly::

        d r / d phi = (p x (b x t)) / s + r (p x (t x q)) / s^2,
        d r / d t   = m / s + r (q x p) / s^2,

    the Jacobian is ``[d r / d phi, (d r / d t) B]``.  Returns residuals (S, N) and the
    Jacobians (S, N, 5) when requested.
    """
    p = a @ np.transpose(rotations, (0, 2, 1))
    m = _cross(p, b[None])
    tt = t[:, None, :]
    q = _cross(tt, p)
    s = np.maximum(np.sqrt(np.sum(q * q, axis=-1)), 1e-12)
    r = np.asarray(np.sum(m * tt, axis=-1) / s, np.float64)
    if not jacobian:
        return r, None
    # With p . q = 0 and |p| = 1 the triple products reduce to dot products:
    # p x (b x t) = b (p.t) - t (p.b),  p x (t x q) = -q (p.t),  q x p = p (t.p) - t.
    pt = np.sum(p * tt, axis=-1)[..., None]
    pb = np.sum(p * b[None], axis=-1)[..., None]
    k = (r / s**2)[..., None]
    inv_s = (1.0 / s)[..., None]
    d_phi = (b[None] * pt - tt * pb) * inv_s - k * pt * q
    d_t = m * inv_s + k * (p * pt - tt)
    d_delta = d_t @ _tangent_bases(t)
    return r, np.asarray(np.concatenate((d_phi, d_delta), axis=-1), np.float64)


def _refine_epipolar(
    rotations: FloatArray, t: FloatArray, a: FloatArray, b: FloatArray, iterations: int = 8
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Batched LM on ``(R, t_hat)`` minimising each hypothesis' ``sum r_i^2`` (5 dof each).

    The rotation and the translation direction are refined jointly.  At a minimum this is
    variable projection (``t_hat(R)`` eliminated, ``t_hat`` the smallest right singular
    vector of the reweighted rows, LM on ``phi`` alone); the joint form is used because
    its cost is smooth, whereas re-solving ``t_hat`` from scratch per trial rotation
    jumps between the two near-equal null vectors of a near-planar scene and stalls the
    rotation step.  ``rotations`` (S, 3, 3) and ``t`` (S, 3) are independent starts, each
    with its own damping; they are batched so that extra starts cost little.  Returns the
    refined ``(R, t_hat, residuals)`` stacks.
    """
    rotations = np.array(rotations, np.float64, copy=True)
    t = np.array(t, np.float64, copy=True)
    residual, jacobian = _epipolar_residuals(rotations, t, a, b)
    assert jacobian is not None
    cost = np.sum(residual * residual, axis=1)
    damping = np.full(cost.size, 1e-3)
    active = np.ones(cost.size, bool)
    eye = np.eye(5)
    for _ in range(iterations):
        transposed = np.transpose(jacobian, (0, 2, 1))
        normal = transposed @ jacobian
        gradient = (transposed @ residual[:, :, None])[:, :, 0]
        diagonal = np.diagonal(normal, axis1=1, axis2=2)
        lhs = normal + damping[:, None, None] * (diagonal[:, :, None] * eye + 1e-30 * eye)
        step = -np.linalg.solve(lhs, gradient[:, :, None])[:, :, 0]
        step[~active] = 0.0
        trial_r = so3_exp(step[:, :3]) @ rotations
        trial_t = t + (_tangent_bases(t) @ step[:, 3:, None])[:, :, 0]
        trial_t /= np.sqrt(np.sum(trial_t * trial_t, axis=1, keepdims=True))
        trial_residual, _ = _epipolar_residuals(trial_r, trial_t, a, b, jacobian=False)
        trial_cost = np.sum(trial_residual * trial_residual, axis=1)
        better = active & (trial_cost < cost)
        # Near the minimum a step lowers the cost by ``delta^T H delta`` and the cost is
        # ``n sigma^2``, so a decrease below ``1e-4 cost / n`` leaves the estimate within
        # ~0.01 sigma of the minimum: converged for any use of it.
        converged = better & (cost - trial_cost <= 1e-4 * cost / a.shape[0])
        rotations[better], t[better] = trial_r[better], trial_t[better]
        cost = np.where(better, trial_cost, cost)
        damping = np.where(better, damping * 0.3, damping * 10.0)
        active &= ~converged & (damping < 1e8)
        if not np.any(active):
            break
        if np.any(better):
            new_residual, new_jacobian = _epipolar_residuals(rotations[better], t[better], a, b)
            assert new_jacobian is not None
            residual[better], jacobian[better] = new_residual, new_jacobian
    return rotations, t, residual


def _cheirality_counts(
    rotation: FloatArray, a: FloatArray, b: FloatArray, t: FloatArray
) -> tuple[int, int]:
    """Points triangulated in front of both cameras under ``t`` and under ``-t``.

    ``a`` and ``b`` are unit bearings of the same points in cameras a and b, with
    ``X_b = R X_a + t``.  Each point is triangulated by the midpoint method: the depths
    ``(l_a, l_b)`` minimise ``|l_a R a - l_b b + t|^2``, whose 2x2 normal equations with
    ``p = R a``, ``c = p . b`` (unit bearings) are ``[[1, -c], [-c, 1]] l = (-p.t, b.t)``::

        l_a = (c (b.t) - p.t) / (1 - c^2),      l_b = ((b.t) - c (p.t)) / (1 - c^2).

    Both depths are linear in ``t``, so ``-t`` negates them: a point is evidence for ``+t``
    when both are positive and for ``-t`` when both are negative.  Rays without parallax
    (``1 - c^2`` at float precision) carry no evidence and are skipped; noise makes their
    sign a coin flip, which dilutes the vote without biasing it.
    """
    p = a @ rotation.T
    c = np.sum(p * b, axis=1)
    det = 1.0 - c * c
    pt = p @ t
    bt = b @ t
    usable = det > 1e-12
    depth_a = (c * bt - pt)[usable]
    depth_b = (bt - c * pt)[usable]
    front = int(np.count_nonzero((depth_a > 0.0) & (depth_b > 0.0)))
    behind = int(np.count_nonzero((depth_a < 0.0) & (depth_b < 0.0)))
    return front, behind


def _cheirality_sign(rotation: FloatArray, a: FloatArray, b: FloatArray, t: FloatArray) -> float:
    """``+1`` if ``t`` (not ``-t``) puts the majority of points in front of both cameras."""
    front, behind = _cheirality_counts(rotation, a, b, t)
    return 1.0 if front >= behind else -1.0


def _epipolar_start(rotation: FloatArray, a: FloatArray, b: FloatArray) -> FloatArray:
    """Initial ``t_hat`` for ``R``: null vector of the rows ``(R a_i) x b_i``, reweighted.

    The weights ``1 / |t x p_i|`` at the previous estimate turn the algebraic residual
    into the angular one of :func:`_epipolar_residuals`.  Degenerate rows (no flow at all)
    return the optical axis, which is as good a start as any.
    """
    p = a @ rotation.T
    rows = _cross(p, b)
    weights = np.ones(rows.shape[0])
    t_hat = np.array([0.0, 0.0, 1.0])
    for _ in range(3):
        _, singular, vt = np.linalg.svd(rows * weights[:, None], full_matrices=False)
        if not np.all(np.isfinite(singular)) or singular[1] <= 0.0:
            return t_hat
        t_hat = np.asarray(vt[-1], np.float64)
        weights = 1.0 / np.maximum(np.linalg.norm(_cross(t_hat, p), axis=1), 1e-12)
    return t_hat


def _physical_epipolar_fit(
    rotation: FloatArray, t_hat: FloatArray, a: FloatArray, b: FloatArray
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """The joint ``(R, t_hat)`` fit from ``rotation``, with the planar twin resolved.

    A plane (a floor, a wall) is the degenerate scene of two-view geometry: its flow has
    two exact epipolar interpretations, the true ``(R, t)`` with plane normal ``n`` and a
    twin with ``t' ~ n`` (Longuet-Higgins 1984; the two physical homography
    decompositions).  With noise either can have the lower cost, and the start decides
    which basin a local fit falls into - the Kabsch rotation, biased by the very
    translation being sought, tends to the twin.  So besides ``t_hat`` the fit is started
    from each coordinate axis (``t`` and ``-t`` are the same start: the residual only
    changes sign), which covers the sphere of directions.

    Among the minima, those whose residual sum is not significantly above the lowest
    (ratio below the 99 % quantile of ``F(n - 5, n - 5)``: two fits of the same model to
    the same data) explain the data equally well; of those, the physical one puts the most
    points in front of both cameras - the rule ``recoverPose`` applies to the
    decompositions of an essential matrix.  The twin places the plane behind the camera
    for every ray on one side of ``t``, i.e. about half of them.

    Telling the basins apart needs neither every point nor full convergence, so the search
    runs on an evenly strided subset of at most 200 points with a short iteration budget,
    and only the chosen start is then refined on all points.

    Returns ``(R, t_hat, residuals)``: the chosen fit on all points, ``t_hat`` signed by
    cheirality.
    """
    subset = np.arange(0, a.shape[0], max(1, a.shape[0] // 200))
    sa, sb = a[subset], b[subset]
    starts = np.vstack((t_hat[None, :], np.eye(3)))
    rotations, directions, residuals = _refine_epipolar(
        np.repeat(rotation[None], starts.shape[0], axis=0), starts, sa, sb, iterations=6
    )
    costs = np.sum(residuals * residuals, axis=1)
    count = subset.size
    limit = float(np.min(costs)) * float(f_distribution.ppf(GATE_CONFIDENCE, count - 5, count - 5))
    best_key: tuple[int, float] | None = None
    chosen = int(np.argmin(costs))
    for index in np.flatnonzero(costs <= limit):
        front, behind = _cheirality_counts(rotations[index], sa, sb, directions[index])
        key = (max(front, behind), -float(costs[index]))
        if best_key is None or key > best_key:
            best_key, chosen = key, int(index)
    polished = _refine_epipolar(
        rotations[chosen : chosen + 1], directions[chosen : chosen + 1], a, b
    )
    refined, direction, residual = polished[0][0], polished[1][0], polished[2][0]
    sign = _cheirality_sign(refined, a, b, direction)
    return refined, sign * direction, sign * residual


def lowest_motion(
    rotation: FloatArray, t_hat: FloatArray, a: FloatArray, b: FloatArray, gate: float
) -> tuple[FloatArray, FloatArray, npt.NDArray[np.bool_]]:
    """The two-view motion of lowest robust cost, searched from several starts.

    Few correspondences at little parallax leave several local minima: the true motion and others
    whose rotation error stands in for the translation.  A RANSAC model refined where it stands
    keeps whichever basin its best minimal sample fell into.  On a test recording, 11 of 74 restarts
    began from a direction of travel more than 60 deg wrong, and for every one the same
    correspondences had a minimum of lower cost, the true one.

    Starts: the given ``(rotation, t_hat)``, and that rotation and the pure rotation between
    the bearings with each coordinate axis as ``t_hat`` (``t`` and ``-t`` are one start).  Each
    is refitted to the bearings within ``gate`` (angular), or to the nearer half when fewer
    are, while the truncated cost ``sum min(r^2, gate^2)`` falls and that set changes.
    Returns the motion of lowest cost, up to the sign of ``t_hat``, and the bearings within
    ``gate`` of it.
    """
    starts = [(rotation, t_hat)]
    starts += [(r, axis) for r in (rotation, _kabsch(a, b)) for axis in np.eye(3)]
    lowest, best = float("inf"), (rotation, t_hat, np.zeros(a.shape[0], bool))
    for r, t in starts:
        cost, fitted = float("inf"), np.zeros(a.shape[0], bool)
        while True:
            residual, _ = _epipolar_residuals(r[None], t[None], a, b, jacobian=False)
            squared = residual[0] ** 2
            trial = float(np.sum(np.minimum(squared, gate**2)))
            near = squared <= max(gate**2, float(np.median(squared)))
            # Done when the cost stops falling or the set it is fitted to stops changing.
            if not trial < cost or np.array_equal(near, fitted):
                break
            cost, fitted = trial, near
            if cost < lowest:
                lowest, best = cost, (r, t, squared <= gate**2)
            rotations, directions, _ = _refine_epipolar(r[None], t[None], a[near], b[near])
            r, t = rotations[0], directions[0]
    return best


def rotation_from_tracks(
    previous_px: npt.ArrayLike,
    current_px: npt.ArrayLike,
    camera: Camera,
    gate_px: float,
    rng: np.random.Generator,
    trials: int = 256,
    min_inliers: int = 8,
) -> tuple[FloatArray, int] | None:
    """Rotation ``R`` between two consecutive camera frames from tracked corners.

    Convention: ``X_b = R X_a + t`` for the earlier camera ``a`` and the later ``b``.

    Consensus: under pure rotation the tracker's forward-backward-verified pixel
    correspondences are bearing pairs ``b = R a``; two pairs determine a hypothesis, a
    vectorised sweep over ``trials`` pairs finds the consensus and Kabsch refits it on its
    inliers.  ``gate_px`` is the angular gate in pixels of focal length.

    ``b = R a`` holds only for zero translation.  A translating camera adds flow along each
    epipolar line, and Kabsch absorbs its mean as rotation (a lateral step over a floor
    seen at 45 deg pitch reads as a turn).  The model that holds in general is the epipolar
    one, ``t . ((R a) x b) = 0`` with an unknown direction ``t``, fitted jointly with ``R``
    from the Kabsch solution (:func:`_physical_epipolar_fit`).  Whether the translation is
    observable is decided by the data, as a nested model test on the Kabsch inliers.  Pure
    rotation is the joint model with ``t = 0``; the joint model has ``5 + n`` parameters
    (rotation, direction, one depth per point that absorbs the along-line component of
    each 2-D residual) against 3.  With residual sums ``S_rot`` (2-D chords, ``2n - 3``
    dof) and ``S_epi`` (1-D angles, ``n - 5`` dof) of the same bearing noise, under pure
    rotation::

        F = ((S_rot - S_epi) / (n + 2)) / (S_epi / (n - 5))  ~  F(n + 2, n - 5).

    Above the 99 % quantile (the significance used for every gate in ``Config``) the
    translation is measured: inliers are re-selected by the angular epipolar residual
    (the near points a translating camera's flow pushed outside the rotation gate are
    consistent with it) and the joint fit is repeated on them.  Otherwise - a camera that
    only turned, distant scenery, too little flow - translation cannot be told from
    rotation and the Kabsch solution stands.

    Returns ``(R, inliers)``, or ``None`` below ``min_inliers`` inliers: too few corners
    survive to measure the rotation.  The residual scatter of single bearings is not the
    precision of ``R`` and is not returned.
    """
    a = unit_bearings(camera, previous_px)
    b = unit_bearings(camera, current_px)
    n = a.shape[0]
    if n < min_inliers:
        return None
    gate = gate_px / camera.fx
    pairs = rng.integers(0, n, size=(trials, 2))
    hypo = np.einsum("mki,mkj->mij", b[pairs], a[pairs])  # per-hypothesis b^T a
    u, _, vt = np.linalg.svd(hypo)
    fix = np.repeat(np.eye(3)[None, :, :], trials, axis=0)
    fix[:, 2, 2] = np.linalg.det(u @ vt)
    hypo_r = u @ fix @ vt
    err = np.linalg.norm(np.einsum("nj,mij->mni", a, hypo_r) - b[None], axis=2)
    inliers = err < gate
    best = inliers.sum(axis=1).argmax()
    mask = inliers[best]
    rotation = hypo_r[best]
    for _ in range(2):
        if mask.sum() < min_inliers:
            return None
        rotation = _kabsch(a[mask], b[mask])
        mask = np.linalg.norm(a @ rotation.T - b, axis=1) < gate
    count = int(mask.sum())
    if count < min_inliers:
        return None
    if count <= 5:
        return rotation, count  # the joint model has no residual degrees of freedom
    fitted, t_hat, residual = _physical_epipolar_fit(
        rotation, _epipolar_start(rotation, a[mask], b[mask]), a[mask], b[mask]
    )
    s_rot = float(np.sum((a[mask] @ rotation.T - b[mask]) ** 2))
    s_epi = float(residual @ residual)
    if not (s_epi > 0.0 and s_rot > s_epi):
        return rotation, count
    statistic = ((s_rot - s_epi) / (count + 2)) / (s_epi / (count - 5))
    if not statistic > float(f_distribution.ppf(GATE_CONFIDENCE, count + 2, count - 5)):
        return rotation, count
    # Either planar interpretation classifies the tracks alike, so the inlier set is grown
    # by local refits and the twin is resolved again on the final, best-conditioned set.
    epipolar_mask = mask
    for round_ in range(2):
        all_residuals, _ = _epipolar_residuals(fitted[None], t_hat[None], a, b, jacobian=False)
        epipolar_mask = np.abs(all_residuals[0]) < gate
        if int(epipolar_mask.sum()) < max(min_inliers, 6):
            return rotation, count
        if round_ == 0:
            stacks = _refine_epipolar(fitted[None], t_hat[None], a[epipolar_mask], b[epipolar_mask])
            fitted, t_hat = stacks[0][0], stacks[1][0]
        else:
            fitted, t_hat, _ = _physical_epipolar_fit(
                fitted, t_hat, a[epipolar_mask], b[epipolar_mask]
            )
    return fitted, int(epipolar_mask.sum())


def translation_direction(
    rotation: FloatArray,
    previous_px: npt.ArrayLike,
    current_px: npt.ArrayLike,
    camera: Camera,
    min_inliers: int = 8,
) -> FloatArray | None:
    """Unit displacement of camera b's centre, in camera a's coordinates, with ``R`` known.

    Convention: ``X_b = R X_a + t`` (``a`` the earlier frame, ``R = rotation``).  Camera b's
    centre is ``X_b = 0``, i.e. ``X_a = -R^T t``: that unit vector is what is returned - the
    direction the camera travelled, expressed in the earlier camera, so the world-frame step
    is ``R_a^T d`` for ``R_a`` the earlier camera's ``T_CL`` rotation.  The same quantity as
    :func:`essential_motion` returns.

    With ``R`` measured from the same correspondences, the epipolar constraint is linear in
    the translation: ``b . (t x R a) = 0``, i.e. ``t . ((R a) x b) = 0``.  The stacked rows
    ``m_i = (R a_i) x b_i`` have ``t`` in their null space, so ``t_hat`` is the smallest
    right singular vector (iteratively reweighted against outlying tracks).  This is far
    better conditioned than decomposing an essential matrix on a few dozen points: it uses
    every correspondence, needs no RANSAC threshold, and on a plane the rows are all
    proportional to ``b_i x t`` whose null space is still exactly ``t`` (the direction
    stays observable; the *depth* does not).

    The constraint cannot give the sign (``t`` and ``-t`` both satisfy it); cheirality
    does: the sign is the one that puts the majority of the tracks the reweighting kept in
    front of both cameras (:func:`_cheirality_sign`).  No earlier frame is consulted, so
    the first frame of a loss is measured like every other.  Returns None when the rows do
    not single out a direction (pure rotation, too few tracks).
    """
    a = unit_bearings(camera, previous_px)
    b = unit_bearings(camera, current_px)
    n = a.shape[0]
    if n < max(min_inliers, 6):
        return None
    rows = _cross(a @ rotation.T, b)
    scale = np.linalg.norm(rows, axis=1)
    keep = scale > 1e-12
    if np.count_nonzero(keep) < min_inliers:
        return None
    rows = rows[keep]
    a, b = a[keep], b[keep]
    weights = np.ones(rows.shape[0])
    direction: FloatArray | None = None
    for _ in range(4):
        _, singular, vt = np.linalg.svd(rows * weights[:, None], full_matrices=False)
        if not np.isfinite(singular).all() or singular[1] <= 0.0:
            return None
        direction = np.asarray(vt[-1], np.float64)
        residual = rows @ direction
        spread = 1.4826 * float(np.median(np.abs(residual - np.median(residual))))
        spread = max(spread, 1e-12)
        weights = 1.0 / (1.0 + (residual / (2.0 * spread)) ** 2)
    if direction is None or singular[2] > 0.5 * singular[1]:
        return None  # no direction singled out: unobservable motion
    t_hat = direction / max(float(np.linalg.norm(direction)), 1e-300)
    # Cheirality on the tracks the reweighting kept (weight > 1/2: residual within twice
    # the robust spread); gross outliers would only dilute the vote.
    kept = weights > 0.5
    t_hat = _cheirality_sign(rotation, a[kept], b[kept], t_hat) * t_hat
    return np.asarray(-rotation.T @ t_hat, np.float64)


def essential_motion(
    previous_px: npt.ArrayLike,
    current_px: npt.ArrayLike,
    camera: Camera,
    gate_px: float,
    min_inliers: int = 12,
) -> tuple[FloatArray, FloatArray] | None:
    """One-frame translation direction from tracked corners, in the earlier camera.

    The tracker's forward-backward-verified correspondences give ``X_b = R X_a + t`` with
    ``|t| = 1``; the camera centre of ``b`` in ``a`` is ``-R^T t``, which is the unit
    direction the camera travelled.  Monocular geometry cannot measure the *length* of
    that step, but the direction is measured, and it is what turns the coast through a
    loss from a constant-velocity guess into visual odometry: the length comes from the
    last measured step (map units per frame), the direction from this frame's rays.

    Returns ``(R, d)`` with ``d = -R^T t`` the unit displacement of camera b's centre in
    camera a's coordinates - the same convention as :func:`translation_direction` - and
    the sign of ``t`` resolved by ``recoverPose``'s cheirality test.  That test discards
    points beyond ``distanceThresh`` baselines (50 by default), and one video frame's step
    is a few thousandths of the scene depth, so the default discards essentially every
    point and the decomposition fails; far points are legitimate here, as in the
    bootstrap.  None when the pair is degenerate (pure rotation, too few inliers, or the
    essential matrix does not decompose).
    """
    a = as_pixels(previous_px, "previous_px")
    b = as_pixels(current_px, "current_px")
    if a.shape != b.shape:
        raise ValueError("pixel arrays must have the same shape")
    if a.shape[0] < max(min_inliers, 12):
        return None
    try:
        essential, mask = cv2.findEssentialMat(
            a, b, camera.K, method=cv2.RANSAC, prob=0.999, threshold=float(gate_px)
        )
    except cv2.error:
        return None
    if essential is None or mask is None or essential.shape != (3, 3):
        return None
    inliers = np.asarray(mask).reshape(-1).astype(bool)
    if np.count_nonzero(inliers) < min_inliers:
        return None
    _, rotation, translation, pose_mask, _ = cv2.recoverPose(
        essential, a, b, camera.K, distanceThresh=1.0e7, mask=inliers.astype(np.uint8).copy()
    )
    if np.count_nonzero(pose_mask) < min_inliers:
        return None
    t = np.asarray(translation, np.float64).reshape(3)
    norm = float(np.linalg.norm(t))
    if not np.isfinite(norm) or norm <= 1e-12:
        return None
    R = np.asarray(rotation, np.float64)
    # Centre of camera b in camera a: X_b = 0 => X_a = -R^T t.
    return R, np.asarray(-R.T @ (t / norm), np.float64)


__all__ = [
    "epipolar_distances_px",
    "epipolar_noise_sigma_px",
    "essential_motion",
    "lowest_motion",
    "refine_essential",
    "rotation_from_tracks",
    "sampson_distance_px",
    "translation_direction",
]
