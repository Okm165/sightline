"""Multi-view point estimation with the poses held fixed.

Conventions: poses are ``T_CL`` (local -> camera), pixels belong to the processed
image of ``camera``, all geometry is float64.  Nothing here commits state.

Point model
-----------
For landmark ``j`` with observations ``u_o`` in cameras ``(R_o, t_o)``::

    u_o = pi(K (R_o X_j + t_o)) + e_o,      e_o ~ N(0, sigma^2 I_2)

``refine_points`` minimises ``sum_o |u_o - pi(.)|^2`` per landmark with the
poses held fixed (batched Levenberg-Marquardt; a robust Huber pass first gates the
outlier observations) and returns the conditional
Gaussian ``N(X_j, sigma^2 H_j^-1)`` with ``H_j = sum_o J_o^T J_o``.  Holding the
poses fixed ignores their uncertainty and the pose/point cross-terms, so the
covariance is a lower bound on the joint marginal.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from .adjust import HUBER_EFFICIENCY_K
from .camera import Camera
from .motion import as_pixels
from .noise import CHI2_2DOF, CHI2_2DOF_REJECT

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]
IntArray = npt.NDArray[np.int64]

CAUCHY_EFFICIENCY_K = 2.3849  # Cauchy scale for 95 % Gaussian efficiency (sigma units)
RESCUE_ITERATIONS = 3  # per robust pass of :func:`_rescue` (it only decides a gate)


@dataclass(frozen=True, slots=True)
class PointEstimates:
    """Batched conditional point estimates.

    ``inlier_obs`` marks observations whose squared reprojection error passed
    the chi-square gate at the final estimate; ``valid`` marks landmarks that
    satisfy every gate using only their inlier observations.
    """

    means: FloatArray  # (N, 3)
    covariances: FloatArray  # (N, 3, 3), NaN where invalid
    valid: BoolArray  # (N,)
    inlier_obs: BoolArray  # (M,)
    views: IntArray  # (N,) inlier observation count
    relative_sigma: FloatArray  # (N,) sqrt(lambda_max(Sigma)) / mean depth


@dataclass(frozen=True, slots=True)
class _Views:
    """The observations of one fit, component first: every sum below is over whole rows."""

    rotation: FloatArray  # (3, 3, M)
    translation: FloatArray  # (3, M)
    pixel: FloatArray  # (2, M)
    owner: IntArray  # (M,) landmark index
    count: int  # landmarks

    def select(self, which: BoolArray | IntArray) -> _Views:
        return _Views(
            self.rotation[:, :, which],
            self.translation[:, which],
            self.pixel[:, which],
            self.owner[which],
            self.count,
        )

    def total(self, values: FloatArray) -> FloatArray:
        """Sum of a per-observation value over each landmark's observations."""
        return np.bincount(self.owner, weights=values, minlength=self.count)

    def in_camera(self, points: FloatArray) -> FloatArray:
        """``R X + t`` (3, M)."""
        x = np.take(np.ascontiguousarray(points.T), self.owner, axis=1)
        return np.asarray(np.einsum("klm,lm->km", self.rotation, x) + self.translation)

    def evaluate(
        self, camera: Camera, points: FloatArray
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Residuals (2, M), their squared norm (inf behind the camera), d pixel / d X (2, 3, M)."""
        seen, r = self.in_camera(points), self.rotation
        inverse = 1.0 / np.where(seen[2] > 1e-12, seen[2], np.nan)
        residual = np.empty_like(self.pixel)
        jacobian = np.empty((2, 3, inverse.size))
        for k, (f, c) in enumerate(((camera.fx, camera.cx), (camera.fy, camera.cy))):
            u = seen[k] * inverse
            residual[k] = self.pixel[k] - (f * u + c)
            jacobian[k] = (f * inverse) * (r[k] - u * r[2])
        r2 = residual[0] ** 2 + residual[1] ** 2
        return residual, np.where(np.isfinite(r2), r2, np.inf), jacobian

    def information(self, jacobian: FloatArray) -> FloatArray:
        """``sum J^T J`` per landmark (count, 3, 3); observations without a Jacobian add nothing."""
        h = np.empty((self.count, 3, 3))
        known = np.isfinite(jacobian[0, 0])
        for i in range(3):
            for j in range(i + 1):
                product = jacobian[0, i] * jacobian[0, j] + jacobian[1, i] * jacobian[1, j]
                h[:, i, j] = h[:, j, i] = self.total(np.where(known, product, 0.0))
        return h

    def normal_equations(
        self, jacobian: FloatArray, residual: FloatArray, weight: FloatArray | None
    ) -> tuple[FloatArray, FloatArray]:
        """``sum w J^T J`` (count, 3, 3) and ``sum w J^T r`` (count, 3) in one pass."""
        known = np.isfinite(jacobian[0, 0])
        products = np.empty((9, known.size))
        for row, (i, j) in enumerate(_LOWER):
            products[row] = jacobian[0, i] * jacobian[0, j] + jacobian[1, i] * jacobian[1, j]
        products[6:] = jacobian[0] * residual[0] + jacobian[1] * residual[1]
        products = _weighted(known, products, weight)
        target = (np.arange(9)[:, None] * self.count + self.owner[None, :]).reshape(-1)
        sums = np.bincount(target, weights=products.reshape(-1), minlength=9 * self.count).reshape(
            9, self.count
        )
        h = np.empty((self.count, 3, 3))
        for row, (i, j) in enumerate(_LOWER):
            h[:, i, j] = h[:, j, i] = sums[row]
        return h, np.ascontiguousarray(sums[6:].T)


_LOWER = ((0, 0), (1, 0), (1, 1), (2, 0), (2, 1), (2, 2))


def _fit(
    camera: Camera,
    obs: _Views,
    points: FloatArray,
    active: BoolArray,
    damping: FloatArray,
    iterations: int,
    robust: _Robust | None,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Batched per-landmark Levenberg-Marquardt, least squares or ``robust``.

    Updates ``points`` in place; returns the final residuals, squared residuals and
    Jacobians of ``obs`` and the damping.
    """
    count = points.shape[0]
    residual, r2, jac = obs.evaluate(camera, points)
    cost = obs.total(r2 if robust is None else robust.loss(r2))
    for _ in range(iterations):
        weight = None if robust is None else robust.weight(r2)
        h, g = obs.normal_equations(jac, residual, weight)
        scale = np.maximum(np.trace(h, axis1=1, axis2=2) / 3.0, 1e-30)
        lhs = h + (damping * scale)[:, None, None] * np.eye(3)
        adjugate, det = _adjugate3(lhs)
        solvable = active & np.isfinite(cost) & (det > 0)
        step = np.zeros((count, 3))
        if np.any(solvable):
            step[solvable] = (
                np.einsum("nij,nj->ni", adjugate[solvable], g[solvable]) / det[solvable, None]
            )
        trial = points + step
        t_residual, t_r2, t_jac = obs.evaluate(camera, trial)
        t_cost = obs.total(t_r2 if robust is None else robust.loss(t_r2))
        better = solvable & (t_cost < cost)
        points[better] = trial[better]
        damping = np.where(better, damping * 0.3, damping * 10.0)
        moved = better[obs.owner]
        np.copyto(residual, t_residual, where=moved)
        np.copyto(r2, t_r2, where=moved)
        np.copyto(jac, t_jac, where=moved)
        cost = np.where(better, t_cost, cost)
        if not np.any(solvable & (damping < 1e8)):
            break
    return residual, r2, jac, damping


def _rescue(
    camera: Camera,
    obs: _Views,
    points: FloatArray,
    active: BoolArray,
    near: BoolArray,
    gate2: float,
    sigma_px: float,
) -> BoolArray:
    """The gate after a robust refit, for landmarks the least-squares gate stripped.

    One grossly slipped observation drags a least-squares point until the gate rejects
    good observations with it, or all of them.  A landmark that lost two or more (losing
    one is the gate doing its job) is refitted robustly and re-gated; the result replaces
    the least-squares one (its gate and, as the refit's start, its point) only when
    strictly more, and a majority of its observations pass: a track inconsistent as a
    whole (drifting, or on a moving object) is not rescued by whichever few of its views
    happen to agree.  With two observations a slip cannot be told from either view, and
    the Huber minimum is flat between them, so those keep the least-squares gate.
    """
    total = np.bincount(obs.owner, minlength=obs.count)
    kept = np.bincount(obs.owner, weights=near, minlength=obs.count)
    candidates = active & (total >= 3) & (kept <= total - 2)
    if not np.any(candidates):
        return near
    # A compact sub-problem: only the candidates' landmarks and observations.
    chosen = np.flatnonzero(candidates)
    compact = np.full(obs.count, -1, np.int64)
    compact[chosen] = np.arange(chosen.size)
    rows = np.flatnonzero(candidates[obs.owner])
    sub = obs.select(rows)
    sub = _Views(sub.rotation, sub.translation, sub.pixel, compact[sub.owner], chosen.size)
    robust = points[chosen]
    every = np.ones(chosen.size, bool)
    # Huber (convex) finds the basin; its pull by a gross outlier is bounded but not zero,
    # enough to push a good observation past the gate, so Cauchy (redescending) follows.
    # Then a least-squares polish on what passes the removal quantile, and the gate for
    # every observation at that estimate.
    huber = _Robust(HUBER_EFFICIENCY_K * sigma_px)
    _fit(camera, sub, robust, every, np.full(chosen.size, 1e-3), RESCUE_ITERATIONS, huber)
    cauchy = _Robust(CAUCHY_EFFICIENCY_K * sigma_px, cauchy=True)
    _, r2, _, _ = _fit(
        camera, sub, robust, every, np.full(chosen.size, 1e-3), RESCUE_ITERATIONS, cauchy
    )
    loose = gate2 * CHI2_2DOF_REJECT / CHI2_2DOF
    _fit(camera, sub.select(r2 <= loose), robust, every, np.full(chosen.size, 1e-3), 3, None)
    _, r2, _ = sub.evaluate(camera, robust)
    passed = r2 <= gate2
    count = np.bincount(sub.owner, weights=passed, minlength=chosen.size)
    improved = (count > kept[chosen]) & (2 * count > total[chosen])
    if not np.any(improved):
        return near
    take = improved[sub.owner]
    near = near.copy()
    near[rows[take]] = passed[take]
    points[chosen[improved]] = robust[improved]
    return near


def pose_jacobian(camera: Camera, seen: FloatArray) -> FloatArray:
    """d pixel / d (phi, dt) (n, 2, 6) of camera-frame points ``seen`` (n, 3).

    The perturbation is ``X_C -> exp(phi) X_C + dt``; NaN where a point is not in front.
    """
    x, y, z = np.asarray(seen, np.float64).T
    inverse = 1.0 / np.where(z > 1e-12, z, np.nan)
    u, v = x * inverse, y * inverse
    j_pose = np.zeros((z.size, 2, 6))
    j_pose[:, 0, 0] = -camera.fx * u * v
    j_pose[:, 0, 1] = camera.fx * (1.0 + u * u)
    j_pose[:, 0, 2] = -camera.fx * v
    j_pose[:, 0, 3] = camera.fx * inverse
    j_pose[:, 0, 5] = -camera.fx * u * inverse
    j_pose[:, 1, 0] = -camera.fy * (1.0 + v * v)
    j_pose[:, 1, 1] = camera.fy * u * v
    j_pose[:, 1, 2] = camera.fy * u
    j_pose[:, 1, 4] = camera.fy * inverse
    j_pose[:, 1, 5] = -camera.fy * v * inverse
    return j_pose


def _pose_noise(
    camera: Camera, obs: _Views, points: FloatArray, pose_cov: FloatArray, sigma2: float
) -> FloatArray:
    """``sum J^T C_o J`` per landmark (count, 3, 3) with ``C_o`` pixel plus pose noise.

    ``C_o = sigma^2 I + J_pose Sigma_pose J_pose^T`` where ``J_pose`` is d pixel /
    d (phi, dt) of the observing camera (``X_C -> exp(phi) X_C + dt``).
    """
    j_pose = pose_jacobian(camera, obs.in_camera(points).T)
    c = sigma2 * np.eye(2) + j_pose @ pose_cov @ np.transpose(j_pose, (0, 2, 1))
    _, _, jac = obs.evaluate(camera, points)
    j_point = np.transpose(jac, (2, 0, 1))  # (M, 2, 3)
    blocks = (np.transpose(j_point, (0, 2, 1)) @ c @ j_point).reshape(-1, 9)
    blocks = np.where(np.isfinite(blocks), blocks, 0.0)
    out = np.stack([obs.total(blocks[:, k]) for k in range(9)], axis=1)
    return out.reshape(obs.count, 3, 3)


def _adjugate3(m: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Adjugates and determinants of 3x3 matrices (n, 3, 3): ``m^-1 = adj / det``."""
    a, b, c = m[:, 0, 0], m[:, 0, 1], m[:, 0, 2]
    d, e, f = m[:, 1, 0], m[:, 1, 1], m[:, 1, 2]
    g, h, i = m[:, 2, 0], m[:, 2, 1], m[:, 2, 2]
    adjugate = np.stack(
        (
            e * i - f * h,
            c * h - b * i,
            b * f - c * e,
            f * g - d * i,
            a * i - c * g,
            c * d - a * f,
            d * h - e * g,
            b * g - a * h,
            a * e - b * d,
        ),
        axis=1,
    ).reshape(-1, 3, 3)
    det = a * adjugate[:, 0, 0] + b * adjugate[:, 1, 0] + c * adjugate[:, 2, 0]
    return adjugate, det


def _weighted(known: BoolArray, values: FloatArray, weight: FloatArray | None) -> FloatArray:
    out = np.where(known, values, 0.0)
    return out if weight is None else out * weight


@dataclass(frozen=True, slots=True)
class _Robust:
    """A robust loss of the residual norm ``e`` at scale ``delta``, from ``e^2``.

    Huber (convex: ``e^2`` inside ``delta``, ``2 delta e - delta^2`` beyond) or Cauchy
    (redescending: ``delta^2 log(1 + e^2 / delta^2)``, whose pull vanishes for gross
    outliers); ``inf`` stays ``inf``.
    """

    delta: float
    cauchy: bool = False

    def loss(self, r2: FloatArray) -> FloatArray:
        d2 = self.delta * self.delta
        if self.cauchy:
            return np.asarray(d2 * np.log1p(r2 / d2), np.float64)
        e = np.sqrt(r2)
        return np.where(e <= self.delta, r2, 2.0 * self.delta * e - d2)

    def weight(self, r2: FloatArray) -> FloatArray:
        """The IRLS weight ``rho'(e^2)``."""
        if self.cauchy:
            return np.asarray(1.0 / (1.0 + r2 / (self.delta * self.delta)), np.float64)
        e = np.sqrt(r2)
        return np.where(e <= self.delta, 1.0, self.delta / np.maximum(e, 1e-300))


def triangulate_linear(
    camera: Camera,
    pixels: npt.ArrayLike,
    rotations: npt.ArrayLike,
    translations: npt.ArrayLike,
    landmark: npt.ArrayLike,
    count: int,
) -> tuple[FloatArray, BoolArray]:
    """Multi-view homogeneous DLT on normalised rays, batched over landmarks.

    Each observation contributes rows ``x P3 - P1`` and ``y P3 - P2`` of
    ``P = [R | t']`` where the local frame is shifted to the landmark's mean
    observing camera centre for conditioning.  The solution is the eigenvector
    of the smallest eigenvalue of the summed 4x4 normal matrix.  Points whose
    homogeneous coordinate vanishes (at or beyond infinity) are invalid.
    """
    px = as_pixels(pixels, "pixels")
    rot = np.asarray(rotations, np.float64).reshape(-1, 3, 3)
    trans = np.asarray(translations, np.float64).reshape(-1, 3)
    owner = np.asarray(landmark, np.int64).reshape(-1)
    if not (px.shape[0] == rot.shape[0] == trans.shape[0] == owner.size):
        raise ValueError("observation arrays must share their first dimension")
    rays = camera.rays(px)
    centres = -np.einsum("oji,oj->oi", rot, trans)
    views = np.bincount(owner, minlength=count).astype(np.float64)
    shift = np.stack([np.bincount(owner, weights=row, minlength=count) for row in centres.T], 1)
    shift /= np.maximum(views, 1.0)[:, None]
    # X = X' + c  =>  R X + t = R X' + (t + R c)
    t_shift = trans + np.einsum("oij,oj->oi", rot, shift[owner])
    projection = np.concatenate((rot, t_shift[:, :, None]), axis=2)  # (M, 3, 4)
    row_x = rays[:, 0, None] * projection[:, 2] - projection[:, 0]
    row_y = rays[:, 1, None] * projection[:, 2] - projection[:, 1]
    outer = np.einsum("mi,mj->ijm", row_x, row_x) + np.einsum("mi,mj->ijm", row_y, row_y)
    target = (np.arange(16)[:, None] * count + owner[None, :]).reshape(-1)
    normal = np.bincount(target, weights=outer.reshape(-1), minlength=16 * count)
    normal = np.ascontiguousarray(normal.reshape(4, 4, count).transpose(2, 0, 1))
    _, vectors = np.linalg.eigh(normal)
    homogeneous = vectors[:, :, 0]
    w = homogeneous[:, 3]
    ok = (views >= 2) & np.isfinite(w) & (np.abs(w) > 1e-9)
    means = np.full((count, 3), np.nan)
    means[ok] = homogeneous[ok, :3] / w[ok, None] + shift[ok]
    return means, ok


def refine_points(
    camera: Camera,
    initial: npt.ArrayLike,
    pixels: npt.ArrayLike,
    rotations: npt.ArrayLike,
    translations: npt.ArrayLike,
    landmark: npt.ArrayLike,
    sigma_px: float,
    *,
    min_views: int = 2,
    max_relative_sigma: float = float("inf"),
    iterations: int = 6,
    pose_covariances: npt.ArrayLike | None = None,
) -> PointEstimates:
    """Fixed-pose batched LM refinement, outlier-observation rejection and gates.

    A least-squares fit, the chi-square gate at its estimate (see :func:`_rescue` for
    landmarks it strips), then a least-squares refit on the observations that passed.

    A landmark is valid with at least ``min_views`` inlier observations, all in
    front of their cameras, a positive-definite, conditioned information matrix,
    positive mean depth, and a worst-axis relative sigma (``sqrt(lambda_max)`` of the
    covariance over the mean depth) at most ``max_relative_sigma`` (``inf`` keeps every
    determined point).  The
    covariance is ``sigma_px^2 H^-1``, conditional on the poses (see the module notes).

    ``pose_covariances`` (per observation, 6x6 over the camera-frame perturbation
    ``X_C -> exp(phi) X_C + dt``, order ``(phi, dt)``) are the observing poses' own
    uncertainties.  With them the covariance (and so the gate) is the estimator's under
    pixel noise *and* pose noise, ``H^-1 (sum J^T C_o J) H^-1`` with
    ``C_o = sigma^2 I + J_pose Sigma_pose J_pose^T``: at a small baseline an error of the
    poses' relative orientation reads as parallax common to every point they see, so a
    point whose depth rests on less parallax than the poses can vouch for is not measured.
    """
    limit = float(max_relative_sigma)
    means = np.array(initial, dtype=np.float64, copy=True).reshape(-1, 3)
    count = means.shape[0]
    px = as_pixels(pixels, "pixels")
    rot = np.asarray(rotations, np.float64).reshape(-1, 3, 3)
    trans = np.asarray(translations, np.float64).reshape(-1, 3)
    owner = np.asarray(landmark, np.int64).reshape(-1)
    sigma2 = sigma_px**2
    gate2 = CHI2_2DOF * sigma2
    active = np.all(np.isfinite(means), axis=1)
    points = np.where(active[:, None], means, 0.0)
    use = np.flatnonzero(active[owner]).astype(np.int64)
    obs = _Views(
        np.ascontiguousarray(rot.transpose(1, 2, 0)),
        np.ascontiguousarray(trans.T),
        np.ascontiguousarray(px.T),
        owner,
        count,
    ).select(use)

    damping = np.full(count, 1e-3)
    _, r2, _, damping = _fit(camera, obs, points, active, damping, iterations, None)
    near = r2 <= gate2
    near = _rescue(camera, obs, points, active, near, gate2, sigma_px)
    use, obs = use[near], obs.select(near)
    # Least-squares refit without the gated outlier observations.
    _fit(camera, obs, points, active, damping, iterations, None)

    means[active] = points[active]
    _, r2, jac = obs.evaluate(camera, points)
    near = r2 <= gate2
    inlier = np.zeros(owner.size, bool)
    inlier[use[near]] = True
    views = np.bincount(obs.owner[near], minlength=count)
    h = obs.information(np.where(near, jac, np.nan))
    depth = obs.in_camera(points)[2]
    mean_depth = obs.total(np.where(near, depth, 0.0)) / np.maximum(views, 1)
    behind = np.bincount(obs.owner[~(depth > 0.0)], minlength=count) > 0

    eig = np.full((count, 3), np.nan)
    finite_h = np.all(np.isfinite(h.reshape(count, 9)), axis=1)
    eig[finite_h] = np.linalg.eigvalsh(h[finite_h])
    positive = finite_h & (eig[:, 0] > 0.0)
    # A positive eigenvalue is not enough: a nearly singular normal matrix inverts to
    # garbage (and can raise outright).  The condition number bounds how much of the
    # covariance is signal, so points beyond it are reported as degenerate rather than
    # given a covariance that float64 cannot represent.
    conditioned = positive & (eig[:, 2] <= 1e12 * np.maximum(eig[:, 0], 1e-300))
    relative = np.full(count, np.inf)
    relative[positive] = np.sqrt(sigma2 / eig[positive, 0]) / np.maximum(
        mean_depth[positive], 1e-300
    )
    needed = min_views
    gated = active & (views >= needed) & ~behind & conditioned
    total: FloatArray | None = None
    if pose_covariances is not None and np.any(gated):
        pose_cov = np.asarray(pose_covariances, np.float64).reshape(-1, 6, 6)
        if pose_cov.shape[0] != owner.size:
            raise ValueError("pose_covariances needs one 6x6 per observation")
        noise = _pose_noise(camera, obs.select(near), points, pose_cov[use[near]], sigma2)
        total = np.full((count, 3, 3), np.nan)
        try:
            h_inv = np.linalg.inv(h[gated])
        except np.linalg.LinAlgError:
            h_inv = np.linalg.pinv(h[gated])
        sandwich = h_inv @ noise[gated] @ h_inv
        total[gated] = 0.5 * (sandwich + np.transpose(sandwich, (0, 2, 1)))
        worst = np.linalg.eigvalsh(total[gated])[:, 2]
        relative[gated] = np.sqrt(np.maximum(worst, 0.0)) / np.maximum(mean_depth[gated], 1e-300)
    measured = gated & (mean_depth > 0.0) & (relative <= limit)
    if total is not None:
        measured &= np.all(np.isfinite(total.reshape(count, 9)), axis=1)
        valid = measured.copy()
        covariance = np.where(measured[:, None, None], total, np.nan)
        return PointEstimates(
            means=means,
            covariances=covariance,
            valid=valid,
            inlier_obs=inlier & valid[owner],
            views=views.astype(np.int64),
            relative_sigma=relative,
        )
    valid = measured.copy()
    covariance = np.full((count, 3, 3), np.nan)
    if np.any(measured):
        try:
            inv = np.linalg.inv(h[measured]) * sigma2
            covariance[measured] = 0.5 * (inv + np.transpose(inv, (0, 2, 1)))
        except np.linalg.LinAlgError:
            # Belt and braces: a single singular matrix in the batch must not cost the
            # run.  The point has no representable covariance, so it is not valid.
            for index in np.flatnonzero(measured):
                try:
                    one = np.linalg.inv(h[index]) * sigma2
                except np.linalg.LinAlgError:
                    measured[index] = False
                    valid[index] = False
                    continue
                covariance[index] = 0.5 * (one + one.T)
    return PointEstimates(
        means=means,
        covariances=covariance,
        valid=valid,
        inlier_obs=inlier & valid[owner],
        views=views.astype(np.int64),
        relative_sigma=relative,
    )


def estimate_points(
    camera: Camera,
    pixels: npt.ArrayLike,
    rotations: npt.ArrayLike,
    translations: npt.ArrayLike,
    landmark: npt.ArrayLike,
    count: int,
    sigma_px: float,
    *,
    min_views: int = 2,
    max_relative_sigma: float = float("inf"),
    pose_covariances: npt.ArrayLike | None = None,
) -> PointEstimates:
    """Linear multi-view initialisation followed by :func:`refine_points`."""
    initial, _ = triangulate_linear(camera, pixels, rotations, translations, landmark, count)
    return refine_points(
        camera,
        initial,
        pixels,
        rotations,
        translations,
        landmark,
        sigma_px,
        min_views=min_views,
        max_relative_sigma=max_relative_sigma,
        pose_covariances=pose_covariances,
    )


__all__ = [
    "PointEstimates",
    "estimate_points",
    "pose_jacobian",
    "refine_points",
    "triangulate_linear",
]
