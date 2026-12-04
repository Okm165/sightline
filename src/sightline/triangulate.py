"""Multi-view point estimation with the poses held fixed.

Conventions: poses are ``T_CL`` (local -> camera), pixels belong to the processed
image of ``camera``, all geometry is float64.  Nothing here commits state.

Point model
-----------
For landmark ``j`` with observations ``u_o`` in cameras ``(R_o, t_o)``::

    u_o = pi(K (R_o X_j + t_o)) + e_o,      e_o ~ N(0, sigma^2 I_2)

``refine_points`` minimises ``sum_o |u_o - pi(.)|^2`` per landmark with the
poses held fixed (batched Levenberg-Marquardt) and returns the conditional
Gaussian ``N(X_j, sigma^2 H_j^-1)`` with ``H_j = sum_o J_o^T J_o``.  Holding the
poses fixed ignores their uncertainty and the pose/point cross-terms, so the
covariance is a lower bound on the joint marginal.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from .camera import Camera
from .frames import Config
from .motion import as_pixels

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]
IntArray = npt.NDArray[np.int64]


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
        x, r = points.T[:, self.owner], self.rotation
        return np.stack(
            [
                r[k, 0] * x[0] + r[k, 2] * x[2] + r[k, 1] * x[1] + self.translation[k]
                for k in range(3)
            ]
        )

    def evaluate(
        self, camera: Camera, points: FloatArray
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Residuals (2, M), their squared norm (inf behind the camera), d pixel / d X (2, 3, M)."""
        seen, r = self.in_camera(points), self.rotation
        safe = np.where(seen[2] > 1e-12, seen[2], np.nan)
        residual = np.empty_like(self.pixel)
        jacobian = np.empty((2, 3, safe.size))
        for k, (f, c) in enumerate(((camera.fx, camera.cx), (camera.fy, camera.cy))):
            u = seen[k] / safe
            residual[k] = self.pixel[k] - (f * u + c)
            jacobian[k] = (f / safe) * r[k] + (-f * u / safe) * r[2]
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

    def gradient(self, jacobian: FloatArray, residual: FloatArray) -> FloatArray:
        known = np.isfinite(jacobian[0, 0])
        rows = jacobian[0] * residual[0] + jacobian[1] * residual[1]
        return np.column_stack([self.total(np.where(known, row, 0.0)) for row in rows])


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
    shift = np.zeros((count, 3))
    np.add.at(shift, owner, centres)
    shift /= np.maximum(views, 1.0)[:, None]
    # X = X' + c  =>  R X + t = R X' + (t + R c)
    t_shift = trans + np.einsum("oij,oj->oi", rot, shift[owner])
    projection = np.concatenate((rot, t_shift[:, :, None]), axis=2)  # (M, 3, 4)
    row_x = rays[:, 0, None] * projection[:, 2] - projection[:, 0]
    row_y = rays[:, 1, None] * projection[:, 2] - projection[:, 1]
    normal = np.zeros((count, 4, 4))
    np.add.at(
        normal, owner, row_x[:, :, None] * row_x[:, None, :] + row_y[:, :, None] * row_y[:, None, :]
    )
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
    config: Config,
    iterations: int = 6,
    min_views: int | None = None,
    max_relative_sigma: float | None = None,
) -> PointEstimates:
    """Fixed-pose batched LM refinement, outlier-observation rejection and gates.

    A landmark is valid with at least ``min_views`` (default
    ``config.min_landmark_views``) inlier observations, all in
    front of their cameras, a positive-definite, conditioned information matrix,
    positive mean depth, and a worst-axis relative sigma (``sqrt(lambda_max)`` of the
    covariance over the mean depth) at most ``max_relative_sigma`` (default
    ``config.max_relative_sigma``; ``inf`` keeps every determined point).  The
    covariance is ``sigma_px^2 H^-1``, conditional on the poses (see the module notes).
    """
    limit = config.max_relative_sigma if max_relative_sigma is None else float(max_relative_sigma)
    means = np.array(initial, dtype=np.float64, copy=True).reshape(-1, 3)
    count = means.shape[0]
    px = as_pixels(pixels, "pixels")
    rot = np.asarray(rotations, np.float64).reshape(-1, 3, 3)
    trans = np.asarray(translations, np.float64).reshape(-1, 3)
    owner = np.asarray(landmark, np.int64).reshape(-1)
    sigma2 = config.pixel_sigma_px**2
    gate2 = config.chi2_2dof * sigma2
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
    for stage in range(2):  # stage 1 refits without the gated outlier observations
        residual, r2, jac = obs.evaluate(camera, points)
        cost = obs.total(r2)
        for _ in range(iterations):
            h = obs.information(jac)
            scale = np.maximum(np.trace(h, axis1=1, axis2=2) / 3.0, 1e-30)
            lhs = h + (damping * scale)[:, None, None] * np.eye(3)
            solvable = active & np.isfinite(cost) & (np.linalg.det(lhs) > 0)
            step = np.zeros((count, 3))
            if np.any(solvable):
                g = obs.gradient(jac, residual)
                step[solvable] = np.linalg.solve(lhs[solvable], g[solvable][:, :, None])[:, :, 0]
            trial = points + step
            t_residual, t_r2, t_jac = obs.evaluate(camera, trial)
            t_cost = obs.total(t_r2)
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
        if stage == 0:
            near = r2 <= gate2
            use, obs = use[near], obs.select(near)

    means[active] = points[active]
    residual, r2, jac = obs.evaluate(camera, points)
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
    needed = config.min_landmark_views if min_views is None else min_views
    gated = active & (views >= needed) & ~behind & conditioned
    measured = gated & (mean_depth > 0.0) & (relative <= limit)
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
    config: Config,
    min_views: int | None = None,
    max_relative_sigma: float | None = None,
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
        config,
        min_views=min_views,
        max_relative_sigma=max_relative_sigma,
    )


__all__ = ["PointEstimates", "estimate_points", "refine_points", "triangulate_linear"]
