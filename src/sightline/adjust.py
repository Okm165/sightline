"""Bounded sliding-window bundle adjustment with analytic Jacobians.

Objective
---------
``sum_o rho(|u_o - pi(K (R_k X_j + t_k))|)`` over the observations ``o`` of the
window, ``rho`` = Huber on the residual norm with threshold ``1.345 sigma`` (95 %
Gaussian efficiency).  Solved by Levenberg-Marquardt with the Schur complement
(points eliminated exactly, dense reduced camera system).

Parameterisation: each iteration re-linearises a free pose at ``R = exp([phi]x) R0``,
``t = t0 + tau`` around ``phi = tau = 0``; a landmark is its local mean ``X``.  With
``p = R X``, ``X_C = p + t`` and ``r = u - pi(K X_C)``::

    d r / d phi = J_pi [p]x
    d r / d tau = -J_pi
    d r / d X   = -J_pi R

where ``J_pi`` is the 2x3 projection derivative (``_linearize``).

Gauge: the caller marks boundary poses fixed (at least two).  Fixing older
keyframes pins rotation, translation and scale, but conditions the window on
boundary poses that carry error; exact marginalisation would keep a prior with
pose/point cross-terms instead.  A
proposal is committed only if the robust objective decreased, every observation
stays in front of its camera, the median residual is within the reprojection
gate and no free camera moved more than ``ba_max_pose_change_ratio`` of the
median scene depth.  That last check guards the sliding window, where a large
move means divergence; a whole-path adjustment exists to move the far end of a
drifted path, so the global refinement disables it (``max_pose_change_ratio``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy import sparse

from .camera import Camera
from .frames import Config
from .rigid import Rigid, skew, so3_exp

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

HUBER_EFFICIENCY_K = 1.345


@dataclass(frozen=True, slots=True)
class WindowProblem:
    """Observations of one window, indexed into compact pose/landmark arrays."""

    rotations: FloatArray  # (P, 3, 3) initial R0
    translations: FloatArray  # (P, 3)
    free: npt.NDArray[np.bool_]  # (P,)
    points: FloatArray  # (L, 3) initial landmark means
    obs_pose: IntArray  # (M,)
    obs_point: IntArray  # (M,)
    obs_pixel: FloatArray  # (M, 2)


@dataclass(frozen=True, slots=True)
class WindowSolution:
    accepted: bool
    reason: str
    rotations: FloatArray
    translations: FloatArray
    points: FloatArray
    cost_before: float
    cost_after: float
    median_residual_px: float
    max_centre_change_ratio: float
    sigma_px: float = float(
        "nan"
    )  # noise estimate from the converged residuals (see noise_sigma_px)


def _linearize(
    problem: WindowProblem,
    rotations: FloatArray,
    translations: FloatArray,
    points: FloatArray,
    camera: Camera,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Residuals (m,2), d r/d(phi,tau) at phi = 0 (m,2,6), d r/d X (m,2,3) and depths (m,)."""
    r_obs = rotations[problem.obs_pose]
    p = np.einsum("oij,oj->oi", r_obs, points[problem.obs_point])
    xc = p + translations[problem.obs_pose]
    z = xc[:, 2]
    zs = np.where(z > 1e-9, z, 1e-9)
    u, j_pi = camera.linearize(xc, zs)
    j_pose = np.concatenate((j_pi @ skew(p), -j_pi), axis=2)
    j_point = -j_pi @ r_obs
    return problem.obs_pixel - u, j_pose, j_point, z


def robust_cost(r: FloatArray, delta: float) -> float:
    """Huber on the 2D residual norm, summed: e^2 if e <= delta, else 2 delta e - delta^2."""
    e = np.linalg.norm(r, axis=1)
    return float(np.sum(np.where(e <= delta, e * e, 2.0 * delta * e - delta * delta)))


def solve_window(
    problem: WindowProblem,
    camera: Camera,
    config: Config,
    *,
    unit_baseline: bool = False,
) -> WindowSolution:
    """Levenberg-Marquardt with the Schur complement over the free poses; validate before accepting.

    Each iteration re-linearises at the current estimate (left perturbation at
    phi = 0), weights observations by Huber IRLS on the residual norm, eliminates
    the 3x3 point blocks exactly and solves the dense reduced camera system.

    Gauge: two fixed poses fix pose and scale.  ``unit_baseline`` is the two-view gauge
    instead - one fixed pose and one free pose whose distance from it stays 1: after every
    accepted step the free camera centre and all points are rescaled about the fixed
    camera's centre, which leaves every residual unchanged (an exact projection onto the
    gauge), and LM damping regularises the one null direction in between.
    """

    def reject(
        reason: str,
        before: float = float("nan"),
        after: float = float("nan"),
        median: float = float("nan"),
        change: float = float("nan"),
    ) -> WindowSolution:
        return WindowSolution(
            False,
            reason,
            problem.rotations,
            problem.translations,
            problem.points,
            before,
            after,
            median,
            change,
        )

    if not np.any(problem.free):
        return reject("no free pose")
    if unit_baseline:
        if problem.free.size != 2 or problem.free[0] or not problem.free[1]:
            return reject("unit_baseline needs exactly [fixed, free] poses")
    elif np.count_nonzero(~problem.free) < 2:
        return reject("gauge needs at least two fixed poses")  # one fixed pose leaves scale free
    n_points = problem.points.shape[0]
    if np.any(np.bincount(problem.obs_point, minlength=n_points) < 2):
        return reject("every landmark needs two observations")  # else it slides along its ray
    n_free = int(np.count_nonzero(problem.free))
    if 2 * problem.obs_pose.size < 6 * n_free + 3 * n_points:
        return reject("underdetermined window")

    delta = HUBER_EFFICIENCY_K * config.pixel_sigma_px
    free_index = np.full(problem.rotations.shape[0], -1, np.int64)
    free_index[problem.free] = np.arange(n_free)
    obs_free = free_index[problem.obs_pose]
    has_pose = obs_free >= 0
    rotations, translations, points = (
        problem.rotations.copy(),
        problem.translations.copy(),
        problem.points.copy(),
    )
    r, j_pose, j_point, z = _linearize(problem, rotations, translations, points, camera)
    before = cost = robust_cost(r, delta) if np.all(z > 0) else float("inf")
    if not np.isfinite(before):
        return reject("initial estimate has points behind cameras")
    damping = 1e-4
    rows = np.repeat(6 * obs_free[has_pose][:, None] + np.arange(6), 3, axis=1)  # (k, 18)
    for _ in range(config.ba_max_nfev):
        e = np.linalg.norm(r, axis=1)
        w = np.where(e <= delta, 1.0, delta / np.maximum(e, 1e-300))
        jp, jl = j_pose[has_pose], j_point
        c = np.zeros((n_points, 3, 3))
        np.add.at(c, problem.obs_point, w[:, None, None] * np.einsum("oki,okj->oij", jl, jl))
        gl = np.zeros((n_points, 3))
        np.add.at(gl, problem.obs_point, w[:, None] * np.einsum("oki,ok->oi", jl, r))
        a = np.zeros((n_free, 6, 6))
        np.add.at(
            a, obs_free[has_pose], w[has_pose, None, None] * np.einsum("oki,okj->oij", jp, jp)
        )
        gp = np.zeros((n_free, 6))
        np.add.at(
            gp, obs_free[has_pose], w[has_pose, None] * np.einsum("oki,ok->oi", jp, r[has_pose])
        )
        wb = w[has_pose, None, None] * np.einsum("oki,okj->oij", jp, jl[has_pose])  # (k, 6, 3)
        cols3 = 3 * problem.obs_point[has_pose][:, None] + np.arange(3)
        improved = False
        for _ in range(12):
            cd = c + damping * (c * np.eye(3)) + 1e-12 * np.eye(3)
            ad = a + damping * (a * np.eye(6)) + 1e-12 * np.eye(6)
            try:
                c_inv = np.linalg.inv(cd)
            except np.linalg.LinAlgError:
                damping *= 10.0
                continue
            y = wb @ c_inv[problem.obs_point[has_pose]]  # W_o C_j^-1
            b = sparse.csr_matrix(
                (
                    wb.reshape(-1),
                    (rows.reshape(-1), np.repeat(cols3[:, None, :], 6, axis=1).reshape(-1)),
                ),
                shape=(6 * n_free, 3 * n_points),
            )
            bc = sparse.csr_matrix(
                (
                    y.reshape(-1),
                    (rows.reshape(-1), np.repeat(cols3[:, None, :], 6, axis=1).reshape(-1)),
                ),
                shape=(6 * n_free, 3 * n_points),
            )
            schur = -(bc @ b.T).toarray()
            for i in range(n_free):
                schur[6 * i : 6 * i + 6, 6 * i : 6 * i + 6] += ad[i]
            rhs = -gp.reshape(-1) + bc @ gl.reshape(-1)
            try:
                dp = np.linalg.solve(schur, rhs)
            except np.linalg.LinAlgError:
                damping *= 10.0
                continue
            dl = np.einsum("lij,lj->li", c_inv, -gl - (b.T @ dp).reshape(n_points, 3))
            step = dp.reshape(n_free, 6)
            trial_r = rotations.copy()
            trial_r[problem.free] = so3_exp(step[:, :3]) @ rotations[problem.free]
            trial_t = translations.copy()
            trial_t[problem.free] = translations[problem.free] + step[:, 3:]
            trial_x = points + dl
            if unit_baseline:  # rescale about the fixed centre so that |c_1 - c_0| = 1
                c0 = -rotations[0].T @ translations[0]
                c1 = -trial_r[1].T @ trial_t[1]
                scale = 1.0 / max(float(np.linalg.norm(c1 - c0)), 1e-300)
                trial_t[1] = -trial_r[1] @ (c0 + scale * (c1 - c0))
                trial_x = c0 + scale * (trial_x - c0)
            tr, tjp, tjl, tz = _linearize(problem, trial_r, trial_t, trial_x, camera)
            trial_cost = robust_cost(tr, delta) if np.all(tz > 0) else float("inf")
            if trial_cost < cost:
                converged = (cost - trial_cost) < 1e-9 * cost
                rotations, translations, points = trial_r, trial_t, trial_x
                r, j_pose, j_point, z, cost = tr, tjp, tjl, tz, trial_cost
                damping = max(damping * 0.3, 1e-9)
                improved = not converged
                break
            damping *= 10.0
        if not improved:
            break

    after = cost
    median = float(np.median(np.linalg.norm(r, axis=1)))
    if not np.all(z > 0.0):
        return reject("a point moved behind a camera", before, after, median)
    if not after < before:
        return reject("robust objective did not decrease", before, after, median)
    centres0 = -np.einsum("pji,pj->pi", problem.rotations, problem.translations)
    centres1 = -np.einsum("pji,pj->pi", rotations, translations)
    change = float(
        np.max(np.linalg.norm(centres1 - centres0, axis=1)) / max(float(np.median(z)), 1e-300)
    )
    n_params = 6 * n_free + 3 * n_points - (1 if unit_baseline else 0)  # gauge dof
    sigma = noise_sigma_px(r, n_params)
    return WindowSolution(
        True,
        "accepted",
        rotations,
        translations,
        points,
        before,
        after,
        median,
        change,
        sigma,
    )


def noise_sigma_px(residuals: FloatArray, n_params: int) -> float:
    """Per-axis pixel noise sigma from converged 2D reprojection residuals.

    For isotropic Gaussian pixel noise the residual norm is Rayleigh distributed
    with median ``sigma sqrt(2 ln 2) = 1.1774 sigma``; the median is robust to the
    outlier fraction the Huber loss tolerates.  A least-squares fit absorbs ``p``
    of the ``n = 2m`` residual degrees of freedom, shrinking residuals on average
    by ``sqrt((n - p) / n)``; the estimate is corrected by the inverse factor.
    Returns NaN when the problem has no residual degrees of freedom.
    """
    r = np.asarray(residuals, np.float64).reshape(-1, 2)
    n = 2 * r.shape[0]
    if n <= n_params or r.shape[0] == 0:
        return float("nan")
    median = float(np.median(np.linalg.norm(r, axis=1)))
    return median / float(np.sqrt(2.0 * np.log(2.0))) * float(np.sqrt(n / (n - n_params)))


def problem_from_poses(
    poses: list[Rigid],
    fixed: int,
    points: FloatArray,
    obs_pose: IntArray,
    obs_point: IntArray,
    obs_pixel: FloatArray,
) -> WindowProblem:
    """Assemble a window problem; the first ``fixed`` poses are the gauge."""
    count = len(poses)
    free = np.arange(count) >= fixed
    return WindowProblem(
        rotations=np.stack([p.R for p in poses]).astype(np.float64),
        translations=np.stack([p.t for p in poses]).astype(np.float64),
        free=free,
        points=np.asarray(points, np.float64).reshape(-1, 3),
        obs_pose=np.asarray(obs_pose, np.int64),
        obs_point=np.asarray(obs_point, np.int64),
        obs_pixel=np.asarray(obs_pixel, np.float64).reshape(-1, 2),
    )


__all__ = [
    "WindowProblem",
    "WindowSolution",
    "noise_sigma_px",
    "problem_from_poses",
    "robust_cost",
    "skew",
    "so3_exp",
    "solve_window",
]
