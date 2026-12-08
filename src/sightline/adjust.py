"""Bundle adjustment: Levenberg-Marquardt with the Schur complement and analytic Jacobians.

Objective
---------
``sum_o rho(|u_o - pi(K (R_k X_j + t_k))|)`` over the observations ``o``; ``rho`` is Huber on
the residual norm at ``1.345 sigma`` (95 % Gaussian efficiency).  Points are eliminated
exactly (3x3 blocks) and the reduced camera system over the free poses is solved densely:
with ``C_j = L_j L_j^T`` (closed-form Cholesky per point) and ``V = W L^-T`` scattered into
a dense ``(6 F) x (3 L)`` matrix, ``S = A - V V^T`` is one symmetric product.

After convergence every observation beyond the 99.9 % chi-square removal quantile is marked
an outlier and the problem is re-solved without it: Huber caps an outlier's pull but keeps
it, so a slipped track would otherwise re-enter every later adjustment.  So is an
observation of a point behind its camera in the initial estimate (if there are few).  The
inlier mask is returned for the caller to persist.

Convergence: IRLS (the Huber weight on both rows of a residual) over-estimates the
curvature along every residual beyond ``delta``, so its steps fall short and it converges
only linearly; near the optimum the solver switches to the Huber cost's own Gauss-Newton
Hessian and stops on a gradient test (the model's remaining decrease), see
:func:`solve_window`.

Parameterisation: a free pose is re-linearised at ``R = exp([phi]x) R0``, ``t = t0 + tau``;
with ``p = R X``, ``X_C = p + t`` and ``r = u - pi(K X_C)``::

    d r / d phi = J_pi [p]x,    d r / d tau = -J_pi,    d r / d X = -J_pi R

Depth observations
------------------
Every observation has a weight (``obs_weight``, default 1): ``sigma_px`` over its own
noise, so that all rows are in the pixel residuals' unit - a keyframe taken under motion
blur measures its keypoints several pixels off, and its rows weigh that much less.

An observation may instead measure the point's depth in its camera (``obs_depth``: the log
of a depth from a single-image depth model).  Its residual is one-dimensional,
``w (log d - log z)`` with ``z = (R X + t)_z``::

    d r / d phi = -(w / z) (p_y, -p_x, 0),   d r / d tau = -(w / z) e_z,   d r / d X = -(w / z) R_3

It shares the robust cost and the outlier pass with the pixel rows; what it adds is the one
thing reprojection cannot measure, the scale.

Gauge: at least two poses are fixed (rotation, translation and scale), or ``unit_baseline``
(one fixed pose and one free pose kept at unit distance, the two-view gauge).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from .camera import Camera
from .noise import CHI2_2DOF_REJECT
from .rigid import Rigid, skew, so3_exp

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]

HUBER_EFFICIENCY_K = 1.345
# The Huber Hessian model keeps this share of the IRLS curvature along a residual beyond
# delta (see solve_window); IRLS is used until an accepted step decreases the cost by less
# than SWITCH (relative), and again whenever a Huber-model step is rejected.
BLEND = 0.2
SWITCH = 1e-3
# Gradient test: (reduced pose decrement, total decrement) in chi-square units, before the
# outlier pass (the outliers are judged at that point) and for convergence.  A decrement
# d bounds the free poses' joint Mahalanobis distance from the model's optimum by sqrt(d).
STAGE_TOLERANCE = (1e-2, 1.0)
TOLERANCE = (1e-3, 0.1)
MAX_TRIALS = 12  # damped trials per linearisation
MAX_BEHIND_SHARE = 0.01  # more observations behind their camera refuse the window


@dataclass(frozen=True, slots=True)
class WindowProblem:
    """Observations of one adjustment, indexed into compact pose/landmark arrays."""

    rotations: FloatArray  # (P, 3, 3) initial R0
    translations: FloatArray  # (P, 3)
    free: BoolArray  # (P,)
    points: FloatArray  # (L, 3) initial landmark means
    obs_pose: IntArray  # (M,)
    obs_point: IntArray  # (M,)
    obs_pixel: FloatArray  # (M, 2)
    # Depth observations (see the module docstring): the measured log depth, NaN on a pixel
    # row; None: every observation is a pixel.  Each row's weight; None: all 1.
    obs_depth: FloatArray | None = None  # (M,)
    obs_weight: FloatArray | None = None  # (M,)


@dataclass(frozen=True, slots=True)
class WindowSolution:
    accepted: bool
    reason: str
    rotations: FloatArray
    translations: FloatArray
    points: FloatArray
    inliers: BoolArray  # (M,) observations kept after the removal pass
    cost_before: float
    cost_after: float
    iterations: int
    median_residual_px: float  # over inlier observations
    rms_residual_px: float
    max_centre_change_ratio: float  # largest free-camera move / median depth
    # The gradient test (see solve_window) passed within the iteration budget.
    converged: bool = False
    # sqrt of the reduced (pose) Gauss-Newton decrement at the last linearisation: the free
    # poses' joint distance from the optimum, in standard deviations.
    gradient_norm: float = float("nan")
    decrement: float = float("nan")  # the whole model's remaining decrease (chi-square)


def _linearize(
    problem: WindowProblem,
    rotations: FloatArray,
    translations: FloatArray,
    points: FloatArray,
    camera: Camera,
    jacobians: bool = True,
) -> tuple[FloatArray, FloatArray | None, FloatArray | None, FloatArray]:
    """Residuals (m,2), d r/d(phi,tau) (m,2,6), d r/d X (m,2,3) and depths (m,)."""
    r_obs = rotations[problem.obs_pose]
    p = np.einsum("oij,oj->oi", r_obs, points[problem.obs_point])
    xc = p + translations[problem.obs_pose]
    z = xc[:, 2]
    zs = np.where(z > 1e-9, z, 1e-9)
    u, j_pi = camera.linearize(xc, zs)
    residual = problem.obs_pixel - u
    measured, weight = problem.obs_depth, problem.obs_weight
    rows = np.empty(0, np.int64)
    if measured is not None:
        rows = np.flatnonzero(np.isfinite(measured))
        residual[rows, 0] = measured[rows] - np.log(zs[rows])
        residual[rows, 1] = 0.0
    if weight is not None:
        residual = residual * weight[:, None]
    if not jacobians:
        return residual, None, None, z
    j_pose = np.concatenate((j_pi @ skew(p), -j_pi), axis=2)
    j_point = -j_pi @ r_obs
    if rows.size:
        slope = -1.0 / zs[rows]
        j_pose[rows], j_point[rows] = 0.0, 0.0
        j_pose[rows, 0, 0], j_pose[rows, 0, 1] = slope * p[rows, 1], -slope * p[rows, 0]
        j_pose[rows, 0, 5] = slope
        j_point[rows, 0] = slope[:, None] * r_obs[rows, 2]
    if weight is not None:
        j_pose, j_point = j_pose * weight[:, None, None], j_point * weight[:, None, None]
    return residual, j_pose, j_point, z


def _huber(e: FloatArray, delta: float, weight: FloatArray | None = None) -> float:
    """:func:`robust_cost` of the residual norms ``e``."""
    cost = np.where(e <= delta, e * e, 2.0 * delta * e - delta * delta)
    return float(np.sum(cost if weight is None else cost * weight))


def _inverse3(m: FloatArray) -> FloatArray:
    """Batched closed-form inverse of 3x3 matrices."""
    a, b, c = m[:, 0, 0], m[:, 0, 1], m[:, 0, 2]
    d, e, f = m[:, 1, 0], m[:, 1, 1], m[:, 1, 2]
    g, h, i = m[:, 2, 0], m[:, 2, 1], m[:, 2, 2]
    co = np.stack(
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
    det = a * co[:, 0, 0] + b * co[:, 1, 0] + c * co[:, 2, 0]
    # A singular block is a point the window does not determine; the caller drops the
    # non-finite covariance (``_point_covariances``).  The division is allowed to overflow
    # rather than being clamped to a falsely small variance.
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return co / det[:, None, None]


class _Structure:
    """What stays fixed through a solve: observation order, indices and scatter targets.

    Observations are reordered once: those of free poses first, grouped by pose, so that
    every pose's observations are a contiguous slice (``bounds``).  Arrays are
    component-first (rows are components, columns observations).  ``pairs`` are the
    distinct (free pose, point) combinations, the non-zero 6x3 blocks of the pose/point
    coupling ``W``; ``dense`` scatters a pair's block into the dense ``(6 F) x (3 L)``
    matrix the reduced camera system is formed from.
    """

    def __init__(self, problem: WindowProblem, n_free: int) -> None:
        n_poses, n_points = problem.rotations.shape[0], problem.points.shape[0]
        self.n_free, self.n_points = n_free, n_points
        free_index = np.full(n_poses, n_free, np.int64)
        free_index[problem.free] = np.arange(n_free)
        key = free_index[problem.obs_pose]
        self.order = np.argsort(key, kind="stable")  # internal -> problem observation index
        self.pose, self.point = problem.obs_pose[self.order], problem.obs_point[self.order]
        self.pixel = np.ascontiguousarray(problem.obs_pixel[self.order].T)
        self.depth_rows: IntArray | None = None
        if problem.obs_depth is not None:
            measured = problem.obs_depth[self.order]
            self.depth_rows = np.flatnonzero(np.isfinite(measured))
            self.log_depth = measured[self.depth_rows]
        self.weight = None if problem.obs_weight is None else problem.obs_weight[self.order]
        self.n_free_obs = int(np.count_nonzero(key < n_free))
        self.free_of = key[self.order][: self.n_free_obs]
        self.bounds = np.searchsorted(self.free_of, np.arange(n_free + 1))
        # Rotated points of every observation, gathered from all points in all cameras.
        self.rotated = (self.pose[None, :] * 3 + np.arange(3)[:, None]) * n_points
        self.rotated += self.point[None, :]
        self.rotation_of = self.pose[None, :] * 9 + np.arange(9)[:, None]  # R_k entries
        self.translation_of = self.pose[None, :] * 3 + np.arange(3)[:, None]
        self.point_targets = (np.arange(9)[:, None] * n_points + self.point[None, :]).reshape(-1)
        pair_key = self.free_of * n_points + self.point[: self.n_free_obs]
        unique, inverse = np.unique(pair_key, return_inverse=True)
        self.pair_of: IntArray | None = None
        if unique.size == pair_key.size:
            pair_free, pair_point = self.free_of, self.point[: self.n_free_obs]
        else:  # a pose observes a point twice: their blocks add
            self.pair_of = inverse.reshape(-1)
            pair_free, pair_point = unique // n_points, unique % n_points
        self.pair_point = pair_point
        rows = pair_free[None, None, :] * 6 + np.arange(6)[:, None, None]
        columns = pair_point[None, None, :] * 3 + np.arange(3)[None, :, None]
        self.dense = (rows * (3 * n_points) + columns).reshape(-1)

    def pair_blocks(self, blocks: FloatArray) -> FloatArray:
        """Per-observation blocks (..., free observations) summed per pair (..., pairs)."""
        if self.pair_of is None:
            return blocks
        flat = blocks.reshape(-1, blocks.shape[-1])
        count = int(self.pair_point.size)
        target = (np.arange(flat.shape[0])[:, None] * count + self.pair_of[None, :]).reshape(-1)
        summed = np.bincount(target, weights=flat.reshape(-1), minlength=flat.shape[0] * count)
        return summed.reshape(*blocks.shape[:-1], count)


class _Evaluation:
    """Residuals ``(2, m)`` and depths of every observation at one estimate; Jacobians on
    demand (most trial estimates are only asked for their cost)."""

    def __init__(
        self,
        structure: _Structure,
        rotations: FloatArray,
        translations: FloatArray,
        points: FloatArray,
        camera: Camera,
    ) -> None:
        self.structure, self.rotations, self.camera = structure, rotations, camera
        n_poses = rotations.shape[0]
        everywhere = rotations.reshape(3 * n_poses, 3) @ points.T  # (3 P, L)
        p = np.take(everywhere, structure.rotated)  # (3, m): R_k X_j
        xc = p + np.take(translations, structure.translation_of)
        z = xc[2]
        zs = np.where(z > 1e-9, z, 1e-9)
        xy = xc[:2] / zs
        self.residual = structure.pixel - (
            np.array([[camera.fx], [camera.fy]]) * xy + np.array([[camera.cx], [camera.cy]])
        )
        rows = structure.depth_rows
        if rows is not None and rows.size:
            self.residual[0, rows] = structure.log_depth - np.log(zs[rows])
            self.residual[1, rows] = 0.0
        if structure.weight is not None:
            self.residual *= structure.weight
        self.depth = z
        self._p, self._xy, self._zs = p, xy, zs
        self._jacobians: tuple[FloatArray, FloatArray] | None = None

    def norms(self) -> FloatArray:
        r = self.residual
        return np.asarray(np.sqrt(r[0] * r[0] + r[1] * r[1]), np.float64)

    def jacobians(self) -> tuple[FloatArray, FloatArray]:
        """``d r / d (phi, tau)`` (2, 6, m) and ``d r / d X`` (2, 3, m)."""
        if self._jacobians is None:
            self._jacobians = self._jacobians_now()
        return self._jacobians

    def _jacobians_now(self) -> tuple[FloatArray, FloatArray]:
        s, p, (x, y) = self.structure, self._p, self._xy
        a, b = self.camera.fx / self._zs, self.camera.fy / self._zs
        ax, by = a * x, b * y
        j_pose = np.empty((2, 6, x.size))
        j_pose[0, 0], j_pose[0, 1], j_pose[0, 2] = ax * p[1], -(ax * p[0] + a * p[2]), a * p[1]
        j_pose[0, 3], j_pose[0, 4], j_pose[0, 5] = -a, 0.0, ax
        j_pose[1, 0], j_pose[1, 1], j_pose[1, 2] = by * p[1] + b * p[2], -by * p[0], -b * p[0]
        j_pose[1, 3], j_pose[1, 4], j_pose[1, 5] = 0.0, -b, by
        rows = np.take(self.rotations, s.rotation_of)  # (9, m): R_k row-major
        j_point = np.empty((2, 3, x.size))
        j_point[0] = -a * (rows[0:3] - x * rows[6:9])  # -J_pi R
        j_point[1] = -b * (rows[3:6] - y * rows[6:9])
        d = s.depth_rows
        if d is not None and d.size:
            slope = -1.0 / self._zs[d]
            j_pose[:, :, d], j_point[:, :, d] = 0.0, 0.0
            j_pose[0, 0, d], j_pose[0, 1, d], j_pose[0, 5, d] = (
                slope * p[1, d],
                -slope * p[0, d],
                slope,
            )
            j_point[0][:, d] = slope * rows[6:9][:, d]
        if s.weight is not None:
            j_pose *= s.weight
            j_point *= s.weight
        return j_pose, j_point


def _normal_blocks(
    s: _Structure, evaluation: _Evaluation, weight: FloatArray, radial: FloatArray | None
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
    """Point blocks ``C`` (3, 3, L) and ``g_l`` (3, L), pose blocks ``A`` (F, 6, 6) and
    ``g_p`` (F, 6), and the coupling ``W`` (6, 3, pairs).

    The gradients are weighted by ``weight`` (the IRLS weight ``rho'``); so is the
    Gauss-Newton Hessian, less ``radial * r r^T`` per observation when given (see
    :func:`solve_window`).
    """
    j_pose, j_point = evaluation.jacobians()
    r = evaluation.residual
    free = s.n_free_obs

    def weighted(j: FloatArray, part: slice) -> FloatArray:
        """``Wt J`` for the Hessian: (2, k, n) Jacobian rows times the 2x2 weights."""
        w = weight[part]
        if radial is None:
            return np.asarray(j * w, np.float64)
        f, r0, r1 = radial[part], r[0, part], r[1, part]
        f0, f1 = f * r0, f * r1
        out = np.empty_like(j)
        out[0] = (w - f0 * r0) * j[0] - (f0 * r1) * j[1]
        out[1] = (w - f1 * r1) * j[1] - (f0 * r1) * j[0]
        return out

    everything = slice(None)
    jl_h = weighted(j_point, everything)
    c = np.einsum("ikn,iln->kln", jl_h, j_point).reshape(-1)
    c = np.bincount(s.point_targets, weights=c, minlength=9 * s.n_points)
    g_l = np.einsum("ikn,in->kn", j_point * weight, r)
    g_l = np.stack([np.bincount(s.point, weights=row, minlength=s.n_points) for row in g_l])
    jp, jl, rf = j_pose[:, :, :free], j_point[:, :, :free], r[:, :free]
    jp_h = weighted(jp, slice(0, free))
    jp_g = jp * weight[:free]
    a = np.empty((s.n_free, 6, 6))
    g_p = np.empty((s.n_free, 6))
    for k in range(s.n_free):
        part = slice(s.bounds[k], s.bounds[k + 1])
        a[k] = jp_h[0, :, part] @ jp[0, :, part].T + jp_h[1, :, part] @ jp[1, :, part].T
        g_p[k] = jp_g[0, :, part] @ rf[0, part] + jp_g[1, :, part] @ rf[1, part]
    w = s.pair_blocks(np.einsum("ian,icn->acn", jp_h, jl))
    return c.reshape(3, 3, s.n_points), g_l, a, g_p, w


def _cholesky3(c: FloatArray, damping: float) -> FloatArray | None:
    """``L^-1`` (lower triangle as (6, L): 00 10 11 20 21 22) of the damped point blocks
    ``C + damping diag(C) + 1e-12 I = L L^T`` (lower triangle of ``C`` used), or None."""
    d0 = c[0, 0] + damping * c[0, 0] + 1e-12
    d1 = c[1, 1] + damping * c[1, 1] + 1e-12
    d2 = c[2, 2] + damping * c[2, 2] + 1e-12
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        l00 = np.sqrt(d0)
        l10, l20 = c[1, 0] / l00, c[2, 0] / l00
        l11 = np.sqrt(d1 - l10 * l10)
        l21 = (c[2, 1] - l20 * l10) / l11
        l22 = np.sqrt(d2 - l20 * l20 - l21 * l21)
        i00, i11, i22 = 1.0 / l00, 1.0 / l11, 1.0 / l22
        i10 = -l10 * i00 * i11
        i21 = -l21 * i11 * i22
        i20 = -(i21 * l10 + i22 * l20) * i00
        inverse = np.stack((i00, i10, i11, i20, i21, i22))
    if not np.all(np.isfinite(inverse)):
        return None
    return inverse


def _kept(s: _Structure, active: FloatArray, usable: BoolArray, n_points: int) -> FloatArray:
    """``active`` with every point on at least two observations: a point left with fewer
    would slide along its ray, so its usable observations are kept; one with fewer than two
    usable observations is frozen (none active)."""
    weak = np.bincount(s.point, weights=active, minlength=n_points) < 2
    active = np.where(weak[s.point] & usable, 1.0, active)
    frozen = np.bincount(s.point, weights=active, minlength=n_points) < 2
    return np.where(frozen[s.point], 0.0, active)


def _removed(
    s: _Structure,
    evaluation: _Evaluation,
    usable: BoolArray,
    n_points: int,
    sigma2: float,
) -> FloatArray:
    """The outlier pass: observations beyond the 99.9 % chi-square quantile drop out."""
    r = evaluation.residual
    outlier = r[0] * r[0] + r[1] * r[1] > CHI2_2DOF_REJECT * sigma2
    return _kept(s, np.where(outlier | ~usable, 0.0, 1.0), usable, n_points)


def _step(
    model: tuple[FloatArray, ...], damping: float, s: _Structure, dense: FloatArray
) -> tuple[FloatArray, FloatArray, float, float] | None:
    """The damped step ``(dp (6F,), dl (L, 3))`` with its predicted cost decrease and the
    reduced (pose) part of it, or None when the damped system is not positive definite.

    For the model ``cost + 2 g.d + d^T H d`` and ``(H + mu D) d = -g`` the predicted decrease
    is ``-g.d + mu d^T D d``; with the points eliminated, the pose part is ``rhs.dp``.
    """
    c, gl, a, gp, coupling = model
    n_free, n_points = s.n_free, s.n_points
    inverse = _cholesky3(c, damping)  # C = L L^T, as L^-1
    if inverse is None:
        return None
    i00, i10, i11, i20, i21, i22 = inverse
    # Reduced camera system S = A - W C^-1 W^T = A - V V^T with V = W L^-T.
    q00, q10, q11, q20, q21, q22 = inverse[:, s.pair_point]
    v = np.empty_like(coupling)
    v[:, 0] = coupling[:, 0] * q00
    v[:, 1] = coupling[:, 0] * q10 + coupling[:, 1] * q11
    v[:, 2] = coupling[:, 0] * q20 + coupling[:, 1] * q21 + coupling[:, 2] * q22
    dense.reshape(-1)[s.dense] = v.reshape(-1)
    schur = -(dense @ dense.T)
    ad = a + damping * (a * np.eye(6)) + 1e-12 * np.eye(6)
    for i in range(n_free):
        schur[6 * i : 6 * i + 6, 6 * i : 6 * i + 6] += ad[i]
    # W C^-1 g_l = V (L^-1 g_l)
    y = np.stack((i00 * gl[0], i10 * gl[0] + i11 * gl[1], i20 * gl[0] + i21 * gl[1] + i22 * gl[2]))
    rhs = -gp.reshape(-1) + dense @ y.T.reshape(-1)
    try:
        dp = np.linalg.solve(schur, rhs)
    except np.linalg.LinAlgError:
        return None
    # dl = C^-1 (-g_l - W^T dp) = -L^-T (L^-1 g_l + V^T dp)
    u = y + (dp @ dense).reshape(n_points, 3).T
    dl = np.stack(
        (-(i00 * u[0] + i10 * u[1] + i20 * u[2]), -(i11 * u[1] + i21 * u[2]), -(i22 * u[2])),
        axis=1,
    )
    step = dp.reshape(n_free, 6)
    scaled = float(np.sum(np.einsum("kii->ki", a) * step * step)) + float(
        np.sum(c[0, 0] * dl[:, 0] ** 2 + c[1, 1] * dl[:, 1] ** 2 + c[2, 2] * dl[:, 2] ** 2)
    )
    slope = float(gp.reshape(-1) @ dp) + float(np.sum(gl.T * dl))
    return dp, dl, -slope + damping * scaled, float(rhs @ dp)


def _moved(
    problem: WindowProblem,
    rotations: FloatArray,
    translations: FloatArray,
    points: FloatArray,
    step: FloatArray,
    dl: FloatArray,
    unit_baseline: bool,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """The estimate after a step: free poses ``exp(phi) R``, ``t + tau``; points ``X + dX``."""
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
    return trial_r, trial_t, trial_x


def solve_window(
    problem: WindowProblem,
    camera: Camera,
    sigma_px: float,
    *,
    iterations: int = 10,
    unit_baseline: bool = False,
    reject_outliers: bool = True,
    min_fixed: int = 2,
) -> WindowSolution:
    """Levenberg-Marquardt over the free poses and every point; validated before acceptance.

    Each linearisation's model is IRLS (weight ``rho'`` on both rows of a residual) until the
    decrease slows down, then the Huber cost's own Gauss-Newton Hessian (see ``BLEND``);
    the damping follows Nielsen's gain-ratio rule.  The solve is converged when the model's
    remaining decrease is below ``TOLERANCE`` (chi-square) for the poses with the points
    eliminated and in all.  Stage 0 runs to ``STAGE_TOLERANCE`` (or ``iterations``
    linearisations), then the outlier pass, then up to ``iterations`` more.

    ``min_fixed=1`` leaves the scale free: a null direction the damping regularises, which
    leaves every residual (and so the cost) unchanged.
    """
    m = problem.obs_pose.size
    n_points = problem.points.shape[0]

    def reject(reason: str, before: float = float("nan")) -> WindowSolution:
        return WindowSolution(
            False,
            reason,
            problem.rotations,
            problem.translations,
            problem.points,
            np.ones(m, bool),
            before,
            float("nan"),
            0,
            float("nan"),
            float("nan"),
            float("nan"),
        )

    if not np.any(problem.free):
        return reject("no free pose")
    if unit_baseline:
        if problem.free.size != 2 or problem.free[0] or not problem.free[1]:
            return reject("unit_baseline needs exactly [fixed, free] poses")
    elif np.count_nonzero(~problem.free) < min_fixed:
        return reject(f"gauge needs at least {min_fixed} fixed poses")
    if np.any(np.bincount(problem.obs_point, minlength=n_points) < 2):
        return reject("every landmark needs two observations")
    n_free = int(np.count_nonzero(problem.free))
    if 2 * m < 6 * n_free + 3 * n_points:
        return reject("underdetermined window")

    delta = HUBER_EFFICIENCY_K * sigma_px
    sigma2 = sigma_px**2
    structure = _Structure(problem, n_free)
    rotations = problem.rotations.copy()
    translations = problem.translations.copy()
    points = problem.points.copy()
    current = _Evaluation(structure, rotations, translations, points, camera)
    # An observation of a point behind its camera cannot be fitted: the camera passed the
    # point, or the track slid.  A few are outliers from the start (else the window is
    # refused, as a broken estimate); a point left with fewer than two others is frozen.
    usable = current.depth > 0
    if np.count_nonzero(~usable) > MAX_BEHIND_SHARE * m:
        return reject("initial estimate has points behind cameras")
    active = _kept(structure, usable.astype(np.float64), usable, n_points)
    dense = np.zeros((6 * n_free, 3 * n_points))  # V = W L^-T; its zeros never change
    before = cost = _huber(current.norms(), delta, active)
    damping, nu = 1e-4, 2.0
    done = used = 0
    removal = reject_outliers  # the outlier pass is still to come
    blended = False  # Hessian model: IRLS until the decrease slows down
    converged = False
    pose_decrement = total_decrement = float("nan")
    while True:
        if used == iterations:  # this stage's budget is spent
            if not removal:
                break
            removal, used, blended = False, 0, False
            active = _removed(structure, current, usable, n_points, sigma2)
            cost = _huber(current.norms(), delta, active)
            continue
        used += 1
        done += 1
        e = current.norms()
        w = np.where(e <= delta, 1.0, delta / np.maximum(e, 1e-300)) * active
        # The Huber cost has no curvature along a residual beyond delta: its own
        # Gauss-Newton weight there is w (I - r r^T / e^2).  IRLS (w I) over-estimates the
        # curvature of every such observation, ~30-40 % of the inliers at 1.345 sigma on a
        # 2-D norm, so its steps fall short (actual / predicted decrease 1.3-2) and it
        # converges linearly.  The Huber model keeps BLEND of the IRLS curvature along r:
        # without any, a point whose observations all lie beyond delta has a singular block.
        radial = np.where(e > delta, (1.0 - BLEND) * w / np.maximum(e * e, 1e-300), 0.0)
        models: dict[bool, tuple[FloatArray, ...]] = {}
        accepted = relinearise = False
        for _ in range(MAX_TRIALS):
            if blended not in models:
                models[blended] = _normal_blocks(structure, current, w, radial if blended else None)
            step = _step(models[blended], damping, structure, dense)
            if step is None:
                damping *= nu
                nu *= 2.0
                continue
            dp, dl, predicted, reduced = step
            pose_decrement, total_decrement = reduced / sigma2, predicted / sigma2
            # Gradient test: the model's remaining decrease, for the poses after the points
            # are eliminated and in all, in chi-square units (only the Huber model's).
            pose_tol, total_tol = STAGE_TOLERANCE if removal else TOLERANCE
            if blended and pose_decrement < pose_tol and total_decrement < total_tol:
                if not removal:
                    converged = True
                    break
                removal, used = False, 0
                removed = _removed(structure, current, usable, n_points, sigma2)
                if np.any(removed != active):
                    active, blended, relinearise = removed, False, True
                    cost = _huber(current.norms(), delta, active)
                    break
                if pose_decrement < TOLERANCE[0] and total_decrement < TOLERANCE[1]:
                    converged = True
                    break
            trial_r, trial_t, trial_x = _moved(
                problem, rotations, translations, points, dp.reshape(n_free, 6), dl, unit_baseline
            )
            trial = _Evaluation(structure, trial_r, trial_t, trial_x, camera)
            trial_cost = (
                _huber(trial.norms(), delta, active)
                if np.all(trial.depth[usable] > 0)
                else float("inf")
            )
            if trial_cost < cost:
                gain = (cost - trial_cost) / predicted if predicted > 0 else 0.0
                relative = (cost - trial_cost) / max(cost, 1e-300)
                rotations, translations, points, cost = trial_r, trial_t, trial_x, trial_cost
                current = trial
                # Nielsen's damping update from the gain ratio.
                damping = max(damping * max(1.0 / 3.0, 1.0 - (2.0 * gain - 1.0) ** 3), 1e-9)
                nu = 2.0
                blended = blended or relative < SWITCH
                accepted = True
                break
            if blended:  # the Huber model over-reached: the IRLS model is a safe bound
                blended = False
                continue
            damping *= nu
            nu *= 2.0
        if converged:
            break
        if not (accepted or relinearise):
            break  # no decrease within the damping range

    after = cost
    kept_obs = active > 0.5  # in the solver's observation order
    inliers = np.empty(m, bool)
    inliers[structure.order] = kept_obs
    z = current.depth
    # The residual statistics (the caller's estimate of ``sigma_px``) are of the pixel rows in
    # pixels, unweighted: a row's weight is stated relative to ``sigma_px``, so weighted
    # residuals would measure ``sigma_px`` through itself - and did, running it to zero
    # (each smaller sigma made the next frames read noisier and weigh less).
    pixel_rows = np.ones(m, bool)
    if structure.depth_rows is not None:
        pixel_rows[structure.depth_rows] = False
    norms = current.norms()
    if structure.weight is not None:
        norms = norms / np.where(structure.weight > 0, structure.weight, 1.0)
    norms = norms[kept_obs & pixel_rows]
    median = float(np.median(norms)) if norms.size else float("nan")
    rms = float(np.sqrt(np.mean(norms**2))) if norms.size else float("nan")
    if not np.all(z[kept_obs] > 0.0):
        return reject("a point moved behind a camera", before)
    if not after <= before:
        return reject("robust objective did not decrease", before)
    centres0 = -np.einsum("pji,pj->pi", problem.rotations, problem.translations)
    centres1 = -np.einsum("pji,pj->pi", rotations, translations)
    change = float(
        np.max(np.linalg.norm(centres1 - centres0, axis=1)) / max(float(np.median(z)), 1e-300)
    )
    return WindowSolution(
        True,
        "accepted",
        rotations,
        translations,
        points,
        inliers,
        before,
        after,
        done,
        median,
        rms,
        change,
        converged,
        float(np.sqrt(max(pose_decrement, 0.0))),
        total_decrement,
    )


def problem_from_poses(
    poses: list[Rigid],
    fixed: int | npt.NDArray[np.bool_],
    points: FloatArray,
    obs_pose: IntArray,
    obs_point: IntArray,
    obs_pixel: FloatArray,
    obs_depth: FloatArray | None = None,
    obs_weight: FloatArray | None = None,
) -> WindowProblem:
    """Assemble a problem; ``fixed`` is a count of leading gauge poses or a boolean mask."""
    count = len(poses)
    free = (
        np.arange(count) >= fixed
        if isinstance(fixed, int)
        else ~np.asarray(fixed, bool).reshape(count)
    )
    return WindowProblem(
        rotations=np.stack([p.R for p in poses]).astype(np.float64),
        translations=np.stack([p.t for p in poses]).astype(np.float64),
        free=free,
        points=np.asarray(points, np.float64).reshape(-1, 3),
        obs_pose=np.asarray(obs_pose, np.int64),
        obs_point=np.asarray(obs_point, np.int64),
        obs_pixel=np.asarray(obs_pixel, np.float64).reshape(-1, 2),
        obs_depth=None if obs_depth is None else np.asarray(obs_depth, np.float64),
        obs_weight=None if obs_weight is None else np.asarray(obs_weight, np.float64),
    )


__all__ = [
    "WindowProblem",
    "WindowSolution",
    "problem_from_poses",
    "solve_window",
]
