"""Sim(3) pose graph: close loops in a monocular map by spreading the drift, never by steps.

Monocular drift has seven degrees of freedom - rotation, translation *and scale* - so a loop
is closed over similarities, not rigid motions: a rigid graph cannot rescale the part of the
path that shrank and bends it instead (Strasdat, Montiel, Davison, RSS 2010, Sec. IV; the
essential graph of ORB-SLAM, T-RO 2015, Appendix).

Conventions
-----------
A node is a keyframe pose as a similarity ``S = (R, t, s)`` acting as ``X -> s R X + t``
(world -> camera; the map's ``T_CL`` is ``s = 1``).  Tangent vectors are
``xi = (upsilon, omega, sigma)`` (Sophus order): ``R = Exp(omega)``, ``s = e^sigma`` and
``t = W(omega, sigma) upsilon``.  An edge ``(a, b, Z)`` measures the similarity taking
camera-``a`` coordinates to camera-``b`` coordinates; its residual

    d = log(Z S_a S_b^-1)                                     (zero when the nodes agree)

lives in camera ``b``'s frame and units, so a residual ``sigma`` of 0.01 is a 1 % scale
disagreement.  Nodes move by left perturbation ``S <- exp(delta) S``, which gives the
Jacobians ``dd/d delta_a = J_l^-1(d) Ad_Z`` and ``dd/d delta_b = -J_r^-1(d)``
(Strasdat's thesis, eqs. 5.21-5.22), evaluated here to second order in ``ad_d``.

What keeps a closure free of steps is the information, not the solver: each edge is
whitened by its own square-root information, so a loop's error is distributed along the
chain in proportion to each step's variance; loop edges carry a Huber kernel so one wrong
revisit cannot pull its keyframes against their neighbours.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import scipy.sparse as sparse
import scipy.sparse.linalg as sparse_linalg
from scipy.stats import chi2

from .noise import CONFIDENCE
from .rigid import skew, so3_exp, so3_log

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]

_SMALL = 1e-9
# chi^2 quantiles, 7 degrees of freedom.  A loop edge beyond the gates' confidence at the
# solution disagrees with the rest of the graph by more than its own information allows.
CHI2_7DOF_99 = float(chi2.ppf(CONFIDENCE, 7))
CHI2_7DOF_MEDIAN = float(chi2.ppf(0.5, 7))
RELATIVE_TOLERANCE = 1e-6  # a step that buys less than this share of the cost ends the solve


@dataclass(frozen=True, slots=True)
class Sim3:
    """A batch of similarities ``X -> s R X + t`` (leading dimensions are the batch)."""

    R: FloatArray  # (..., 3, 3) rotation
    t: FloatArray  # (..., 3) translation, target units
    s: FloatArray  # (...,) scale, > 0

    @classmethod
    def rigid(cls, R: FloatArray, t: FloatArray) -> Sim3:
        return cls(np.asarray(R, np.float64), np.asarray(t, np.float64), np.ones(np.shape(t)[:-1]))

    def __getitem__(self, index: npt.ArrayLike) -> Sim3:
        i = np.asarray(index)
        return Sim3(self.R[i], self.t[i], self.s[i])

    def __matmul__(self, other: Sim3) -> Sim3:
        """``(self @ other)(X) = self(other(X))``."""
        return Sim3(
            self.R @ other.R,
            self.s[..., None] * np.einsum("...ij,...j->...i", self.R, other.t) + self.t,
            self.s * other.s,
        )

    def inverse(self) -> Sim3:
        Rt = np.swapaxes(self.R, -1, -2)
        return Sim3(
            Rt, -np.einsum("...ij,...j->...i", Rt, self.t) / self.s[..., None], 1.0 / self.s
        )

    def act(self, X: FloatArray) -> FloatArray:
        """Apply each similarity to its own point(s): ``(..., 3)`` -> ``(..., 3)``."""
        return np.asarray(self.s[..., None] * np.einsum("...ij,...j->...i", self.R, X) + self.t)

    def centre(self) -> FloatArray:
        """The camera centre in world coordinates: the point mapped to the origin."""
        return np.asarray(-np.einsum("...ji,...j->...i", self.R, self.t) / self.s[..., None])


def _w_matrix(phi: FloatArray, sigma: FloatArray) -> FloatArray:
    """``W = A [phi]x + B [phi]x^2 + C I`` with Sophus' branches (``sim_details.hpp``).

    (The ORB-SLAM g2o fork drops a ``-1`` from ``B`` in the small-angle branch.)
    """
    theta = np.linalg.norm(phi, axis=-1)
    K = skew(phi)
    s = np.exp(sigma)
    small_sigma = np.abs(sigma) < _SMALL
    small_theta = theta < _SMALL
    sg = np.where(small_sigma, 1.0, sigma)
    th = np.where(small_theta, 1.0, theta)
    C = np.where(small_sigma, 1.0, (s - 1.0) / sg)
    a, b, c = s * np.sin(th), s * np.cos(th), th**2 + sg**2
    A = np.where(
        small_sigma,
        np.where(small_theta, 0.5, (1.0 - np.cos(th)) / th**2),
        np.where(small_theta, ((sg - 1.0) * s + 1.0) / sg**2, (a * sg + (1.0 - b) * th) / (th * c)),
    )
    B = np.where(
        small_sigma,
        np.where(small_theta, 1.0 / 6.0, (th - np.sin(th)) / th**3),
        np.where(
            small_theta,
            (s * 0.5 * sg**2 + s - 1.0 - sg * s) / sg**3,
            (C - ((b - 1.0) * sg + a * th) / c) / th**2,
        ),
    )
    return np.asarray(
        A[..., None, None] * K + B[..., None, None] * (K @ K) + C[..., None, None] * np.eye(3),
        np.float64,
    )


def exp(xi: FloatArray) -> Sim3:
    """``(..., 7)`` tangent vectors ``(upsilon, omega, sigma)`` -> similarities."""
    upsilon, phi, sigma = xi[..., :3], xi[..., 3:6], xi[..., 6]
    W = _w_matrix(phi, sigma)
    return Sim3(so3_exp(phi), np.einsum("...ij,...j->...i", W, upsilon), np.exp(sigma))


def log(S: Sim3) -> FloatArray:
    """Similarities -> ``(..., 7)`` tangent vectors; inverse of :func:`exp`."""
    phi = so3_log(S.R)
    sigma = np.log(S.s)
    upsilon = np.linalg.solve(_w_matrix(phi, sigma), S.t[..., None])[..., 0]
    return np.concatenate((upsilon, phi, sigma[..., None]), axis=-1)


def adjoint(S: Sim3) -> FloatArray:
    """``Ad_S`` with ``S exp(x) S^-1 = exp(Ad_S x)`` (Sophus ``Sim3::Adj``), ``(..., 7, 7)``."""
    out = np.zeros((*S.s.shape, 7, 7))
    out[..., :3, :3] = S.s[..., None, None] * S.R
    out[..., :3, 3:6] = skew(S.t) @ S.R
    out[..., :3, 6] = -S.t
    out[..., 3:6, 3:6] = S.R
    out[..., 6, 6] = 1.0
    return out


def small_adjoint(d: FloatArray) -> FloatArray:
    """``ad_d`` (the Lie bracket ``[d, .]``) for tangent vectors ``(..., 7)``."""
    tau, phi, varsigma = d[..., :3], d[..., 3:6], d[..., 6]
    out = np.zeros((*d.shape[:-1], 7, 7))
    out[..., :3, :3] = skew(phi) + varsigma[..., None, None] * np.eye(3)
    out[..., :3, 3:6] = skew(tau)
    out[..., :3, 6] = -tau
    out[..., 3:6, 3:6] = skew(phi)
    return out


@dataclass(frozen=True, slots=True)
class Edges:
    """Relative-similarity measurements between nodes (see the module conventions)."""

    a: IntArray  # (m,) source node
    b: IntArray  # (m,) target node
    Z: Sim3  # (m,) measured: camera-a coordinates -> camera-b coordinates
    sqrt_information: FloatArray  # (m, 7, 7) L with L^T L = information of the residual
    robust: BoolArray  # (m,) Huber kernel on this edge (loop edges; never the chain)


def residuals(nodes: Sim3, edges: Edges) -> FloatArray:
    """``(m, 7)`` residuals ``log(Z S_a S_b^-1)``, unwhitened."""
    return log(edges.Z @ nodes[edges.a] @ nodes[edges.b].inverse())


@dataclass(frozen=True, slots=True)
class Solution:
    nodes: Sim3
    chi2: FloatArray  # (m,) whitened squared residual of every edge at the solution
    cost_before: float
    cost_after: float
    iterations: int
    converged: bool = False  # stopped because a step no longer helped, not at the cap


def _cost(whitened: FloatArray, robust: BoolArray, huber: float) -> tuple[float, FloatArray]:
    """Robust cost and the IRLS weight of each edge (Huber on the whitened residual norm)."""
    norm = np.linalg.norm(whitened, axis=1)
    weight = np.ones(norm.size)
    outside = robust & (norm > huber)
    weight[outside] = huber / norm[outside]
    rho = np.where(outside, 2.0 * huber * norm - huber**2, norm**2)
    return float(np.sum(rho)), weight


def jacobian(nodes: Sim3, edges: Edges, free: BoolArray) -> sparse.csr_matrix:
    """The whitened residuals' Jacobian ``(7 m, 7 n_free)`` at ``nodes`` (rows per edge)."""
    n = nodes.s.shape[0]
    column = -np.ones(n, np.int64)
    column[free] = np.arange(int(np.count_nonzero(free)))
    d = residuals(nodes, edges)
    L = edges.sqrt_information
    ad = small_adjoint(d)
    ad2 = ad @ ad
    J_a = np.einsum("mij,mjk->mik", L, (np.eye(7) - 0.5 * ad + ad2 / 12.0) @ adjoint(edges.Z))
    J_b = -np.einsum("mij,mjk->mik", L, np.eye(7) + 0.5 * ad + ad2 / 12.0)
    rows, cols, values = [], [], []
    for J, node in ((J_a, edges.a), (J_b, edges.b)):
        use = np.flatnonzero(free[node])
        r = (use[:, None, None] * 7 + np.arange(7)[None, :, None]).repeat(7, axis=2)
        c = (column[node[use]][:, None, None] * 7 + np.arange(7)[None, None, :]).repeat(7, axis=1)
        rows.append(r.ravel())
        cols.append(c.ravel())
        values.append(J[use].ravel())
    return sparse.csr_matrix(
        (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
        shape=(7 * edges.a.size, 7 * int(np.count_nonzero(free))),
    )


def redundancy(nodes: Sim3, edges: Edges, free: BoolArray, groups: list[BoolArray]) -> list[float]:
    """Each edge group's share of the residual degrees of freedom (Foerstner's redundancy).

    ``r_g = 7 m_g - trace(J_g H^-1 J_g^T)`` with ``H = J^T J``, computed exactly - one
    back-substitution per row of the group on a single factorisation - for every group but
    the largest, which takes the rest of the total ``7 m - 7 n_free``.  (A random-probe trace
    estimate was useless here: with six orders of magnitude between the graph's directions
    it put the chain's share above its own row count and the links' below zero.)
    """
    J = jacobian(nodes, edges, free)
    H = (J.T @ J).tocsc()
    unknowns = H.shape[0]
    factor = sparse_linalg.splu(H + 1e-12 * sparse.identity(unknowns, format="csc"))
    sizes = [7 * int(np.count_nonzero(g)) for g in groups]
    largest = int(np.argmax(sizes))
    total = 7.0 * edges.a.size - unknowns
    out = [0.0] * len(groups)
    for k, group in enumerate(groups):
        if k == largest:
            continue
        rows = np.flatnonzero(np.repeat(group, 7))
        Jg = J[rows]
        solved = factor.solve(np.asarray(Jg.T.toarray(), np.float64))  # H^-1 J_g^T
        out[k] = float(sizes[k] - np.sum(Jg.multiply(solved.T)))
    out[largest] = float(total - sum(out))
    return out


@dataclass(frozen=True, slots=True)
class Gravity:
    """A prior on every node's roll: a hand-held camera is held upright.

    Upright constrains the roll, not the pitch - the camera looks up at ceilings and down at
    floors, and its image's vertical axis tilts with it - but the image's horizontal axis
    stays level.  ``axis`` is that axis in the camera frame, ``down`` the world's down;
    each node's residual ``(R^T axis) . down`` is whitened by ``sigma``, the measured spread
    of the camera's roll.  One node's prior is weak; a segment's hundreds of keyframes hold
    its tilt to about a degree, which no loop link may then overturn.
    """

    axis: FloatArray  # (3,) camera frame: the image's horizontal axis
    down: FloatArray  # (3,) world frame
    sigma: float


@dataclass(frozen=True, slots=True)
class Scale:
    """A measurement of each node's scale: the depth model measured the keyframe's depth in
    one unit, so its node's scale (map units per output unit) is ``reference`` to within
    ``sigma`` (of the log; ``inf``: not measured).  Without it nothing in a pose graph of a
    monocular map says what size a stretch is, and the loop links spread their error into
    the scales (house video, 100-160 s: x0.12 to x1.42)."""

    reference: FloatArray  # (n,)
    sigma: FloatArray  # (n,)


def _gravity_residuals(nodes: Sim3, gravity: Gravity) -> FloatArray:
    """``(n,)`` whitened residuals of the gravity prior."""
    seen = np.einsum("nji,j->ni", nodes.R, gravity.axis)  # R^T axis
    return np.asarray(seen @ gravity.down / gravity.sigma, np.float64)


def optimise(
    initial: Sim3,
    edges: Edges,
    fixed: BoolArray,
    *,
    huber: float = 3.0,
    iterations: int = 30,
    gravity: Gravity | None = None,
    scale: Scale | None = None,
) -> Solution:
    """Levenberg-Marquardt over the free nodes (``fixed`` nodes hold the gauge).

    Sparse normal equations, solved exactly each step; the damping is Marquardt's (scaled by
    the Hessian diagonal).  Stops when a step lowers the cost by less than
    ``RELATIVE_TOLERANCE`` of itself (1e-10 never stopped in the flat valleys of a long
    chain: house video, 100 s, the cost fell 5.5 % over 550 iterations).
    """
    n = initial.s.shape[0]
    free = ~np.asarray(fixed, bool)
    column = -np.ones(n, np.int64)
    column[free] = np.arange(int(np.count_nonzero(free)))
    unknowns = 7 * int(np.count_nonzero(free))
    nodes = initial
    m = edges.a.size
    L = edges.sqrt_information

    def evaluate(state: Sim3) -> tuple[FloatArray, FloatArray, float, FloatArray]:
        d = residuals(state, edges)
        whitened = np.einsum("mij,mj->mi", L, d)
        cost, weight = _cost(whitened, edges.robust, huber)
        if gravity is not None:
            cost += float(np.sum(_gravity_residuals(state, gravity)[free] ** 2))
        if scale is not None:
            cost += float(np.sum((np.log(state.s / scale.reference) / scale.sigma)[free] ** 2))
        return d, whitened, cost, weight

    d, whitened, cost, weight = evaluate(nodes)
    cost_before = cost
    damping = 1e-4
    done = 0
    converged = False
    for done in range(1, iterations + 1):  # noqa: B007 - the count is reported
        ad = small_adjoint(d)
        ad2 = ad @ ad
        J_a = np.einsum("mij,mjk->mik", L, (np.eye(7) - 0.5 * ad + ad2 / 12.0) @ adjoint(edges.Z))
        J_b = -np.einsum("mij,mjk->mik", L, np.eye(7) + 0.5 * ad + ad2 / 12.0)
        root = np.sqrt(weight)
        rows, cols, values = [], [], []
        for J, node in ((J_a, edges.a), (J_b, edges.b)):
            use = np.flatnonzero(free[node])
            r = (use[:, None, None] * 7 + np.arange(7)[None, :, None]).repeat(7, axis=2)
            c = (column[node[use]][:, None, None] * 7 + np.arange(7)[None, None, :]).repeat(
                7, axis=1
            )
            rows.append(r.ravel())
            cols.append(c.ravel())
            values.append((J[use] * root[use, None, None]).ravel())
        jacobian = sparse.csr_matrix(
            (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
            shape=(7 * m, unknowns),
        )
        H = (jacobian.T @ jacobian).tocsc()
        g = jacobian.T @ (whitened * root[:, None]).ravel()
        if gravity is not None:
            # d(down . R^T exp(-phi) a)/d phi = down^T R^T [a]x, in each free node's rotation.
            use = np.flatnonzero(free)
            block = (
                np.einsum("i,nli,lk->nk", gravity.down, nodes.R[use], skew(gravity.axis))
                / gravity.sigma
            )
            r_g = _gravity_residuals(nodes, gravity)[use]
            rows_g = np.repeat(np.arange(use.size), 3)
            cols_g = (column[use][:, None] * 7 + 3 + np.arange(3)[None, :]).ravel()
            j_g = sparse.csr_matrix((block.ravel(), (rows_g, cols_g)), shape=(use.size, unknowns))
            H = (H + j_g.T @ j_g).tocsc()
            g = g + j_g.T @ r_g.ravel()
        if scale is not None:
            # d log s / d sigma = 1 (``exp(delta) @ node`` multiplies the scale by e^sigma).
            at = column[free] * 7 + 6
            weight = 1.0 / scale.sigma[free] ** 2
            prior = sparse.csr_matrix((weight, (at, at)), shape=(unknowns, unknowns))
            H = (H + prior).tocsc()
            g[at] += np.log(nodes.s / scale.reference)[free] * weight
        diagonal = sparse.diags(np.maximum(H.diagonal(), 1e-12))
        improved = False
        while damping < 1e10:
            step = sparse_linalg.spsolve((H + damping * diagonal).tocsc(), -g).reshape(-1, 7)
            delta = np.zeros((n, 7))
            delta[free] = step
            trial = exp(delta) @ nodes
            d_t, whitened_t, cost_t, weight_t = evaluate(trial)
            if cost_t < cost:
                gain = (cost - cost_t) / max(cost, 1e-300)
                nodes, d, whitened, cost, weight = trial, d_t, whitened_t, cost_t, weight_t
                damping = max(damping / 3.0, 1e-12)
                improved = gain > RELATIVE_TOLERANCE
                break
            damping *= 5.0
        if not improved:
            # No step lowers the cost: a minimum - unless the cost is not a number at all.
            converged = bool(np.isfinite(cost))
            break
    chi2 = np.sum(whitened**2, axis=1)
    return Solution(nodes, chi2, cost_before, cost, done, converged)


__all__ = [
    "CHI2_7DOF_99",
    "CHI2_7DOF_MEDIAN",
    "Edges",
    "Gravity",
    "Scale",
    "Sim3",
    "Solution",
    "adjoint",
    "exp",
    "jacobian",
    "log",
    "optimise",
    "redundancy",
    "residuals",
    "small_adjoint",
]
