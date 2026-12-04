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

from .frames import GATE_CONFIDENCE
from .rigid import skew, so3_log

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]

_SMALL = 1e-9
# chi^2 quantiles, 7 degrees of freedom.  A loop edge beyond the gates' confidence at the
# solution disagrees with the rest of the graph by more than its own information allows.
CHI2_7DOF_99 = float(chi2.ppf(GATE_CONFIDENCE, 7))
CHI2_7DOF_MEDIAN = float(chi2.ppf(0.5, 7))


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


def _so3_exp(phi: FloatArray) -> FloatArray:
    theta = np.linalg.norm(phi, axis=-1)[..., None, None]
    K = skew(phi)
    small = theta < _SMALL
    safe = np.where(small, 1.0, theta)
    a = np.where(small, 1.0, np.sin(safe) / safe)
    b = np.where(small, 0.5, (1.0 - np.cos(safe)) / safe**2)
    return np.asarray(np.eye(3) + a * K + b * (K @ K), np.float64)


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
    return Sim3(_so3_exp(phi), np.einsum("...ij,...j->...i", W, upsilon), np.exp(sigma))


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


def _cost(whitened: FloatArray, robust: BoolArray, huber: float) -> tuple[float, FloatArray]:
    """Robust cost and the IRLS weight of each edge (Huber on the whitened residual norm)."""
    norm = np.linalg.norm(whitened, axis=1)
    weight = np.ones(norm.size)
    outside = robust & (norm > huber)
    weight[outside] = huber / norm[outside]
    rho = np.where(outside, 2.0 * huber * norm - huber**2, norm**2)
    return float(np.sum(rho)), weight


def optimise(
    initial: Sim3,
    edges: Edges,
    fixed: BoolArray,
    *,
    huber: float = 3.0,
    iterations: int = 30,
) -> Solution:
    """Levenberg-Marquardt over the free nodes (``fixed`` nodes hold the gauge).

    Sparse normal equations, solved exactly each step; the damping is Marquardt's (scaled by
    the Hessian diagonal).  Stops when a step no longer lowers the cost by 1e-10 relative.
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
        return d, whitened, cost, weight

    d, whitened, cost, weight = evaluate(nodes)
    cost_before = cost
    damping = 1e-4
    done = 0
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
                improved = gain > 1e-10
                break
            damping *= 5.0
        if not improved:
            break
    chi2 = np.sum(whitened**2, axis=1)
    return Solution(nodes, chi2, cost_before, cost, done)


__all__ = [
    "CHI2_7DOF_99",
    "CHI2_7DOF_MEDIAN",
    "Edges",
    "Sim3",
    "Solution",
    "adjoint",
    "exp",
    "log",
    "optimise",
    "residuals",
    "small_adjoint",
]
