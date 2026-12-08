"""Epipolar geometry between two views: residuals, noise, rotation and direction from tracks."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from .camera import Camera
from .motion import as_pixels
from .rigid import skew, so3_exp

FloatArray = npt.NDArray[np.float64]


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


__all__ = [
    "lowest_motion",
    "sampson_distance_px",
]
