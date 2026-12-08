"""Sim(3) pose graph: group maths against the matrix exponential, Jacobians against finite
differences, and a drifted loop that must close smoothly."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import expm

from sightline import posegraph
from sightline.posegraph import Edges, Sim3
from sightline.rigid import skew


def _generator(xi: np.ndarray) -> np.ndarray:
    G = np.zeros((4, 4))
    G[:3, :3] = skew(xi[3:6]) + xi[6] * np.eye(3)
    G[:3, 3] = xi[:3]
    return G


def test_exp_and_log_match_the_matrix_exponential() -> None:
    rng = np.random.default_rng(1)
    xi = rng.normal(size=(300, 7)) * rng.choice([1e-10, 1e-3, 0.3, 1.5], size=(300, 1))
    norm = np.linalg.norm(xi[:, 3:6], axis=1, keepdims=True)
    xi[:, 3:6] *= np.minimum(1.0, 3.0 / np.maximum(norm, 1e-300))  # principal branch: |omega| < pi
    xi[::4, 3:6] = 0.0  # no rotation
    xi[::5, 6] = 0.0  # no scale change
    S = posegraph.exp(xi)
    for k in range(xi.shape[0]):
        M = expm(_generator(xi[k]))
        np.testing.assert_allclose(S.s[k] * S.R[k], M[:3, :3], atol=1e-9)
        np.testing.assert_allclose(S.t[k], M[:3, 3], atol=1e-9)
    np.testing.assert_allclose(posegraph.log(S), xi, atol=1e-9)
    identity = S @ S.inverse()
    np.testing.assert_allclose(identity.R, np.broadcast_to(np.eye(3), identity.R.shape), atol=1e-12)
    np.testing.assert_allclose(identity.t, 0.0, atol=1e-12)
    np.testing.assert_allclose(identity.s, 1.0, atol=1e-12)


def test_adjoint_moves_a_perturbation_across_a_similarity() -> None:
    rng = np.random.default_rng(2)
    S = posegraph.exp(rng.normal(size=(20, 7)))
    x = rng.normal(size=(20, 7)) * 0.1
    left = S @ posegraph.exp(x) @ S.inverse()
    right = posegraph.exp(np.einsum("nij,nj->ni", posegraph.adjoint(S), x))
    np.testing.assert_allclose(left.R, right.R, atol=1e-10)
    np.testing.assert_allclose(left.t, right.t, atol=1e-10)
    np.testing.assert_allclose(left.s, right.s, atol=1e-12)


def test_residual_jacobians_match_finite_differences() -> None:
    """The second-order series Jacobians are exact to O(|d|^3) at a residual of 0.3."""
    rng = np.random.default_rng(3)
    nodes = posegraph.exp(rng.normal(size=(2, 7)))
    Z = (
        posegraph.exp(rng.normal(size=(1, 7)) * 0.3)
        @ nodes[np.array([1])]
        @ nodes[np.array([0])].inverse()
    )
    edges = Edges(np.array([0]), np.array([1]), Z, np.eye(7)[None], np.array([False]))
    d = posegraph.residuals(nodes, edges)[0]
    ad = posegraph.small_adjoint(d)
    J_a = (np.eye(7) - 0.5 * ad + ad @ ad / 12.0) @ posegraph.adjoint(Z)[0]
    J_b = -(np.eye(7) + 0.5 * ad + ad @ ad / 12.0)
    h = 1e-6
    for node, analytic in ((0, J_a), (1, J_b)):
        numeric = np.zeros((7, 7))
        for k in range(7):
            step = np.zeros((2, 7))
            step[node, k] = h
            plus = posegraph.residuals(posegraph.exp(step) @ nodes, edges)[0]
            minus = posegraph.residuals(posegraph.exp(-step) @ nodes, edges)[0]
            numeric[:, k] = (plus - minus) / (2 * h)
        assert np.max(np.abs(numeric - analytic)) < 5e-3 * np.max(np.abs(numeric))


def _drifted_loop(count: int = 120) -> tuple[Sim3, Sim3, np.ndarray]:
    """Truth on a circle; the estimate shrinks 30 % and turns 6 deg over the loop.

    Returns the truth (rigid, world -> camera), the drifted estimate (rigid) and the local
    unit of each estimated keyframe relative to the truth (``lambda_k``).
    """
    angle = np.linspace(0.0, 2 * np.pi, count, endpoint=False)
    centres = np.stack((4 * np.cos(angle), 4 * np.sin(angle), 0.3 * np.sin(3 * angle)), axis=1)
    R = posegraph.exp(
        np.concatenate(
            (
                np.zeros((count, 3)),
                np.stack((0 * angle, -angle, 0 * angle), 1),
                np.zeros((count, 1)),
            ),
            1,
        )
    ).R
    truth = Sim3.rigid(R, -np.einsum("nij,nj->ni", R, centres))
    unit = 0.7 ** (np.arange(count) / (count - 1))
    turn = posegraph.exp(np.array([[0, 0, 0, 0, np.radians(6.0) / (count - 1), 0, 0]])).R[0]
    R_est, t_est = [truth.R[0]], [truth.t[0]]
    for k in range(count - 1):
        relative = truth[np.array([k + 1])] @ truth[np.array([k])].inverse()
        R_rel = turn @ relative.R[0]
        t_rel = unit[k] * relative.t[0]  # the step measured in the drifting local unit
        R_est.append(R_rel @ R_est[-1])
        t_est.append(R_rel @ t_est[-1] + t_rel)
    return truth, Sim3.rigid(np.stack(R_est), np.stack(t_est)), unit


def _chain_and_loops(
    estimate: Sim3, truth: Sim3, unit: np.ndarray, loops: list[tuple[int, int]]
) -> Edges:
    count = estimate.s.size
    a = np.arange(count - 1)
    b = a + 1
    Z_chain = estimate[b] @ estimate[a].inverse()
    step = np.linalg.norm(Z_chain.t, axis=1)
    sigma = np.concatenate(
        (
            np.repeat((0.01 * step)[:, None], 3, 1),
            np.full((a.size, 3), 0.003),
            np.full((a.size, 1), 0.01),
        ),
        axis=1,
    )
    L_chain = np.zeros((a.size, 7, 7))
    L_chain[:, np.arange(7), np.arange(7)] = 1.0 / sigma
    la = np.array([p for p, _ in loops])
    lb = np.array([q for _, q in loops])
    # A loop edge sees the true relative motion, expressed in each keyframe's local unit.
    rigid = truth[lb] @ truth[la].inverse()
    Z_loop = Sim3(rigid.R, unit[lb][:, None] * rigid.t, unit[lb] / unit[la])
    L_loop = np.broadcast_to(np.eye(7) * 1e3, (la.size, 7, 7)).copy()
    return Edges(
        np.concatenate((a, la)),
        np.concatenate((b, lb)),
        Sim3(
            np.concatenate((Z_chain.R, Z_loop.R)),
            np.concatenate((Z_chain.t, Z_loop.t)),
            np.concatenate((Z_chain.s, Z_loop.s)),
        ),
        np.concatenate((L_chain, L_loop)),
        np.concatenate((np.zeros(a.size, bool), np.ones(la.size, bool))),
    )


def test_a_drifted_loop_closes_and_its_correction_is_smooth() -> None:
    truth, estimate, unit = _drifted_loop()
    count = unit.size
    edges = _chain_and_loops(estimate, truth, unit, [(0, count - 1), (2, count - 3)])
    fixed = np.zeros(count, bool)
    fixed[0] = True
    solution = posegraph.optimise(estimate, edges, fixed)
    assert solution.converged  # stopped by the optimum, not the iteration cap
    # The loops close; what cost remains is the drift the chain absorbs (whitened ~0.3 a step).
    assert np.all(solution.chi2[edges.robust] < 1.0)
    # The node scale is the local unit: the drift is recovered, smoothly.
    np.testing.assert_allclose(solution.nodes.s, unit, rtol=2e-3)
    jumps = np.abs(np.diff(np.log(solution.nodes.s)))
    assert jumps.max() < 1.5 * np.median(jumps)
    # Rigid poses (R, t / s) put every camera back where the truth has it.
    centres = Sim3.rigid(solution.nodes.R, solution.nodes.t / solution.nodes.s[:, None]).centre()
    error = np.linalg.norm(centres - truth.centre(), axis=1)
    drifted = np.linalg.norm(estimate.centre() - truth.centre(), axis=1)
    assert error.max() < 0.02 * drifted.max()
    steps = np.linalg.norm(np.diff(centres, axis=0), axis=1)
    true_steps = np.linalg.norm(np.diff(truth.centre(), axis=0), axis=1)
    np.testing.assert_allclose(steps, true_steps, rtol=0.05)


def test_a_wrong_loop_edge_is_held_by_the_kernel_and_flagged_by_chi2() -> None:
    truth, estimate, unit = _drifted_loop()
    count = unit.size
    loops = [(0, count - 1), (2, count - 3), (4, count - 5), (40, 80)]  # the last is false
    edges = _chain_and_loops(estimate, truth, unit, loops)
    wrong = edges.a.size - 1
    bad = Sim3(edges.Z.R.copy(), edges.Z.t.copy(), edges.Z.s.copy())
    bad.t[wrong] += np.array([2.0, 0.0, 0.0])  # a revisit two metres off
    edges = Edges(edges.a, edges.b, bad, edges.sqrt_information, edges.robust)
    fixed = np.zeros(count, bool)
    fixed[0] = True
    solution = posegraph.optimise(estimate, edges, fixed)
    assert solution.chi2[wrong] > posegraph.CHI2_7DOF_99
    assert np.all(solution.chi2[edges.robust][:-1] < posegraph.CHI2_7DOF_99)


def test_rotation_log_is_exact_up_to_a_half_turn() -> None:
    """``exp(log R) = R`` up to ``pi``, where the antisymmetric part vanishes.

    Near a half turn ``theta / sin(theta)`` amplifies rounding without bound (the former
    rigid.se3_log was 0.89 rad off at pi - 1e-9); the symmetric part carries the axis there.
    """
    from sightline.rigid import so3_log

    rng = np.random.default_rng(4)
    count = 200
    axis = rng.normal(size=(count, 3))
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    angle = np.pi - np.concatenate(([0.0, 1e-12, 1e-9, 1e-6], rng.uniform(0.0, 0.3, count - 4)))
    zeros = np.zeros((count, 3))
    R = posegraph.exp(np.concatenate((zeros, axis * angle[:, None], np.zeros((count, 1))), 1)).R
    back = posegraph.exp(np.concatenate((zeros, so3_log(R), np.zeros((count, 1))), 1)).R
    np.testing.assert_allclose(back, R, atol=1e-9)


def test_redundancy_shares_are_exact_and_sum_to_the_total() -> None:
    """Each group's share of the residual degrees of freedom lies in [0, 7 m_g] and the
    shares sum to 7 m - 7 n_free.  A chain alone is a tree (no redundancy); a loop edge adds
    seven degrees of freedom, split between the chain and the loop by their information."""
    truth, estimate, unit = _drifted_loop()
    count = unit.size
    edges = _chain_and_loops(estimate, truth, unit, [(0, count - 1), (2, count - 3)])
    fixed = np.zeros(count, bool)
    fixed[0] = True
    chain = ~edges.robust
    shares = posegraph.redundancy(estimate, edges, ~fixed, [chain, ~chain])
    total = 7 * edges.a.size - 7 * int(np.count_nonzero(~fixed))
    assert sum(shares) == pytest.approx(total, abs=1e-6)
    for share, group in zip(shares, (chain, ~chain), strict=True):
        assert -1e-6 <= share <= 7 * np.count_nonzero(group) + 1e-6


def test_the_gravity_prior_s_jacobian_matches_finite_differences() -> None:
    from sightline.posegraph import Gravity, _gravity_residuals, exp
    from sightline.rigid import skew

    rng = np.random.default_rng(3)
    nodes = exp(rng.normal(scale=0.5, size=(5, 7)))
    gravity = Gravity(np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, -1.0]), 0.2)
    analytic = np.einsum("i,nli,lk->nk", gravity.down, nodes.R, skew(gravity.axis)) / gravity.sigma
    base = _gravity_residuals(nodes, gravity)
    for k in range(3):
        delta = np.zeros((5, 7))
        delta[:, 3 + k] = 1e-6
        numeric = (_gravity_residuals(exp(delta) @ nodes, gravity) - base) / 1e-6
        np.testing.assert_allclose(numeric, analytic[:, k], atol=1e-4)


def test_gravity_outvotes_a_loop_link_that_tilts_the_map() -> None:
    """A chain of upright cameras with one false loop link that says the end is turned 90 deg
    about the forward axis: without the prior the robust link still bends the chain; with
    every camera's weak prior that it is held upright, the tilt stays small."""
    from sightline.posegraph import Edges, Gravity, Sim3, optimise
    from sightline.rigid import so3_exp

    count = 40
    upright = np.tile(np.eye(3), (count, 1, 1))
    centres = np.column_stack([np.arange(count, dtype=float), np.zeros(count), np.zeros(count)])
    nodes = Sim3(upright, -np.einsum("nij,nj->ni", upright, centres), np.ones(count))
    chain = nodes[np.arange(1, count)] @ nodes[np.arange(count - 1)].inverse()
    turned = Sim3(so3_exp(np.array([0.0, 0.0, np.pi / 2])), np.zeros(3), np.array(1.0))
    false = turned @ (nodes[count - 1] @ nodes[0].inverse())
    Z = Sim3(
        np.concatenate([chain.R, false.R[None]]),
        np.concatenate([chain.t, false.t[None]]),
        np.concatenate([chain.s, false.s[None]]),
    )
    a = np.concatenate([np.arange(count - 1), [0]])
    b = np.concatenate([np.arange(1, count), [count - 1]])
    info = np.tile(np.eye(7), (count, 1, 1))
    info[:-1] *= 3.0  # the chain is stiffer than the link, but each step bends a little
    edges = Edges(a, b, Z, info, np.concatenate([np.zeros(count - 1, bool), [True]]))
    fixed = np.zeros(count, bool)
    fixed[0] = True

    def tilt(solution_nodes: Sim3) -> float:
        """The last camera's roll: its image horizontal axis (x) against down (y)."""
        across = np.einsum("nji,j->ni", solution_nodes.R, np.array([1.0, 0.0, 0.0]))
        return float(
            np.degrees(np.arcsin(min(1.0, abs(float(across[-1] @ np.array([0.0, 1.0, 0.0]))))))
        )

    without = optimise(nodes, edges, fixed, iterations=200)
    gravity = Gravity(np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), 0.3)
    with_prior = optimise(nodes, edges, fixed, iterations=200, gravity=gravity)
    assert tilt(without.nodes) > 10.0
    assert tilt(with_prior.nodes) < 0.5 * tilt(without.nodes)


def test_a_scale_measurement_keeps_a_false_link_from_resizing_the_chain() -> None:
    """A chain with one loop link that says its end is half the size: without a measurement
    of the nodes' scale the chain shrinks along the way; with one it keeps its size."""
    from sightline.posegraph import Edges, Scale, Sim3, optimise

    count = 30
    eye = np.tile(np.eye(3), (count, 1, 1))
    centres = np.column_stack([np.arange(count, dtype=float), np.zeros(count), np.zeros(count)])
    nodes = Sim3(eye, -centres, np.ones(count))
    chain = nodes[np.arange(1, count)] @ nodes[np.arange(count - 1)].inverse()
    half = Sim3(np.eye(3), np.zeros(3), np.array(0.5))
    false = half @ (nodes[count - 1] @ nodes[0].inverse())
    Z = Sim3(
        np.concatenate([chain.R, false.R[None]]),
        np.concatenate([chain.t, false.t[None]]),
        np.concatenate([chain.s, false.s[None]]),
    )
    a = np.concatenate([np.arange(count - 1), [0]])
    b = np.concatenate([np.arange(1, count), [count - 1]])
    edges = Edges(a, b, Z, np.tile(np.eye(7), (count, 1, 1)), np.zeros(count, bool))
    fixed = np.zeros(count, bool)
    fixed[0] = True
    free_scale = optimise(nodes, edges, fixed, iterations=200)
    measured = optimise(
        nodes, edges, fixed, iterations=200, scale=Scale(np.ones(count), np.full(count, 0.05))
    )
    assert free_scale.nodes.s[-1] < 0.8
    assert abs(float(np.log(measured.nodes.s[-1]))) < 0.1
    assert np.max(np.abs(np.log(measured.nodes.s))) < 0.1
