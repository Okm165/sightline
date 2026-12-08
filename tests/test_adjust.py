"""Bundle adjustment on synthetic windows with known poses, points and outliers."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import numpy.typing as npt
import pytest

from sightline.adjust import (
    TOLERANCE,
    WindowProblem,
    problem_from_poses,
    solve_window,
)
from sightline.camera import Camera
from sightline.motion import rotation_from_vector
from sightline.rigid import LOCAL_FRAME_ID, Rigid, rotation_angle_deg

F64 = npt.NDArray[np.float64]

CAM = Camera(fx=800.0, fy=800.0, cx=639.5, cy=359.5, width=1280, height=720)


def _pose(i: int, rvec: list[float], centre: list[float]) -> Rigid:
    r = rotation_from_vector(rvec)
    return Rigid(source=LOCAL_FRAME_ID, target=i, R=r, t=-r @ np.asarray(centre, float))


def _scene(rng: np.random.Generator, n: int) -> F64:
    return np.column_stack((rng.uniform(-6, 6, n), rng.uniform(-3, 3, n), rng.uniform(6, 20, n)))


def _path(count: int = 6) -> list[Rigid]:
    return [_pose(i, [0, 0.02 * i, 0], [0.5 * i, 0.05 * i, 0.1 * i]) for i in range(count)]


def _perturbed(poses: list[Rigid], fixed: int, rng: np.random.Generator) -> list[Rigid]:
    return poses[:fixed] + [
        Rigid(
            source=p.source,
            target=p.target,
            R=rotation_from_vector(rng.normal(0, 0.005, 3)) @ p.R,
            t=p.t + rng.normal(0, 0.03, 3),
        )
        for p in poses[fixed:]
    ]


def _window(
    truth: list[Rigid], start: list[Rigid], points: F64, start_points: F64, fixed: int, noise: float
) -> tuple[WindowProblem, F64]:
    """Every point seen by every pose; returns the problem and the exact pixels."""
    rng = np.random.default_rng(99)
    count, n = len(truth), points.shape[0]
    exact = np.concatenate([CAM.project(p.apply(points)) for p in truth])
    pixels = exact + rng.normal(0, noise, exact.shape)
    problem = problem_from_poses(
        start,
        fixed,
        start_points,
        np.repeat(np.arange(count), n),
        np.tile(np.arange(n), count),
        pixels,
    )
    return problem, exact


def _centres(rotations: F64, translations: F64) -> F64:
    return np.asarray(-np.einsum("pji,pj->pi", rotations, translations), np.float64)


def test_window_adjustment_reduces_error_and_keeps_the_gauge() -> None:
    rng = np.random.default_rng(8)
    points = _scene(rng, 200)
    truth = _path()
    noisy = _perturbed(truth, 2, rng)
    problem, _ = _window(truth, noisy, points, points + rng.normal(0, 0.1, points.shape), 2, 0.5)
    solution = solve_window(problem, CAM, 0.5)
    assert solution.accepted, solution.reason
    np.testing.assert_array_equal(solution.rotations[:2], problem.rotations[:2])  # gauge
    np.testing.assert_array_equal(solution.translations[:2], problem.translations[:2])
    true_centres = np.stack([p.origin_in_target() for p in truth])
    before = np.linalg.norm(
        _centres(problem.rotations, problem.translations) - true_centres, axis=1
    )
    after = np.linalg.norm(
        _centres(solution.rotations, solution.translations) - true_centres, axis=1
    )
    # The two fixed poses 0.5 apart set the scale: the far end is known to ~1 %.
    assert after.max() < 0.5 * before.max() and after.max() < 0.03
    assert solution.cost_after < solution.cost_before
    # Converged to the noise: the median 2-D residual of N(0, 0.5^2) per axis is 0.59 px.
    assert 0.45 < solution.median_residual_px < 0.65
    assert solution.inliers.mean() > 0.99


def test_a_large_correction_is_accepted_when_the_images_support_it() -> None:
    """The drifted far end of a path is moved back, however far that is."""
    rng = np.random.default_rng(9)
    points = _scene(rng, 200)
    truth = _path()
    drift = np.array([0.0, 0.0, 1.0])  # free poses displaced along the optical axis
    drifted = truth[:2] + [
        Rigid(source=p.source, target=p.target, R=p.R, t=p.t + (k + 1) * drift)
        for k, p in enumerate(truth[2:])
    ]
    problem, _ = _window(truth, drifted, points, points, 2, 0.0)
    solution = solve_window(problem, CAM, 0.5)
    assert solution.accepted, solution.reason
    assert solution.max_centre_change_ratio > 0.05 and solution.median_residual_px < 0.05
    np.testing.assert_allclose(
        _centres(solution.rotations, solution.translations),
        np.stack([p.origin_in_target() for p in truth]),
        atol=1e-4,
    )


def test_gross_outliers_are_removed_and_the_estimate_is_unbiased() -> None:
    rng = np.random.default_rng(10)
    points = _scene(rng, 300)
    truth = _path(8)
    start_points = points * rng.normal(1.0, 0.02, (300, 1))  # depths 2 % off
    problem, exact = _window(truth, _perturbed(truth, 2, rng), points, start_points, 2, 0.5)
    m = exact.shape[0]
    outlier = np.zeros(m, bool)
    outlier[rng.choice(m, int(0.03 * m), replace=False)] = True
    angle = rng.uniform(0.0, 2.0 * np.pi, outlier.sum())
    size = rng.uniform(15.0, 40.0, outlier.sum())
    original = problem.obs_pixel
    pixels = original.copy()
    pixels[outlier] += np.column_stack((np.cos(angle), np.sin(angle))) * size[:, None]
    problem = replace(problem, obs_pixel=pixels)
    solution = solve_window(problem, CAM, 0.5, iterations=15)
    assert solution.accepted, solution.reason
    assert solution.inliers.shape == (m,)
    assert not solution.inliers[outlier].any()  # every gross outlier removed
    assert solution.inliers[~outlier].mean() > 0.995  # and almost no good observation
    assert solution.rms_residual_px < 0.8  # the rms is over the inliers only
    centres = _centres(solution.rotations, solution.translations)
    true_centres = np.stack([p.origin_in_target() for p in truth])
    assert float(np.max(np.linalg.norm(centres - true_centres, axis=1))) < 0.03
    for k, pose in enumerate(truth):
        assert rotation_angle_deg(solution.rotations[k] @ pose.R.T) < 0.05
    # Once removed the outliers have no say: the solution is the one without them.
    clean = solve_window(replace(problem, obs_pixel=original), CAM, 0.5, iterations=15)
    assert clean.accepted and clean.inliers.mean() > 0.995
    shift = np.linalg.norm(centres - _centres(clean.rotations, clean.translations), axis=1)
    assert float(np.max(shift)) < 0.1 * float(
        np.max(np.linalg.norm(centres - true_centres, axis=1))
    )
    moved = np.linalg.norm(solution.points - clean.points, axis=1) / points[:, 2]
    error = np.linalg.norm(clean.points - points, axis=1) / points[:, 2]
    assert float(np.median(moved)) < 0.3 * float(np.median(error))
    # Without the removal pass every observation stays and the outliers pull the estimate.
    kept = solve_window(problem, CAM, 0.5, iterations=15, reject_outliers=False)
    assert kept.accepted and kept.inliers.all()


def test_one_fixed_pose_leaves_only_the_scale_free() -> None:
    """``min_fixed=1``: the scale is a null direction; every residual is still determined."""
    rng = np.random.default_rng(11)
    points = _scene(rng, 200)
    truth = _path()
    problem, _ = _window(truth, _perturbed(truth, 1, rng), points, points, 1, 0.3)
    refused = solve_window(problem, CAM, 0.3)
    assert not refused.accepted and refused.reason == "gauge needs at least 2 fixed poses"
    solution = solve_window(problem, CAM, 0.3, min_fixed=1, reject_outliers=False, iterations=30)
    assert solution.accepted, solution.reason
    np.testing.assert_array_equal(solution.rotations[0], problem.rotations[0])
    assert 0.25 < solution.median_residual_px < 0.45  # 1.18 sigma
    centres = _centres(solution.rotations, solution.translations)
    true_centres = np.stack([p.origin_in_target() for p in truth])
    # Up to the free scale about the fixed camera, the path is the truth.
    scale = float(np.linalg.norm(centres[-1] - centres[0])) / float(
        np.linalg.norm(true_centres[-1] - true_centres[0])
    )
    np.testing.assert_allclose(
        (centres - centres[0]) / scale, true_centres - true_centres[0], atol=0.02
    )
    for k, pose in enumerate(truth):
        assert rotation_angle_deg(solution.rotations[k] @ pose.R.T) < 0.02


def test_unit_baseline_keeps_the_two_view_gauge() -> None:
    rng = np.random.default_rng(12)
    points = _scene(rng, 150)
    a = _pose(0, [0, 0, 0], [0, 0, 0])
    b = _pose(1, [0.0, 0.04, 0.0], [1.0, 0.0, 0.0])  # unit baseline
    start_b = Rigid(LOCAL_FRAME_ID, 1, rotation_from_vector([0.002, 0.043, 0.0]), b.t)
    for noise, tolerance_deg in ((0.0, 1e-6), (0.3, 0.1)):
        problem, _ = _window([a, b], [a, start_b], points, points * 1.03, 1, noise)
        solution = solve_window(problem, CAM, 0.3, unit_baseline=True)
        assert solution.accepted, solution.reason
        centres = _centres(solution.rotations, solution.translations)
        assert float(np.linalg.norm(centres[1] - centres[0])) == pytest.approx(1.0, abs=1e-9)
        assert rotation_angle_deg(solution.rotations[1] @ b.R.T) < tolerance_deg
    np.testing.assert_allclose(solution.rotations[0], a.R)  # the fixed view stays
    three = problem_from_poses(
        [a, b, b], 1, points, np.zeros(3, np.int64), np.zeros(3, np.int64), np.zeros((3, 2))
    )
    assert not solve_window(three, CAM, 0.3, unit_baseline=True).accepted


def test_unusable_windows_are_refused_with_their_reason() -> None:
    rng = np.random.default_rng(13)
    points = _scene(rng, 20)
    truth = _path(4)
    problem, _ = _window(truth, truth, points, points, 4, 0.3)
    assert solve_window(problem, CAM, 0.3).reason == "no free pose"
    # A landmark seen once has no depth.
    once = problem_from_poses(
        truth,
        2,
        points[:2],
        np.array([0, 1, 2, 3, 0]),
        np.array([0, 0, 0, 0, 1]),
        np.zeros((5, 2)),
    )
    assert solve_window(once, CAM, 0.3).reason == "every landmark needs two observations"
    # Two free poses and ten points have 42 unknowns; two views of them give 40 numbers.
    few = problem_from_poses(
        truth[:3],
        1,
        points[:10],
        np.repeat([1, 2], 10),
        np.tile(np.arange(10), 2),
        np.zeros((20, 2)),
    )
    assert solve_window(few, CAM, 0.3, min_fixed=1).reason == "underdetermined window"
    behind, _ = _window(truth, truth, points, points * np.array([1.0, 1.0, -1.0]), 2, 0.3)
    refused = solve_window(behind, CAM, 0.3)
    assert not refused.accepted
    assert refused.reason == "initial estimate has points behind cameras"
    np.testing.assert_array_equal(refused.points, behind.points)  # nothing changed


def test_the_adjustment_converges_by_the_gradient_test() -> None:
    """Noisy pixels put ~40 % of the residuals beyond the Huber delta, where IRLS converges
    only linearly; the solve still passes the gradient test well within its budget and is
    the optimum a much longer solve finds."""
    rng = np.random.default_rng(15)
    points = _scene(rng, 300)
    truth = _path(8)
    problem, _ = _window(truth, _perturbed(truth, 2, rng), points, points * 1.02, 2, 0.5)
    solution = solve_window(problem, CAM, 0.5)
    assert solution.accepted and solution.converged, solution.reason
    assert solution.iterations < 15
    assert solution.gradient_norm < np.sqrt(TOLERANCE[0]) and solution.decrement < TOLERANCE[1]
    long = solve_window(problem, CAM, 0.5, iterations=200)
    assert long.converged and np.array_equal(long.inliers, solution.inliers)
    centres = _centres(solution.rotations, solution.translations)
    difference = np.linalg.norm(centres - _centres(long.rotations, long.translations), axis=1)
    assert float(difference.max()) < 2e-3  # the centres' own sigma here is ~0.01
    assert solution.cost_after - long.cost_after < 0.1 * 0.5**2  # chi-square 0.1
    short = solve_window(problem, CAM, 0.5, iterations=1)
    assert short.accepted and not short.converged and short.gradient_norm > 0.0


def test_an_observation_behind_its_camera_is_an_outlier_not_a_refusal() -> None:
    """The camera flew past a landmark, or its track slid: that observation is dropped, the
    window is still adjusted (a few of them used to refuse every window they were in)."""
    rng = np.random.default_rng(16)
    points = _scene(rng, 200)
    truth = _path()
    problem, _ = _window(truth, _perturbed(truth, 2, rng), points, points, 2, 0.3)
    # Landmark 7 starts just behind camera 5, in front of cameras 0-4.
    r5, t5 = problem.rotations[5], problem.translations[5]
    start = problem.points.copy()
    start[7] = -r5.T @ t5 - 0.05 * r5[2]
    problem = replace(problem, points=start)
    depth = np.einsum("pij,j->pi", problem.rotations, start[7])[:, 2] + problem.translations[:, 2]
    assert depth[5] < 0.0 and np.all(depth[:5] > 0.0)
    behind = (problem.obs_point == 7) & (problem.obs_pose == 5)
    solution = solve_window(problem, CAM, 0.3)
    assert solution.accepted and solution.converged, solution.reason
    assert not solution.inliers[behind].any() and solution.inliers[~behind].mean() > 0.995
    np.testing.assert_allclose(solution.points[7], points[7], rtol=0.01)  # fitted by the rest
