"""Point estimation, epipolar geometry and the two-view bootstrap on scenes with known answers."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest

from sightline.adjust import WindowProblem
from sightline.camera import Camera
from sightline.config import Tracking
from sightline.epipolar import (
    lowest_motion,
)
from sightline.motion import rotation_from_vector, unit_bearings
from sightline.rigid import LOCAL_FRAME_ID, Rigid, rotation_angle_deg
from sightline.triangulate import estimate_points, refine_points, triangulate_linear
from sightline.twoview import bootstrap_two_view

F64 = npt.NDArray[np.float64]
I64 = npt.NDArray[np.int64]
Observations = tuple[F64, F64, F64, I64]

CAM = Camera(fx=800.0, fy=800.0, cx=639.5, cy=359.5, width=1280, height=720)


def _pose(i: int, rvec: list[float], centre: list[float]) -> Rigid:
    r = rotation_from_vector(rvec)
    return Rigid(source=LOCAL_FRAME_ID, target=i, R=r, t=-r @ np.asarray(centre, float))


def _scene(rng: np.random.Generator, n: int = 400) -> F64:
    return np.column_stack((rng.uniform(-6, 6, n), rng.uniform(-3, 3, n), rng.uniform(6, 20, n)))


def _observations(
    points: F64, poses: list[Rigid], noise: float, rng: np.random.Generator
) -> Observations:
    """Every point seen in every pose: (pixels, rotations, translations, owner) per observation."""
    px, rot, trans, owner = [], [], [], []
    for pose in poses:
        px.append(CAM.project(pose.apply(points)) + rng.normal(0, noise, (points.shape[0], 2)))
        rot.append(np.broadcast_to(pose.R, (points.shape[0], 3, 3)))
        trans.append(np.broadcast_to(pose.t, (points.shape[0], 3)))
        owner.append(np.arange(points.shape[0]))
    return np.concatenate(px), np.concatenate(rot), np.concatenate(trans), np.concatenate(owner)


# ---------------------------------------------------------------------------- triangulation
def test_triangulation_is_exact_without_noise_and_requires_positive_depth() -> None:
    rng = np.random.default_rng(0)
    points = _scene(rng, 100)
    poses = [
        _pose(0, [0, 0, 0], [0, 0, 0]),
        _pose(1, [0, 0.05, 0], [1.0, 0, 0]),
        _pose(2, [0, 0.1, 0], [2.0, 0.2, 0]),
    ]
    obs = _observations(points, poses, 0.0, rng)
    linear, ok = triangulate_linear(CAM, *obs, 100)
    assert ok.all()
    np.testing.assert_allclose(linear, points, rtol=1e-8)
    est = estimate_points(CAM, *obs, 100, 1.0, min_views=3)
    assert est.valid.all() and est.inlier_obs.all() and (est.views == 3).all()
    np.testing.assert_allclose(est.means, points, atol=1e-8)
    # Asking for more views than there are leaves every point invalid.
    assert not estimate_points(CAM, *obs, 100, 1.0, min_views=4).valid.any()
    # A point behind the cameras cannot be a valid landmark.
    front = _observations(np.array([[0.0, 0.0, 10.0]]), poses[:2], 0.0, rng)
    behind = refine_points(CAM, np.array([[0.0, 0.0, -10.0]]), *front, 1.0)
    assert not behind.valid[0]


def test_noisy_fixed_pose_refit_is_consistent_with_its_covariance() -> None:
    rng = np.random.default_rng(1)
    points = _scene(rng, 600)
    poses = [_pose(i, [0, 0.02 * i, 0], [0.6 * i, 0.05 * i, 0.1 * i]) for i in range(5)]
    sigma = 1.0
    est = estimate_points(CAM, *_observations(points, poses, sigma, rng), 600, sigma)
    ok = est.valid
    assert ok.mean() > 0.95
    err = est.means[ok] - points[ok]
    d2 = np.einsum("ni,nij,nj->n", err, np.linalg.inv(est.covariances[ok]), err)
    # Conditional covariance with exact poses: d^2 ~ chi2(3), mean 3; 95 % within 7.815.
    assert 2.5 < float(np.mean(d2)) < 3.6
    assert 0.92 < float(np.mean(d2 <= 7.815)) < 0.98
    # The relative sigma is the worst axis over the depth: the gate removes the vaguest.
    strict = estimate_points(
        CAM,
        *_observations(points, poses, sigma, rng),
        600,
        sigma,
        max_relative_sigma=float(np.median(est.relative_sigma)),
    )
    assert 0.3 < strict.valid.mean() < 0.7
    assert np.all(strict.relative_sigma[strict.valid] <= np.median(est.relative_sigma))


def test_covariance_scales_with_the_square_of_a_similarity_scale() -> None:
    rng = np.random.default_rng(2)
    points = _scene(rng, 50)
    poses = [_pose(i, [0, 0.03 * i, 0], [0.8 * i, 0, 0]) for i in range(3)]
    pixels, rotations, translations, owner = _observations(points, poses, 0.0, rng)
    base = refine_points(CAM, points, pixels, rotations, translations, owner, 1.0)
    s = 7.0
    scaled = refine_points(CAM, s * points, pixels, rotations, s * translations, owner, 1.0)
    np.testing.assert_allclose(scaled.covariances, s * s * base.covariances, rtol=1e-6)
    np.testing.assert_allclose(scaled.relative_sigma, base.relative_sigma, rtol=1e-6)


def _slipped(slip_px: float, sigma: float) -> tuple[F64, I64, Observations]:
    """Five views of 200 points; in view 0 every tenth point's track slipped by ``slip_px``."""
    rng = np.random.default_rng(3)
    points = _scene(rng, 200)
    poses = [_pose(i, [0, 0.02 * i, 0], [0.5 * i, 0.0, 0.05 * i]) for i in range(5)]
    pixels, rotations, translations, owner = _observations(points, poses, sigma, rng)
    slipped = np.arange(0, 200, 10)
    pixels[slipped] += slip_px
    return points, slipped, (pixels, rotations, translations, owner)


def test_a_slipped_observation_is_gated_and_the_point_survives() -> None:
    sigma = 0.3
    points, slipped, obs = _slipped(5.0 * sigma, sigma)
    est = estimate_points(CAM, *obs, 200, sigma)
    assert not est.inlier_obs[slipped].any()
    assert est.valid.all() and (est.views[slipped] >= 3).all()
    # The slip does not bias the point: its error is what its covariance states.
    error = est.means[slipped] - points[slipped]
    d2 = np.einsum("ni,nij,nj->n", error, np.linalg.inv(est.covariances[slipped]), error)
    assert float(np.max(d2)) < 16.27  # chi2(3) at 99.9 %


def test_a_grossly_slipped_observation_costs_only_that_observation() -> None:
    sigma = 0.3
    _, slipped, obs = _slipped(25.0, sigma)
    est = estimate_points(CAM, *obs, 200, sigma)
    assert not est.inlier_obs[slipped].any()
    assert est.valid[slipped].all() and (est.views[slipped] == 4).all()


# ------------------------------------------------------------------------------- epipolar
def test_the_lowest_motion_is_found_from_a_wrong_start() -> None:
    """A start in another basin (rotation 6 deg off, travel reversed in x) ends at the truth."""
    rng = np.random.default_rng(11)
    points = _scene(rng, 300)
    truth = _pose(1, [0.0, 0.1, 0.0], [0.3, 0.02, 0.05])
    a = unit_bearings(CAM, CAM.project(points) + rng.normal(0, 0.5, (300, 2)))
    b = unit_bearings(CAM, CAM.project(truth.apply(points)) + rng.normal(0, 0.5, (300, 2)))
    b[:60] = unit_bearings(CAM, rng.uniform((0, 0), (CAM.width, CAM.height), (60, 2)))
    start = _pose(1, [0.03, 0.0, 0.03], [0, 0, 0]).R
    rotation, direction, inliers = lowest_motion(
        start, np.array([-1.0, 0.0, 0.0]), a, b, 3.0 * np.sqrt(2.0) * 0.5 / CAM.fx
    )
    assert rotation_angle_deg(rotation @ truth.R.T) < 0.2
    assert abs(float(direction @ truth.t) / float(np.linalg.norm(truth.t))) > 0.99
    assert int(np.count_nonzero(inliers[60:])) > 200 and int(np.count_nonzero(inliers[:60])) < 12


# ------------------------------------------------------------------------------ bootstrap
def _two_views(
    points: F64, b: Rigid, rng: np.random.Generator, noise: float = 0.5
) -> tuple[F64, F64]:
    a = _pose(0, [0, 0, 0], [0, 0, 0])
    pa = CAM.project(a.apply(points)) + rng.normal(0, noise, (points.shape[0], 2))
    pb = CAM.project(b.apply(points)) + rng.normal(0, noise, (points.shape[0], 2))
    return pa, pb


def test_nonplanar_translation_bootstraps_with_unit_baseline() -> None:
    rng = np.random.default_rng(4)
    points = _scene(rng, 400)
    truth = _pose(1, [0.0, 0.05, 0.0], [1.5, 0.1, 0.3])
    pa, pb = _two_views(points, truth, rng)
    proposal = bootstrap_two_view(pa, pb, CAM, 0, 1, Tracking(), 1.0, 0.05)
    assert proposal.accepted, proposal.reason
    assert proposal.pose_a is not None and proposal.pose_b is not None
    assert proposal.points is not None
    assert (proposal.pose_a.target, proposal.pose_b.target) == (0, 1)
    np.testing.assert_allclose(proposal.pose_a.t, 0.0)
    assert abs(float(np.linalg.norm(proposal.pose_b.t)) - 1.0) < 1e-9  # the map unit
    assert rotation_angle_deg(proposal.pose_b.R @ truth.R.T) < 0.1
    baseline = float(np.linalg.norm(truth.origin_in_target()))
    direction = proposal.pose_b.origin_in_target()
    assert float(truth.origin_in_target() @ direction) / baseline > 0.999
    valid = proposal.points.valid
    assert valid.sum() >= Tracking().init_min_inliers and proposal.parallax_deg > 1.0
    # One map unit is the baseline: the structure is the truth divided by it.
    error = np.linalg.norm(proposal.points.means[valid] * baseline - points[valid], axis=1)
    assert float(np.median(error / points[valid, 2])) < 0.01
    np.testing.assert_allclose(
        proposal.median_depth * baseline, np.median(points[valid, 2]), rtol=0.02
    )


def test_pure_rotation_yields_no_depth() -> None:
    rng = np.random.default_rng(3)
    points = _scene(rng, 400)
    pa, pb = _two_views(points, _pose(1, [0.02, 0.08, 0.01], [0, 0, 0]), rng)
    proposal = bootstrap_two_view(pa, pb, CAM, 0, 1, Tracking(), 1.0, 0.05)
    assert not proposal.accepted
    assert proposal.reason in {
        "insufficient parallax",
        "homography explains the motion",
        "too few well-conditioned points",
    }


def test_planar_scene_withholds_translation() -> None:
    rng = np.random.default_rng(5)
    plane = np.column_stack((rng.uniform(-6, 6, 400), rng.uniform(-3, 3, 400), np.full(400, 10.0)))
    pa, pb = _two_views(plane, _pose(1, [0, 0.05, 0], [3.0, 0, 0]), rng)  # ample parallax
    proposal = bootstrap_two_view(pa, pb, CAM, 0, 1, Tracking(), 1.0, 0.05)
    assert not proposal.accepted and proposal.reason == "homography explains the motion"
    assert proposal.gric_margin < 0.0


def test_a_corner_with_most_points_on_one_wall_initialises() -> None:
    """Two thirds of the points on one wall, a third on the other: the translation is
    determined by the second wall, and the model selection must say so (the share gate
    it replaced refused this geometry - 65 % on one plane - for 600 synthetic frames)."""
    rng = np.random.default_rng(8)
    wall = np.column_stack((rng.uniform(-6, 2, 280), rng.uniform(-3, 3, 280), np.full(280, 10.0)))
    side = np.column_stack((np.full(140, 2.0), rng.uniform(-3, 3, 140), rng.uniform(4, 10, 140)))
    pa, pb = _two_views(np.vstack((wall, side)), _pose(1, [0, 0.03, 0], [0.8, 0, 0]), rng)
    proposal = bootstrap_two_view(pa, pb, CAM, 0, 1, Tracking(), 1.0, 0.05)
    assert proposal.homography_ratio > 0.5  # the old gate's refusal
    assert proposal.accepted, proposal.reason
    assert proposal.gric_margin > 0.0


def test_too_few_correspondences_are_refused_before_any_fit() -> None:
    rng = np.random.default_rng(6)
    pa, pb = _two_views(_scene(rng, 100), _pose(1, [0, 0.05, 0], [1.5, 0, 0]), rng)
    proposal = bootstrap_two_view(pa, pb, CAM, 0, 1, Tracking(), 1.0, 0.05)
    assert not proposal.accepted and proposal.reason == "too few correspondences"


def _depth_problem(
    rng: np.random.Generator, shift: float, pixel_weight: float = 1.0
) -> tuple[Camera, list[Rigid], npt.NDArray[np.float64], WindowProblem]:
    """Three cameras looking at a cloud; pixel rows everywhere, depth rows in every camera
    whose measured depths are the true ones times ``exp(shift)``."""
    from sightline.adjust import problem_from_poses
    from sightline.rigid import so3_exp

    cam = Camera(fx=900.0, fy=900.0, cx=640.0, cy=360.0, width=1280, height=720)
    points = np.column_stack(
        [rng.uniform(-2, 2, 60), rng.uniform(-1, 1, 60), rng.uniform(5, 9, 60)]
    )
    poses = []
    for k in range(3):
        R = so3_exp(np.array([0.0, 0.05 * k, 0.0]))
        poses.append(Rigid(0, k + 1, R, -R @ np.array([0.4 * k, 0.0, 0.0])))
    obs_pose = np.repeat(np.arange(3), 60)
    obs_point = np.tile(np.arange(60), 3)
    local = np.stack([pose.apply(points) for pose in poses]).reshape(-1, 3)
    pixels = np.column_stack(
        (cam.fx * local[:, 0] / local[:, 2] + cam.cx, cam.fy * local[:, 1] / local[:, 2] + cam.cy)
    )
    depth = np.log(local[:, 2]) + shift
    problem = problem_from_poses(
        poses,
        1,
        points,
        np.concatenate([obs_pose, obs_pose]),
        np.concatenate([obs_point, obs_point]),
        np.concatenate([pixels, np.zeros_like(pixels)]),
        np.concatenate([np.full(len(depth), np.nan), depth]),
        np.concatenate([np.full(len(depth), pixel_weight), np.full(len(depth), 0.5 / 0.05)]),
    )
    return cam, poses, points, problem


def test_weighted_pixel_and_depth_rows_jacobians_match_finite_differences() -> None:
    from sightline.adjust import _linearize
    from sightline.rigid import so3_exp

    rng = np.random.default_rng(5)
    cam, _poses, points, problem = _depth_problem(rng, 0.1, pixel_weight=0.7)
    R, t = problem.rotations, problem.translations
    base, j_pose, j_point, _ = _linearize(problem, R, t, points, cam)
    assert problem.obs_depth is not None and j_pose is not None and j_point is not None
    rows = np.arange(len(problem.obs_depth))  # pixel rows (weight 0.7) and depth rows
    step = 1e-6
    for axis in range(6):
        delta = np.zeros(6)
        delta[axis] = step
        moved_R = so3_exp(delta[:3]) @ R
        moved, _, _, _ = _linearize(problem, moved_R, t + delta[3:], points, cam, jacobians=False)
        np.testing.assert_allclose(
            (moved - base)[rows] / step, j_pose[rows, :, axis], atol=1e-4, rtol=1e-4
        )
    for axis in range(3):
        delta = np.zeros(3)
        delta[axis] = step
        moved, _, _, _ = _linearize(problem, R, t, points + delta, cam, jacobians=False)
        np.testing.assert_allclose(
            (moved - base)[rows] / step, j_point[rows, :, axis], atol=1e-4, rtol=1e-4
        )
    assert np.all(base[np.isfinite(problem.obs_depth), 1] == 0.0)


def test_depth_rows_set_the_scale_reprojection_cannot() -> None:
    """One fixed camera: reprojection leaves the scale free.  Depth rows that say the scene
    is 10 % deeper move the free cameras and the points out by that 10 %."""
    from sightline.adjust import solve_window

    rng = np.random.default_rng(6)
    shift = float(np.log(1.1))
    cam, poses, points, problem = _depth_problem(rng, shift)
    solution = solve_window(problem, cam, 0.5, iterations=50, min_fixed=1)
    assert solution.accepted
    centre = -solution.rotations[2].T @ solution.translations[2]
    before = poses[2].origin_in_target()
    assert np.linalg.norm(centre) / np.linalg.norm(before) == pytest.approx(1.1, rel=0.01)
    assert np.median(solution.points[:, 2] / points[:, 2]) == pytest.approx(1.1, rel=0.01)
    assert solution.median_residual_px < 0.05  # the pixel rows still fit
