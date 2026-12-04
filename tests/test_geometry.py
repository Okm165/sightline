"""Point estimation, two-view bootstrap, PnP and bundle adjustment on scenes with known answers."""

from __future__ import annotations

import cv2
import numpy as np

from sightline import epipolar, motion, pnp
from sightline.adjust import problem_from_poses, solve_window
from sightline.camera import Camera
from sightline.epipolar import lowest_motion, refine_essential
from sightline.frames import Config
from sightline.motion import rotation_from_vector, unit_bearings
from sightline.pnp import pnp_pose
from sightline.rigid import LOCAL_FRAME_ID, Rigid, rotation_angle_deg, se3_exp, se3_log
from sightline.triangulate import estimate_points, refine_points
from sightline.twoview import bootstrap_two_view

CAM = Camera(fx=800.0, fy=800.0, cx=639.5, cy=359.5, width=1280, height=720)


def test_se3_log_and_exp_are_inverse_and_geodesic() -> None:
    """``exp(log(T)) == T`` and the interpolation hits both ends.

    The trajectory derivation moves a measured pose by a *fraction* of the correction that
    the adjustment applied to the keyframe (``Estimator.final_path``), so the fraction has
    to be the SE(3) geodesic: 0 leaves the pose untouched, 1 lands exactly on the adjusted
    pose, and the rotation is the shortest arc between the two.
    """
    rng = np.random.default_rng(3)
    for scale in (1e-9, 1e-4, 0.3, 2.0):
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        angle = scale * rng.uniform(0.0, 1.0)
        rotation = np.asarray(cv2.Rodrigues(axis * angle)[0], np.float64)
        translation = rng.normal(size=3) * scale
        rotation_back, translation_back = se3_exp(se3_log(rotation, translation))
        np.testing.assert_allclose(rotation_back, rotation, atol=1e-12)
        np.testing.assert_allclose(translation_back, translation, atol=1e-12)
        # A fraction of the correction, applied to the identity, is the geodesic.
        twist = se3_log(rotation, translation)
        if scale > 1e-6:
            quarter_rotation, _ = se3_exp(0.25 * twist)
            np.testing.assert_allclose(
                rotation_angle_deg(quarter_rotation), 0.25 * np.degrees(angle), atol=1e-6
            )
        assert np.allclose(se3_exp(np.zeros(6))[0], np.eye(3))


def _pose(i: int, rvec: list[float], centre: list[float]) -> Rigid:
    r = rotation_from_vector(rvec)
    return Rigid(source=LOCAL_FRAME_ID, target=i, R=r, t=-r @ np.asarray(centre, float))


def _scene(rng: np.random.Generator, n: int = 400) -> np.ndarray:
    return np.column_stack((rng.uniform(-6, 6, n), rng.uniform(-3, 3, n), rng.uniform(6, 20, n)))


def _observations(
    points: np.ndarray, poses: list[Rigid], noise: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    px, rot, trans, owner = [], [], [], []
    for pose in poses:
        px.append(CAM.project(pose.apply(points)) + rng.normal(0, noise, (points.shape[0], 2)))
        rot.append(np.broadcast_to(pose.R, (points.shape[0], 3, 3)))
        trans.append(np.broadcast_to(pose.t, (points.shape[0], 3)))
        owner.append(np.arange(points.shape[0]))
    return np.concatenate(px), np.concatenate(rot), np.concatenate(trans), np.concatenate(owner)


def test_triangulation_is_exact_without_noise_and_requires_positive_depth() -> None:
    rng = np.random.default_rng(0)
    points = _scene(rng, 100)
    poses = [
        _pose(0, [0, 0, 0], [0, 0, 0]),
        _pose(1, [0, 0.05, 0], [1.0, 0, 0]),
        _pose(2, [0, 0.1, 0], [2.0, 0.2, 0]),
    ]
    est = estimate_points(CAM, *_observations(points, poses, 0.0, rng), 100, Config(), min_views=3)
    assert est.valid.all()
    np.testing.assert_allclose(est.means, points, atol=1e-8)
    # A point behind the cameras cannot be a valid landmark.
    behind = np.array([[0.0, 0.0, -10.0]])
    est_b = refine_points(
        CAM, behind, *_observations(np.array([[0.0, 0.0, 10.0]]), poses[:2], 0.0, rng), Config()
    )
    assert not est_b.valid[0]


def test_noisy_fixed_pose_refit_is_consistent_with_its_covariance() -> None:
    rng = np.random.default_rng(1)
    points = _scene(rng, 600)
    poses = [_pose(i, [0, 0.02 * i, 0], [0.6 * i, 0.05 * i, 0.1 * i]) for i in range(5)]
    sigma = 1.0
    est = estimate_points(
        CAM,
        *_observations(points, poses, sigma, rng),
        600,
        Config(pixel_sigma_px=sigma, max_relative_sigma=1.0),
    )
    ok = est.valid
    assert ok.mean() > 0.95
    err = est.means[ok] - points[ok]
    d2 = np.einsum("ni,nij,nj->n", err, np.linalg.inv(est.covariances[ok]), err)
    # Conditional covariance with exact poses: d^2 ~ chi2(3), mean 3; 95 % within 7.815.
    assert 2.5 < float(np.mean(d2)) < 3.6
    assert 0.92 < float(np.mean(d2 <= 7.815)) < 0.98


def test_covariance_scales_with_the_square_of_a_similarity_scale() -> None:
    rng = np.random.default_rng(2)
    points = _scene(rng, 50)
    poses = [_pose(i, [0, 0.03 * i, 0], [0.8 * i, 0, 0]) for i in range(3)]
    obs = _observations(points, poses, 0.0, rng)
    base = refine_points(CAM, points, *obs, Config(max_relative_sigma=1.0))
    s = 7.0
    scaled = refine_points(
        CAM, s * points, obs[0], obs[1], s * obs[2], obs[3], Config(max_relative_sigma=1.0)
    )
    np.testing.assert_allclose(scaled.covariances, s * s * base.covariances, rtol=1e-6)


def test_pure_rotation_yields_no_depth() -> None:
    rng = np.random.default_rng(3)
    points = _scene(rng, 400)
    a = _pose(0, [0, 0, 0], [0, 0, 0])
    b = _pose(1, [0.02, 0.08, 0.01], [0, 0, 0])  # rotation only
    pa = CAM.project(a.apply(points)) + rng.normal(0, 0.5, (400, 2))
    pb = CAM.project(b.apply(points)) + rng.normal(0, 0.5, (400, 2))
    proposal = bootstrap_two_view(pa, pb, CAM, 0, 1, Config())
    assert not proposal.accepted
    assert proposal.reason in {
        "insufficient parallax",
        "homography explains the motion",
        "too few well-conditioned points",
    }


def test_nonplanar_translation_bootstraps_with_unit_baseline() -> None:
    rng = np.random.default_rng(4)
    points = _scene(rng, 400)
    a = _pose(0, [0, 0, 0], [0, 0, 0])
    b = _pose(1, [0.0, 0.05, 0.0], [1.5, 0.1, 0.3])
    pa = CAM.project(a.apply(points)) + rng.normal(0, 0.5, (400, 2))
    pb = CAM.project(b.apply(points)) + rng.normal(0, 0.5, (400, 2))
    proposal = bootstrap_two_view(pa, pb, CAM, 0, 1, Config())
    assert proposal.accepted, proposal.reason
    assert proposal.pose_b is not None and proposal.points is not None
    assert (
        np.linalg.norm(proposal.pose_b.t) == np.float64(1.0)
        or abs(np.linalg.norm(proposal.pose_b.t) - 1.0) < 1e-12
    )
    truth_dir = b.origin_in_target() / np.linalg.norm(b.origin_in_target())
    est_dir = proposal.pose_b.origin_in_target() / np.linalg.norm(
        proposal.pose_b.origin_in_target()
    )
    assert float(truth_dir @ est_dir) > 0.999
    assert float(np.median(proposal.points.means[proposal.points.valid][:, 2])) > 0.0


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


def test_planar_scene_withholds_translation() -> None:
    rng = np.random.default_rng(5)
    plane = np.column_stack((rng.uniform(-6, 6, 400), rng.uniform(-3, 3, 400), np.full(400, 10.0)))
    a, b = _pose(0, [0, 0, 0], [0, 0, 0]), _pose(1, [0, 0.05, 0], [3.0, 0, 0])  # ample parallax
    pa = CAM.project(a.apply(plane)) + rng.normal(0, 0.5, (400, 2))
    pb = CAM.project(b.apply(plane)) + rng.normal(0, 0.5, (400, 2))
    proposal = bootstrap_two_view(pa, pb, CAM, 0, 1, Config())
    assert not proposal.accepted and proposal.reason == "homography explains the motion"


def test_covariance_aware_pnp_recovers_pose_with_outliers() -> None:
    rng = np.random.default_rng(6)
    points = _scene(rng, 300)
    truth = _pose(7, [0.05, -0.1, 0.02], [0.4, -0.2, 1.0])
    uv = CAM.project(truth.apply(points)) + rng.normal(0, 1.0, (300, 2))
    uv[:30] += rng.normal(0, 60, (30, 2))
    cov = np.tile(np.eye(3) * 1e-6, (300, 1, 1))
    proposal = pnp_pose(points, cov, uv, CAM, 7, Config())
    assert proposal.accepted and proposal.pose is not None and proposal.inliers is not None
    np.testing.assert_allclose(
        proposal.pose.origin_in_target(), truth.origin_in_target(), atol=0.02
    )
    assert proposal.inliers[30:].mean() > 0.97 and proposal.inliers[:30].mean() < 0.2


def test_bundle_adjustment_linearisation_matches_finite_differences() -> None:
    """The solver's own Jacobians: left pose perturbation ``exp([phi]x) R``, ``t + tau``, at 0.

    Each observation depends on one pose and one point, so perturbing one coordinate of
    every pose (or point) at once differentiates every observation by its own.
    """
    from sightline.adjust import _linearize, so3_exp

    rng = np.random.default_rng(7)
    poses = [
        _pose(i, rng.normal(0, 0.1, 3).tolist(), rng.normal(0, 0.5, 3).tolist()) for i in range(4)
    ]
    points = rng.normal(0, 1, (20, 3)) + np.array([0.0, 0.0, 8.0])
    problem = problem_from_poses(
        poses,
        2,
        points,
        np.repeat(np.arange(4), 20),
        np.tile(np.arange(20), 4),
        rng.normal(640, 200, (80, 2)),
    )
    R, t, X = problem.rotations, problem.translations, problem.points
    _, j_pose, j_point, _ = _linearize(problem, R, t, X, CAM)
    h = 1e-6

    def moved(step: np.ndarray) -> np.ndarray:
        return _linearize(problem, so3_exp(step[:, :3]) @ R, t + step[:, 3:], X, CAM)[0]

    def shifted(offset: np.ndarray) -> np.ndarray:
        return _linearize(problem, R, t, X + offset, CAM)[0]

    for k in range(6):
        step = np.zeros((R.shape[0], 6))
        step[:, k] = h
        numeric = (moved(step) - moved(-step)) / (2 * h)
        np.testing.assert_allclose(j_pose[:, :, k], numeric, rtol=1e-5, atol=1e-6)
    for k in range(3):
        offset = np.zeros_like(X)
        offset[:, k] = h
        numeric = (shifted(offset) - shifted(-offset)) / (2 * h)
        np.testing.assert_allclose(j_point[:, :, k], numeric, rtol=1e-5, atol=1e-6)


def test_window_adjustment_reduces_error_and_keeps_the_gauge() -> None:
    rng = np.random.default_rng(8)
    points = _scene(rng, 200)
    truth = [_pose(i, [0, 0.02 * i, 0], [0.5 * i, 0.05 * i, 0.1 * i]) for i in range(6)]
    obs_pose = np.repeat(np.arange(6), 200)
    obs_point = np.tile(np.arange(200), 6)
    pixels = np.concatenate([CAM.project(p.apply(points)) for p in truth]) + rng.normal(
        0, 0.5, (1200, 2)
    )
    noisy = truth[:2] + [
        Rigid(
            source=p.source,
            target=p.target,
            R=rotation_from_vector(rng.normal(0, 0.005, 3)) @ p.R,
            t=p.t + rng.normal(0, 0.03, 3),
        )
        for p in truth[2:]
    ]
    start_points = points + rng.normal(0, 0.1, points.shape)
    problem = problem_from_poses(noisy, 2, start_points, obs_pose, obs_point, pixels)
    solution = solve_window(problem, CAM, Config())
    assert solution.accepted, solution.reason
    np.testing.assert_array_equal(
        solution.rotations[:2], problem.rotations[:2]
    )  # fixed gauge untouched
    before = np.linalg.norm(
        [(-p.R.T @ p.t) - (-t.R.T @ t.t) for p, t in zip(noisy[2:], truth[2:], strict=True)], axis=1
    )
    after = np.linalg.norm(
        [
            (-r.T @ t) - (-q.R.T @ q.t)
            for r, t, q in zip(
                solution.rotations[2:], solution.translations[2:], truth[2:], strict=True
            )
        ],
        axis=1,
    )
    assert after.max() < 0.2 * before.max()
    assert solution.median_residual_px < 1.0


def test_a_large_correction_is_accepted_when_the_images_support_it() -> None:
    """The drifted far end of a path is moved back, however far that is."""
    rng = np.random.default_rng(9)
    points = _scene(rng, 200)
    truth = [_pose(i, [0, 0.02 * i, 0], [0.5 * i, 0.05 * i, 0.1 * i]) for i in range(6)]
    obs_pose = np.repeat(np.arange(6), 200)
    obs_point = np.tile(np.arange(200), 6)
    pixels = np.concatenate([CAM.project(p.apply(points)) for p in truth])
    drift = np.array([0.0, 0.0, 1.0])  # free poses displaced along the optical axis
    drifted = truth[:2] + [
        Rigid(source=p.source, target=p.target, R=p.R, t=p.t + (k + 1) * drift)
        for k, p in enumerate(truth[2:])
    ]
    problem = problem_from_poses(drifted, 2, points, obs_pose, obs_point, pixels)
    solution = solve_window(problem, CAM, Config())
    assert solution.accepted, solution.reason
    assert solution.max_centre_change_ratio > 0.05 and solution.median_residual_px < 0.5


def test_essential_refit_on_ransac_inliers_recovers_a_better_pose() -> None:
    """The minimal-sample RANSAC model is replaced by the least-squares fit on its inliers."""
    import cv2

    rng = np.random.default_rng(3)
    points = _scene(rng, 600)
    truth = _pose(1, [0.0, 0.03, 0.0], [0.4, 0.0, 0.05])
    a = CAM.project(points) + rng.normal(0, 1.0, (600, 2))
    b = CAM.project(truth.apply(points)) + rng.normal(0, 1.0, (600, 2))
    errors = []
    for refit in (False, True):
        cv2.setRNGSeed(5)
        essential, mask = cv2.findEssentialMat(a, b, CAM.K, cv2.RANSAC, 0.999, 2.5)
        if refit:
            essential = refine_essential(
                np.asarray(essential, np.float64), a, b, CAM, mask.ravel().astype(bool)
            )
        _, rotation, _, _ = cv2.recoverPose(essential, a, b, CAM.K)
        cosine = (np.trace(rotation.T @ truth.R) - 1.0) / 2.0
        errors.append(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))
    assert errors[1] < errors[0], errors


def test_link_convention_is_the_one_opencv_measures() -> None:
    """``predict_link`` against ``recoverPose`` on projected points.

    The cameras differ by large rotations about different axes: a translation read in
    the wrong camera frame is wrong by that rotation, which cameras that only yaw a
    little cannot reveal (the previous form of this check could not, and the solver
    carried the wrong frame until real revisits refused to fit).
    """
    from sightline.loop import predict_link

    rng = np.random.default_rng(0)
    for _ in range(4):
        points = rng.uniform([-4.0, -3.0, 6.0], [4.0, 3.0, 14.0], (400, 3))
        R_a, R_b = (rotation_from_vector(rng.normal(0, 0.25, 3)) for _ in range(2))
        c_a, c_b = rng.normal(0, 0.6, 3), rng.normal(0, 0.6, 3)
        pixels = [CAM.project((points - c) @ R.T) for R, c in ((R_a, c_a), (R_b, c_b))]
        essential, mask = cv2.findEssentialMat(
            pixels[0], pixels[1], CAM.K, method=cv2.RANSAC, prob=0.999, threshold=1.0
        )
        _, rotation, translation, _ = cv2.recoverPose(
            essential, pixels[0], pixels[1], CAM.K, mask=mask
        )
        direction = translation.ravel() / np.linalg.norm(translation)
        expected_rotation, offset = predict_link(R_a, c_a, R_b, c_b)
        baseline = float(np.linalg.norm(offset))
        np.testing.assert_allclose(rotation, expected_rotation, atol=1e-3)
        np.testing.assert_allclose(direction, offset / baseline, atol=1e-2)
        # ... and the frame-a reading is measurably wrong here (so the check has power).
        wrong = R_a @ (c_a - c_b) / baseline
        assert np.degrees(np.arccos(np.clip(wrong @ direction, -1.0, 1.0))) > 5.0


def test_segments_register_from_links_whatever_their_bridged_placement() -> None:
    """Rotation, scale and offset of each segment are recovered from far-off placements.

    Segments start up to a half turn and factors of 50 and 1/40 away from the truth, with
    a third of the links wrong; a local solver started at the bridged placement cannot
    reach that, the consensus registration must.  A segment whose links all end in one
    viewpoint has no observable scale: it is not measured and inherits its predecessor.
    """
    from sightline.loop import ImageLink, link_residuals, predict_link, solve_alignment

    rng = np.random.default_rng(3)
    count, per_segment = 40, 10
    truth_R = [rotation_from_vector(rng.normal(0, 0.6, 3)) for _ in range(count)]
    truth_c = rng.normal(0, 3.0, (count, 3))
    truth_c[30:] = truth_c[30]  # segment 3 never moves
    transforms = {
        0: (np.eye(3), 1.0, np.zeros(3)),
        1: (rotation_from_vector([0.0, 2.6, 0.4]), 50.0, np.array([30.0, -4.0, 9.0])),
        2: (rotation_from_vector([1.1, -1.2, 0.3]), 0.025, np.array([-2.0, 1.0, 0.5])),
        3: (rotation_from_vector([0.2, 0.9, -0.4]), 3.0, np.array([1.0, 2.0, 3.0])),
    }
    frames = []
    for i in range(count):  # each segment in its own coordinates: X = Q^T (X' - tau) / s
        Q, scale, tau = transforms[i // per_segment]
        frames.append((i, i // per_segment, truth_R[i] @ Q, Q.T @ (truth_c[i] - tau) / scale))

    links, genuine = [], []
    for k in range(240):
        i, j = (int(v) for v in rng.choice(count, 2, replace=False))
        if i // per_segment == j // per_segment:
            continue
        rotation, offset = predict_link(truth_R[i], truth_c[i], truth_R[j], truth_c[j])
        direction = offset / np.linalg.norm(offset)
        genuine.append(k % 3 != 0)
        if not genuine[-1]:
            direction = rotation_from_vector(rng.normal(0, 1.0, 3)) @ direction
        links.append(ImageLink(i, j, rotation, direction, 200, 50.0))
    alignment = solve_alignment(frames, links, Config(), angle_sigma=1e-3)
    assert alignment.measured == {0, 1, 2}
    for segment in (1, 2):
        Q, scale, tau = alignment.transforms[segment]
        Q_true, scale_true, tau_true = transforms[segment]
        np.testing.assert_allclose(Q, Q_true, atol=1e-6)
        np.testing.assert_allclose(scale, scale_true, rtol=1e-6)
        np.testing.assert_allclose(tau, tau_true, atol=1e-5)
    assert alignment.transforms[3] is alignment.transforms[2]  # unobservable: inherited
    assert np.isnan(alignment.attempts[3][2]) or alignment.attempts[3][2] > 0.1
    among = np.array(
        [
            {i // per_segment, j // per_segment} <= {0, 1, 2}
            for i, j in ((link.a, link.b) for link in links)
        ]
    )
    np.testing.assert_array_equal(alignment.inliers[among], np.array(genuine)[among])
    rotation_error, direction_error = link_residuals(frames, links, alignment.transforms)
    assert rotation_error[among].max() < 1e-4
    assert direction_error[among & np.array(genuine)].max() < 1e-3


def test_landmark_pairs_measure_the_scale_directions_cannot() -> None:
    """A segment seen from one viewpoint gets its scale from the landmarks both sides observe.

    Segment 3 never moves, so every link into it ends in one camera centre and the link
    directions leave its scale undetermined (the test above).  The landmarks both keyframes
    of a link observe are the same physical points in both segments' coordinates: their
    depths fix the scale (Horn / ORB-SLAM's Sim(3) from map points), even with a third of
    the pairs wrong.
    """
    from sightline.loop import ImageLink, LandmarkPairs, predict_link, solve_alignment

    rng = np.random.default_rng(3)
    count, per_segment = 40, 10
    truth_R = [rotation_from_vector(rng.normal(0, 0.6, 3)) for _ in range(count)]
    truth_c = rng.normal(0, 3.0, (count, 3))
    truth_c[30:] = truth_c[30]  # segment 3 never moves
    transforms = {
        0: (np.eye(3), 1.0, np.zeros(3)),
        1: (rotation_from_vector([0.0, 2.6, 0.4]), 50.0, np.array([30.0, -4.0, 9.0])),
        2: (rotation_from_vector([1.1, -1.2, 0.3]), 0.025, np.array([-2.0, 1.0, 0.5])),
        3: (rotation_from_vector([0.2, 0.9, -0.4]), 3.0, np.array([1.0, 2.0, 3.0])),
    }

    def local(points: np.ndarray, segment: int) -> np.ndarray:
        Q, scale, tau = transforms[segment]
        return np.asarray((points - tau) @ Q / scale)  # X = Q^T (X' - tau) / s, row-wise

    frames = []
    for i in range(count):
        Q, scale, tau = transforms[i // per_segment]
        frames.append((i, i // per_segment, truth_R[i] @ Q, Q.T @ (truth_c[i] - tau) / scale))
    links, pairs = [], []
    for k in range(240):
        i, j = (int(v) for v in rng.choice(count, 2, replace=False))
        if i // per_segment == j // per_segment:
            continue
        rotation, offset = predict_link(truth_R[i], truth_c[i], truth_R[j], truth_c[j])
        links.append(ImageLink(i, j, rotation, offset / np.linalg.norm(offset), 200, 50.0))
        world = truth_c[i] + rng.normal(0.0, 2.0, (8, 3))  # points both cameras observe
        observed_b = world if k % 3 else world + rng.normal(0.0, 3.0, world.shape)  # wrong
        pairs.append(
            LandmarkPairs(local(world, i // per_segment), local(observed_b, j // per_segment))
        )
    alignment = solve_alignment(frames, links, Config(), angle_sigma=1e-3, pairs=pairs)
    assert 3 in alignment.measured
    Q, scale, tau = alignment.transforms[3]
    # Wrong pairs that happen to fall inside the shared angular gate pull the fit slightly.
    np.testing.assert_allclose(scale, transforms[3][1], rtol=1e-2)
    np.testing.assert_allclose(Q, transforms[3][0], atol=1e-2)


def _depth_covariances(points: np.ndarray, depth_sigma: float, lateral_sigma: float) -> np.ndarray:
    """Reconstruction covariances: ``depth_sigma`` (relative) along each ray, less across."""
    ray = points / np.linalg.norm(points, axis=1, keepdims=True)
    depth = np.linalg.norm(points, axis=1)
    along = np.einsum("ni,nj->nij", ray, ray)
    across = np.eye(3) - along
    return np.asarray(
        (depth_sigma * depth)[:, None, None] ** 2 * along
        + (lateral_sigma * depth)[:, None, None] ** 2 * across
    )


def test_similarity_from_reconstructed_points_is_robust_and_states_its_noise() -> None:
    """One place reconstructed in two visits whose units differ by 0.8, a third wrong.

    Depth errors dominate a reconstruction (3 % along the ray, 0.1 % across).  The
    similarity - scale included - comes out of the least-median consensus, the variance
    factor reads ~1 when the covariances are honest and ~100 when they understate the
    scatter tenfold, and unrelated pairs are
    exposed by a factor orders of magnitude above that.
    """
    from sightline import posegraph
    from sightline.loop import measure_similarity

    rng = np.random.default_rng(5)
    count = 150
    truth_a = np.column_stack(
        (rng.uniform(-2, 2, count), rng.uniform(-1.2, 1.2, count), rng.uniform(3, 7, count))
    )
    truth = posegraph.exp(np.array([0.3, -0.1, 0.2, 0.05, 0.15, -0.02, np.log(0.8)]))
    truth_b = truth.act(truth_a)
    cov_a = _depth_covariances(truth_a, 0.03, 0.001)
    cov_b = _depth_covariances(truth_b, 0.03, 0.001)
    points_a = truth_a + np.einsum(
        "nij,nj->ni", np.linalg.cholesky(cov_a), rng.normal(size=(count, 3))
    )
    points_b = truth_b + np.einsum(
        "nij,nj->ni", np.linalg.cholesky(cov_b), rng.normal(size=(count, 3))
    )
    wrong = rng.random(count) < 1 / 3
    points_b[wrong] = truth_b[rng.permutation(np.flatnonzero(wrong))] + rng.normal(
        0, 0.5, (wrong.sum(), 3)
    )
    found = measure_similarity(points_a, cov_a, points_b, cov_b, Config())
    assert found is not None
    assert np.count_nonzero(found.inliers & ~wrong) >= 0.9 * np.count_nonzero(~wrong)
    assert np.count_nonzero(found.inliers & wrong) <= 0.05 * np.count_nonzero(wrong)
    assert 0.6 < found.variance_factor < 1.6
    assert np.all(np.linalg.eigvalsh(found.information) > 0.0)
    # The error is within three of its own stated standard deviations, component by component.
    estimate = posegraph.Sim3(found.rotation, found.translation, np.asarray(found.scale))
    error = posegraph.log(estimate @ truth.inverse())
    sigma = np.sqrt(np.diag(np.linalg.inv(found.information)))
    assert np.all(np.abs(error) < 3.0 * sigma)
    assert sigma[6] < 0.01  # the scale is measured to better than 1 %
    understated = measure_similarity(points_a, cov_a / 100, points_b, cov_b / 100, Config())
    assert understated is not None and 60 < understated.variance_factor < 160
    np.testing.assert_allclose(understated.scale, found.scale, rtol=1e-3)
    # Unrelated pairs: either no consensus, or a fit whose residuals the covariances cannot
    # explain by orders of magnitude - the factor exposes it and weighs it down.  (The fit
    # may move every point along its uncertain direction, so the factor is lower than a fit
    # at the measured points would report: 375 here, against 0.85 for the true pairs.)
    garbage = measure_similarity(points_a, cov_a, rng.permutation(points_b), cov_b, Config())
    assert garbage is None or garbage.variance_factor > 100 * found.variance_factor


def test_keypoints_are_triangulated_from_their_neighbours() -> None:
    """A keyframe's keypoints become map points from the neighbours that see them."""
    from sightline.loop import KeyframeFeatures, triangulate_keypoints

    rng = np.random.default_rng(8)
    count = 300
    world = np.column_stack(
        (rng.uniform(-3, 3, count), rng.uniform(-2, 2, count), rng.uniform(4, 9, count))
    )
    descriptors = rng.integers(0, 256, (count, 32), dtype=np.uint8)
    poses = [
        (rotation_from_vector([0.0, 0.03 * k, 0.0]), np.array([-0.25 * k, 0.02 * k, 0.0]))
        for k in range(3)
    ]

    def view(R: np.ndarray, t: np.ndarray) -> KeyframeFeatures:
        X = world @ R.T + t
        pixels = X[:, :2] / X[:, 2:3] * CAM.fx + np.array([CAM.cx, CAM.cy])
        pixels += rng.normal(0.0, 0.3, pixels.shape)
        return KeyframeFeatures(pixels, descriptors, np.zeros(18 * 32))

    middle, others = view(*poses[1]), [(view(*poses[k]), poses[k]) for k in (0, 2)]
    points, covariances, relative = triangulate_keypoints(middle, poses[1], others, CAM, Config())
    found = np.isfinite(points[:, 0])
    assert found.mean() > 0.9
    error = np.linalg.norm(points[found] - world[found], axis=1) / world[found, 2]
    assert np.median(error) < 0.01
    assert np.all(np.linalg.eigvalsh(covariances[found]) > 0.0)
    # The relative sigma is the claim a consumer gates on: finite exactly where a point is,
    # and of the size of the error it describes (claimed at Config's pixel sigma of 1 px for
    # keypoints placed to 0.3 px; the median of a Gaussian magnitude is 0.67 sigma).
    assert np.array_equal(np.isfinite(relative), found)
    assert 0.4 < np.median(error / (0.3 * relative[found])) < 1.0


def test_bag_of_words_ranks_the_same_place_first() -> None:
    """Views of one place (the same descriptors, a few bits flipped) score above others."""
    from sightline.loop import bow_scores, train_vocabulary

    rng = np.random.default_rng(0)
    places = [rng.integers(0, 256, (400, 32), dtype=np.uint8) for _ in range(5)]

    def view(place: np.ndarray) -> np.ndarray:
        bits = np.unpackbits(place, axis=1)
        flip = rng.random(bits.shape) < 0.02
        return np.packbits(bits ^ flip, axis=1)

    images = [view(places[k]) for k in (0, 1, 2, 3, 4, 0, 1, 2)]
    vocabulary = train_vocabulary(np.concatenate(images), 256)
    words = np.stack([vocabulary.histogram(image) for image in images])
    scores = bow_scores(words)
    np.testing.assert_array_equal(bow_scores(words, [1]), scores[1:2])
    np.fill_diagonal(scores, -np.inf)
    assert [int(np.argmax(scores[k])) for k in (5, 6, 7)] == [0, 1, 2]


def test_covisibility_is_a_shared_track_within_a_segment() -> None:
    """Keyframes sharing a track are covisible; an id met again in another segment is not."""
    from sightline.closure import covisible

    segments = np.array([0, 0, 0, 0, 1])
    tracks = [np.array([1, 2]), np.array([2, 3]), np.array([3]), np.array([7]), np.array([1])]
    shared = covisible(segments, tracks)
    expected = np.array(
        [
            [1, 1, 0, 0, 0],
            [1, 1, 1, 0, 0],
            [0, 1, 1, 0, 0],
            [0, 0, 0, 1, 0],
            [0, 0, 0, 0, 1],
        ],
        bool,
    )
    np.testing.assert_array_equal(shared, expected)


def test_segment_transform_preserves_every_projection() -> None:
    """Transforming a pose and its points by one Sim(3) leaves the image unchanged."""
    import numpy as np

    from sightline.camera import Camera
    from sightline.loop import transform_points, transform_pose
    from sightline.motion import rotation_from_vector
    from sightline.rigid import LOCAL_FRAME_ID, Rigid

    rng = np.random.default_rng(11)
    camera = Camera(fx=700.0, fy=700.0, cx=319.5, cy=239.5, width=640, height=480)
    rotation = rotation_from_vector(rng.normal(0, 0.3, 3))
    centre = rng.normal(0, 1.0, 3)
    pose = Rigid(LOCAL_FRAME_ID, 0, rotation, -rotation @ centre)
    points = np.column_stack(
        (rng.uniform(-2, 2, 200), rng.uniform(-1, 1, 200), rng.uniform(4, 9, 200))
    )
    before = camera.project(pose.apply(points))
    transform = (
        rotation_from_vector(rng.normal(0, 0.4, 3)),
        float(np.exp(rng.normal(0, 0.3))),
        rng.normal(0, 2.0, 3),
    )
    rotation_new, translation_new = transform_pose(pose.R, pose.t, transform)
    pose_new = Rigid(LOCAL_FRAME_ID, 0, rotation_new, translation_new)
    after = camera.project(pose_new.apply(transform_points(points, transform)))
    assert np.allclose(before, after, atol=1e-9)


def test_pose_determinacy_sees_count_in_the_image_and_spread_in_the_information() -> None:
    """Two channels, each measuring what it can: the image sigma follows the count; the
    weakest information direction follows the spread at fixed count.  A narrow cluster
    leaves the motion along its viewing ray weak (measured 24x weaker here), which the
    image-space sigma of the observed pixels does not show - that is the translation
    gate's job (camera-centre sigma against the map's relative precision)."""
    from sightline.pnp import pose_image_sigma, pose_information

    config = Config(pixel_sigma_px=1.0)
    pose = Rigid(source=LOCAL_FRAME_ID, target=1, R=np.eye(3), t=np.zeros(3))

    def at(pixels: np.ndarray) -> float:
        points = CAM.backproject(pixels, rng.uniform(3.0, 12.0, pixels.shape[0]))
        projected = CAM.project(points)
        return pose_image_sigma(
            pose, points, np.zeros((points.shape[0], 3, 3)), projected, CAM, config
        )

    rng = np.random.default_rng(2)
    spread = rng.uniform([0, 0], [1280, 720], (30, 2))
    many = rng.uniform([0, 0], [1280, 720], (300, 2))
    # Information grows with the count: sigma ~ 1/sqrt(n) for the same spread.
    assert 2.0 < at(spread) / at(many) < 4.5
    # At fixed count the spread sets the weakest information direction: the same 30
    # pixels clustered in 160x160 px leave a mode ~24x weaker than spread across the frame.
    narrow = rng.uniform([560, 280], [720, 440], (30, 2))

    def weakest(pixels: np.ndarray) -> float:
        points = CAM.backproject(pixels, rng.uniform(3.0, 12.0, pixels.shape[0]))
        projected = CAM.project(points)
        information = pose_information(
            pose, points, np.zeros((points.shape[0], 3, 3)), projected, CAM, config
        )
        return float(np.linalg.eigvalsh(information)[0])

    assert weakest(narrow) < 0.1 * weakest(spread)


def test_partial_coverage_frames_are_not_rejected_for_the_unobserved_image() -> None:
    """A measurement is valid if it determines what it measures.

    A test recording rejected frames with 111 inliers at 1.4 px median residual because the
    pose covariance was propagated to a synthetic full-image grid: the unobserved 92 %
    of the grid reached the 2 px limit and each rejection fed a stricter next frame -
    the start of a tracking loss.  Inliers covering part of the image determine the
    pose *at their observations*; what the unobserved directions owe the map is the
    translation test (camera-centre sigma against the map's own relative precision),
    and degenerate geometry is still refused outright.
    """
    rng = np.random.default_rng(3)
    for box in ([640, 1280, 0, 720], [0, 200, 0, 120]):  # right half; one corner
        pixels = rng.uniform(box[0], box[1], (60, 2))
        points = CAM.backproject(pixels, rng.uniform(3.0, 12.0, 60))
        uv = CAM.project(points) + rng.normal(0, 0.3, (60, 2))
        proposal = pnp_pose(
            points, np.tile(np.eye(3) * 1e-6, (60, 1, 1)), uv, CAM, 1, Config(pixel_sigma_px=1.0)
        )
        assert proposal.accepted, (box, proposal.reason)
    # Collinear observations determine nothing: no hypothesis, not a loose acceptance.
    line = np.column_stack((np.linspace(0, 1280, 60), np.full(60, 360.0)))
    points = CAM.backproject(line, np.full(60, 8.0))
    uv = CAM.project(points) + rng.normal(0, 0.3, (60, 2))
    proposal = pnp_pose(
        points, np.tile(np.eye(3) * 1e-6, (60, 1, 1)), uv, CAM, 1, Config(pixel_sigma_px=1.0)
    )
    assert not proposal.accepted


def test_rotation_from_tracks_recovers_the_true_turn_and_rejects_bad_tracks() -> None:
    """The compounded frame-to-frame rotation is what carries the pose through a loss."""
    rng = np.random.default_rng(7)
    points_world = rng.uniform(-1.0, 1.0, (400, 3))
    points_world[:, 2] += 6.0  # in front of both cameras
    true_turn = motion.rotation_from_vector(np.array([0.03, -0.11, 0.05]))
    pixels_a = CAM.project(points_world)
    pixels_b = CAM.project(points_world @ true_turn.T)
    pixels_b[:40] += rng.normal(0.0, 8.0, (40, 2))  # 10 % of the tracks are wrong
    result = epipolar.rotation_from_tracks(pixels_a, pixels_b, CAM, 2.0, np.random.default_rng(0))
    assert result is not None
    rotation, inliers = result
    assert inliers >= 350
    assert rotation_angle_deg(rotation @ true_turn.T) < 0.05
    # Too few surviving tracks: no measurement rather than a guess.
    assert epipolar.rotation_from_tracks(pixels_a[:4], pixels_b[:4], CAM, 2.0, rng) is None


def test_rotation_from_tracks_does_not_read_a_sideways_step_over_a_floor_as_a_turn() -> None:
    """Kabsch fits ``b = R a``; a translating camera's flow is absorbed as rotation.

    A camera 1.5 units above a floor, pitched down 45 deg, steps sideways without turning.
    The near floor flows by ~8 px per 0.02-unit step, which Kabsch reads as a ~0.47 deg
    turn.  The epipolar fit with a free translation direction must remove that bias (here
    by far more than the 5x asserted) and must leave a pure turn of the same camera as
    precise as Kabsch makes it.  The floor is a plane - two-view geometry's degenerate
    scene, whose twin interpretation only cheirality rejects - so this is the hard case.
    """
    rng = np.random.default_rng(5)
    tilt = rotation_from_vector([np.pi / 4, 0.0, 0.0])  # T_CW rotation; world y is down
    rays = CAM.rays(rng.uniform([0, 0], [CAM.width, CAM.height], (400, 2))) @ tilt
    floor = rays * (1.5 / rays[:, 1])[:, None]  # world points on the plane y = 1.5

    def measured(centre: np.ndarray, turn: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        before = CAM.project(floor @ tilt.T) + rng.normal(0.0, 0.5, (400, 2))
        after = CAM.project((floor - centre) @ (turn @ tilt).T) + rng.normal(0.0, 0.5, (400, 2))
        bearings = (motion.unit_bearings(CAM, before), motion.unit_bearings(CAM, after))
        kabsch = motion.vector_from_rotation(epipolar._kabsch(*bearings))
        result = epipolar.rotation_from_tracks(
            before, after, CAM, 2.0, np.random.default_rng(int(rng.integers(1 << 30)))
        )
        assert result is not None
        return kabsch, motion.vector_from_rotation(result[0] @ turn.T)

    step = [measured(np.array([0.02, 0.0, 0.0]), np.eye(3)) for _ in range(20)]
    kabsch_bias = float(np.linalg.norm(np.mean([k for k, _ in step], axis=0)))
    refined_bias = float(np.linalg.norm(np.mean([r for _, r in step], axis=0)))
    assert np.degrees(kabsch_bias) > 0.4
    assert refined_bias < kabsch_bias / 5.0
    # A pure turn: no translation to find, the Kabsch solution stands.
    turn = rotation_from_vector([0.0, 0.02, 0.01])
    for _ in range(5):
        _, error = measured(np.zeros(3), turn)
        assert np.degrees(float(np.linalg.norm(error))) < 0.05


def test_translation_direction_is_the_centre_step_with_its_sign_from_cheirality() -> None:
    """The coast chains ``centre + step * R_a^T d``: ``d`` must be b's centre in camera a.

    ``X_b = R X_a + t`` puts camera b's centre at ``-R^T t`` in camera a.  The epipolar rows
    only fix ``t`` up to sign; the sign is what the points' positive depths decide, so it
    must be right on every pair - including the first frame of a loss, where no earlier
    direction exists.  Motions are random in direction (forward, backward, sideways) and
    small against the scene depth, as between consecutive video frames.
    """
    rng = np.random.default_rng(31)
    points = _scene(rng, 300)
    for _ in range(200):
        rotation = rotation_from_vector(rng.normal(0.0, 0.02, 3))
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)
        centre = direction * rng.uniform(0.05, 0.3)  # camera b's centre in camera a
        translation = -rotation @ centre
        pixels_a = CAM.project(points) + rng.normal(0.0, 0.3, (300, 2))
        pixels_b = CAM.project(points @ rotation.T + translation) + rng.normal(0.0, 0.3, (300, 2))
        measured = epipolar.translation_direction(rotation, pixels_a, pixels_b, CAM)
        assert measured is not None
        assert abs(float(np.linalg.norm(measured)) - 1.0) < 1e-12
        assert float(measured @ direction) > 0.95
        # The essential-matrix fallback returns the same quantity.  Its 5-point fit is
        # itself ill-conditioned at the shortest of these baselines, so its convention is
        # checked where the decomposition is determined: the same motion, scaled up.
        far = CAM.project(points @ rotation.T - rotation @ (4.0 * centre))
        essential = epipolar.essential_motion(
            pixels_a, far + rng.normal(0.0, 0.3, (300, 2)), CAM, 1.0
        )
        assert essential is not None and float(essential[1] @ direction) > 0.95


def _distant_scene(rng: np.random.Generator, n: int = 500) -> tuple[np.ndarray, np.ndarray]:
    """A rotated view of very distant points: translation is not observable."""
    xy = np.column_stack((rng.uniform(-40, 40, n), rng.uniform(-25, 25, n)))
    points = np.column_stack((xy, np.full(n, 1000.0)))
    rotation = rotation_from_vector(np.array([0.0, 0.02, 0.0]))
    truth = Rigid(source=LOCAL_FRAME_ID, target=7, R=rotation, t=np.zeros(3))
    return points, CAM.project(truth.apply(points)) + rng.normal(0, 0.5, (n, 2))


def test_prior_makes_an_unobservable_pose_a_bounded_map_estimate() -> None:
    """A distant, rotating view leaves translation undetermined; the prior bounds it.

    Without a prior the image alone cannot pick a translation (sigma 37 px, rejected at
    any gate).  With a prior whose width is the motion model's measured error, the pose
    becomes a maximum a posteriori estimate: accepted, well inside the gate, and never
    further from the prior than the prior's own sigma - so the map gains a pose whose
    error is bounded instead of losing the frame and starting a new segment.
    """
    rng = np.random.default_rng(12)
    points, uv = _distant_scene(rng)
    cov = np.tile(np.eye(3) * 1e-6, (points.shape[0], 1, 1))
    proposal = pnp_pose(points, cov, uv, CAM, 7, Config(pose_sigma_factor=2.0))
    assert not proposal.accepted and proposal.weakest_rotation_share < 0.01
    identity = Rigid(source=LOCAL_FRAME_ID, target=7, R=np.eye(3), t=np.zeros(3))
    tight = pnp.PosePrior(identity, rotation_sigma=1e-3, centre_sigma=0.05)
    bounded = pnp_pose(points, cov, uv, CAM, 7, Config(pose_sigma_factor=2.0), tight)
    assert bounded.accepted and bounded.pose is not None
    assert bounded.image_sigma_px < 1.0 and 0.0 < bounded.prior_share < 0.01
    offset = bounded.pose.origin_in_target() - identity.origin_in_target()
    assert float(np.linalg.norm(offset)) <= 3.0 * tight.centre_sigma
    # A prior too wide to bound the unobservable direction is correctly refused: the
    # gate then measures that nothing (neither image nor model) determines the pose.
    wide = pnp.PosePrior(identity, rotation_sigma=0.2, centre_sigma=1000.0)
    refused = pnp_pose(points, cov, uv, CAM, 7, Config(pose_sigma_factor=2.0), wide)
    assert not refused.accepted and refused.weakest_rotation_share < 0.01


def test_prior_pull_on_the_pose_does_not_depend_on_the_map_origin() -> None:
    """Moving the map's origin must not change the MAP pose relative to the scene.

    The prior's centre sigma is a camera-centre error.  Placed on ``t = -R c`` instead, the
    rotation-translation coupling ``tau = -[t]x phi - R dc`` grows with ``|t|``, i.e. with
    the distance to an arbitrary origin, and the prior's pull on the rotation with it.
    The same weakly observed frame (a dozen noisy points) is solved with the same prior in
    the original local frame and in one translated by ~600 map units.
    """
    from sightline.pnp import refine_pose

    rng = np.random.default_rng(17)
    points = _scene(rng, 12)
    truth = _pose(7, [0.02, -0.05, 0.01], [0.3, -0.1, 0.2])
    uv = CAM.project(truth.apply(points)) + rng.normal(0.0, 1.0, (12, 2))
    cov = np.tile(np.eye(3) * 1e-6, (12, 1, 1))
    predicted = _pose(7, [0.03, -0.04, 0.0], [0.45, -0.05, 0.1])

    def solve(shift: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        moved = Rigid(
            source=LOCAL_FRAME_ID,
            target=7,
            R=predicted.R,
            t=-predicted.R @ (predicted.origin_in_target() + shift),
        )
        prior = pnp.PosePrior(moved, 0.01, 0.1)
        pose, _ = refine_pose(moved, points + shift, cov, uv, CAM, Config(), prior=prior)
        return pose.R, pose.origin_in_target() - shift

    rotation, centre = solve(np.zeros(3))
    shifted_rotation, shifted_centre = solve(np.array([400.0, -250.0, 350.0]))
    assert rotation_angle_deg(shifted_rotation @ rotation.T) < 1e-6
    np.testing.assert_allclose(shifted_centre, centre, atol=1e-6)
    # The prior has power here: the MAP pose is pulled measurably towards it.
    image_only, _ = refine_pose(predicted, points, cov, uv, CAM, Config())
    assert rotation_angle_deg(image_only.R @ rotation.T) > 0.01


def test_pose_acceptance_does_not_depend_on_the_map_origin() -> None:
    """The translation gate asks where the camera *centre* is, which no gauge changes.

    Regression: the gate read the sigma of the parameter ``t = -R c``, whose perturbation
    ``tau = -[t]x phi - R dc`` carries the rotation uncertainty times the distance to the
    map origin.  The same frame, 60 points at 1 px, had a translation sigma of 0.005
    near the origin and 2.85 at |t| = 6620 - a run's real gauge - and was rejected there.
    """
    rng = np.random.default_rng(13)
    points = _scene(rng, 60)
    truth = _pose(7, [0.05, -0.1, 0.02], [0.4, -0.2, 1.0])
    uv = CAM.project(truth.apply(points)) + rng.normal(0.0, 1.0, (60, 2))
    cov = np.tile(np.eye(3) * 1e-6, (60, 1, 1))
    results = []
    for shift in (np.zeros(3), np.array([5719.0, 1715.7, -2859.5])):
        proposal = pnp_pose(points + shift, cov, uv, CAM, 7, Config())
        assert proposal.accepted, proposal.reason
        assert proposal.pose is not None
        results.append((proposal.pose.origin_in_target() - shift, proposal.image_sigma_px))
    np.testing.assert_allclose(results[1][0], results[0][0], atol=1e-6)
    np.testing.assert_allclose(results[1][1], results[0][1], rtol=1e-3)


def test_loose_prior_does_not_move_a_well_determined_pose() -> None:
    rng = np.random.default_rng(13)
    points = _scene(rng, 300)
    truth = _pose(7, [0.05, -0.1, 0.02], [0.4, -0.2, 1.0])
    uv = CAM.project(truth.apply(points)) + rng.normal(0, 0.5, (300, 2))
    cov = np.tile(np.eye(3) * 1e-6, (300, 1, 1))
    prior = pnp.PosePrior(_pose(7, [0, 0, 0], [0, 0, 0]), 0.2, 5.0)
    plain = pnp_pose(points, cov, uv, CAM, 7, Config())
    with_prior = pnp_pose(points, cov, uv, CAM, 7, Config(), prior)
    assert plain.accepted and with_prior.accepted and plain.pose is not None
    assert with_prior.pose is not None
    assert with_prior.prior_share < 1e-3
    np.testing.assert_allclose(
        with_prior.pose.origin_in_target(), plain.pose.origin_in_target(), atol=1e-3
    )


def test_registration_applies_a_measured_scale_however_far_the_bridge_was() -> None:
    """A segment whose links determine its scale is registered even 12x from its bridge.

    The bridge's unit is a scene-depth prior; agreeing links that fix the scale are a
    measurement, and the measurement wins however far it moves the segment.
    """
    from sightline.loop import ImageLink, predict_link, solve_alignment

    rng = np.random.default_rng(21)
    count, per_segment = 30, 10
    truth_R = [rotation_from_vector(rng.normal(0, 0.4, 3)) for _ in range(count)]
    truth_c = rng.normal(0, 3.0, (count, 3))
    transforms = {
        0: (np.eye(3), 1.0, np.zeros(3)),
        1: (rotation_from_vector([0.1, 0.2, -0.1]), 1.5, np.array([2.0, -1.0, 0.5])),
        2: (rotation_from_vector([-0.2, 0.1, 0.3]), 12.0, np.array([-4.0, 2.0, 1.0])),
    }
    frames = []
    for i in range(count):
        Q, scale, tau = transforms[i // per_segment]
        frames.append((i, i // per_segment, truth_R[i] @ Q, Q.T @ (truth_c[i] - tau) / scale))
    links = []
    for _k in range(200):
        i, j = (int(v) for v in rng.choice(count, 2, replace=False))
        if i // per_segment == j // per_segment:
            continue
        rotation, offset = predict_link(truth_R[i], truth_c[i], truth_R[j], truth_c[j])
        links.append(ImageLink(i, j, rotation, offset / np.linalg.norm(offset), 200, 50.0))
    alignment = solve_alignment(frames, links, Config(), angle_sigma=1e-3)
    assert alignment.measured == {0, 1, 2}
    np.testing.assert_allclose(alignment.transforms[1][1], 1.5, rtol=1e-6)
    np.testing.assert_allclose(alignment.transforms[2][1], 12.0, rtol=1e-6)
    assert alignment.attempts[2][2] < Config().loop_max_scale_sigma


def test_clustered_variance_is_honest_when_residuals_share_a_group_error() -> None:
    """A mean of 50 x 20 values with an error per row and per column, 400 draws.

    The independent formula claims a fifth of the true spread; the two-way one is right to 20 %.
    """
    from sightline.loop import _clustered_variance

    rng = np.random.default_rng(0)
    rows, columns = np.repeat(np.arange(50), 20), np.tile(np.arange(20), 50)
    jacobian, inverse = np.ones((1000, 1)), np.array([[1.0 / 1000.0]])
    means, claimed, independent = [], [], []
    for _ in range(400):
        value = rng.normal(size=50)[rows] + rng.normal(size=20)[columns] + rng.normal(size=1000)
        residual = value - value.mean()
        means.append(value.mean())
        groups = np.column_stack((rows, columns))
        claimed.append(_clustered_variance(jacobian, residual, inverse, groups))
        independent.append(residual.var() / 1000.0)
    assert 0.8 < np.sqrt(np.mean(claimed)) / np.std(means) < 1.2
    assert np.sqrt(np.mean(independent)) / np.std(means) < 0.3
    one_group = np.column_stack((np.zeros(1000, int), columns))
    assert _clustered_variance(jacobian, residual, inverse, one_group) == np.inf


def test_a_revisit_measures_the_same_scale_both_ways() -> None:
    """Both point sets are noisy: the scale must not be attenuated by the regressor's noise.

    Points known to 10 % in depth on both sides, true scale 1.3.  Linearised at the measured
    points the fit read the scale 2.4 % low from a to b and 3.5 % low from b to a (so the two
    disagreed by 6 %); at the adjusted points it is unbiased and the two are inverse.
    """
    from sightline.loop import measure_similarity

    scale, count = 1.3, 200
    R = rotation_from_vector([0.05, 0.35, -0.03])
    t = np.array([0.4, -0.1, 0.6])

    def noisy(points: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        distance = np.linalg.norm(points, axis=1)
        ray = points / distance[:, None]
        along, across = 0.10 * distance, 0.003 * distance
        covariance = (
            np.einsum("ni,nj->nij", ray, ray) * (along**2 - across**2)[:, None, None]
            + np.eye(3) * (across**2)[:, None, None]
        )
        error = ray * (rng.normal(0.0, 1.0, count) * along)[:, None]
        error += rng.normal(0.0, 1.0, (count, 3)) * across[:, None]
        return points + error, covariance

    forward, backward, claimed = [], [], []
    for seed in range(12):
        rng = np.random.default_rng(seed)
        in_a = np.column_stack(
            (rng.uniform(-2, 2, count), rng.uniform(-1.5, 1.5, count), rng.uniform(3, 8, count))
        )
        a, cov_a = noisy(in_a, rng)
        b, cov_b = noisy(scale * in_a @ R.T + t, rng)
        there = measure_similarity(a, cov_a, b, cov_b, Config())
        back = measure_similarity(b, cov_b, a, cov_a, Config())
        assert there is not None and back is not None
        forward.append(np.log(there.scale / scale))
        backward.append(np.log(back.scale * scale))
        claimed.append(1.0 / np.sqrt(there.information[6, 6]))
    standard_error = float(np.std(forward)) / np.sqrt(len(forward))
    assert abs(np.mean(forward)) < 3.0 * standard_error
    assert abs(np.mean(np.add(forward, backward))) < 3.0 * standard_error
    assert 0.6 < np.std(forward) / np.median(claimed) < 1.6  # the claimed sigma is the scatter


def test_a_shared_scale_error_widens_only_the_scale() -> None:
    """Variance added to a link's log scale adds to that marginal and to no other."""
    from sightline.loop import LoopMeasurement

    rng = np.random.default_rng(3)
    root = rng.normal(size=(7, 7))
    measurement = LoopMeasurement(
        np.eye(3), np.zeros(3), 1.1, root @ root.T + 7.0 * np.eye(7), np.ones(4, bool), 1.0
    )
    wider = measurement.with_scale_variance(0.02**2)
    before = np.diag(np.linalg.inv(measurement.information))
    after = np.diag(np.linalg.inv(wider.information))
    np.testing.assert_allclose(after[6] - before[6], 0.02**2, rtol=1e-9)
    np.testing.assert_allclose(after[:6], before[:6], rtol=1e-9)
    assert wider.scale == measurement.scale and wider.information[6, 6] < root[6] @ root[6] + 7.0
