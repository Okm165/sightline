"""The estimator against a rendered room whose camera path is known."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from sightline.calibrate import estimate_focal, estimate_lens
from sightline.config import Settings
from sightline.track import INIT, LOST, TRACKING, Features, FrameResult, Tracker, extract, match
from synthetic import (
    HFOV_DEG,
    Sequence,
    absolute_trajectory_error,
    camera_for,
    path_length,
    umeyama,
)

SETTINGS = Settings()
COUNT = 2000


def _features(sequence: Sequence) -> list[Features]:
    return [extract(image, COUNT) for image in sequence.images]


@pytest.fixture(scope="module")
def room_features(room_sequence: Sequence) -> list[Features]:
    return _features(room_sequence)


def _track(features: list[Features], camera: object) -> tuple[Tracker, list[FrameResult]]:
    tracker = Tracker(SETTINGS, camera)  # type: ignore[arg-type]
    return tracker, [tracker.step(k, k / 30.0, found) for k, found in enumerate(features)]


@pytest.fixture(scope="module")
def tracked(
    room_sequence: Sequence, room_features: list[Features]
) -> tuple[Tracker, list[FrameResult]]:
    cv2.setRNGSeed(12345)
    return _track(room_features, room_sequence.camera)


def test_keypoints_are_one_per_position_and_match_themselves(room_sequence: Sequence) -> None:
    found = extract(room_sequence.images[0], COUNT)
    assert 500 < len(found.points) <= COUNT and found.descriptors.shape == (len(found.points), 128)
    assert len(np.unique(np.round(found.points * 4), axis=0)) == len(found.points)
    query, train, _distance = match(found.descriptors, found.descriptors)
    assert query.size > 0.9 * len(found.points) and np.array_equal(query, train)


def test_the_path_is_the_camera_s_within_a_fraction_of_a_percent(
    room_sequence: Sequence, tracked: tuple[Tracker, list[FrameResult]]
) -> None:
    """One segment, every frame after the two-view start posed, and the path is the truth's
    up to the gauge: 0.09 % of its length (the Lucas-Kanade core it replaced: 0.6 %)."""
    tracker, results = tracked
    assert [r.status for r in results].count(LOST) == 0 and tracker.map.segment == 0
    assert sum(r.status == INIT for r in results) < 15
    path = tracker.map.final_path()
    frames = sorted(path)
    assert len(frames) >= len(results) - 15
    estimate = np.array([path[f].origin_in_target() for f in frames])
    truth = np.array([room_sequence.poses[f].origin_in_target() for f in frames])
    error, _ = absolute_trajectory_error(estimate, truth)
    assert error < 0.003 * path_length(truth)
    # The map's unit does not change along the way.
    half = len(frames) // 2
    first, second = (
        umeyama(estimate[:half], truth[:half])[0],
        umeyama(estimate[half:], truth[half:])[0],
    )
    assert abs(np.log(second / first)) < 0.01


def test_the_estimator_s_noise_model_holds_on_its_own_data(
    tracked: tuple[Tracker, list[FrameResult]],
) -> None:
    """What the estimator says of itself is true here: the pose explains nearly every match,
    the residuals sit at the noise it measures, and the window adjustment at a tenth of a
    pixel on rendered images."""
    tracker, results = tracked
    posed = [r.metrics for r in results if r.status == TRACKING and "inlier_ratio" in r.metrics]
    assert np.median([m["inlier_ratio"] for m in posed]) > 0.85
    assert np.median([m["noise_scale"] for m in posed]) < 3.0
    assert np.median([m["ba_rms_px"] for m in posed if "ba_rms_px" in m]) < 0.3
    assert tracker.sigma_px < 0.3


def test_every_posed_frame_has_a_prior_once_two_frames_are_posed(
    tracked: tuple[Tracker, list[FrameResult]],
) -> None:
    """The prior is the constant-velocity prediction; the posterior lands near it, and the
    log can show both for every frame."""
    _tracker, results = tracked
    posed = [r for r in results if r.pose is not None]
    with_prior = [r for r in posed if r.prior is not None]
    assert len(with_prior) >= len(posed) - 3
    assert np.median([r.metrics["innovation_shift"] for r in with_prior]) < 0.01


def test_a_turn_in_place_is_tracked_by_bearings(room_sequence: Sequence) -> None:
    """Frames that only rotate add no landmark (no baseline, no depth), yet every keypoint
    they share with a keyframe is a bearing that measures the rotation: the pose follows."""
    from sightline.motion import rotation_from_vector
    from sightline.rigid import LOCAL_FRAME_ID, Rigid
    from synthetic import render, room

    scene, camera = room(3), room_sequence.camera
    walk = room_sequence.poses[:40]
    last = walk[-1]
    turn = []
    for k in range(1, 31):  # 30 degrees of yaw about the last camera centre
        rotation = rotation_from_vector([0.0, np.radians(-1.0 * k), 0.0]) @ last.R
        turn.append(Rigid(LOCAL_FRAME_ID, 39 + k, rotation, -rotation @ last.origin_in_target()))
    poses = [*walk, *turn]
    images = [*room_sequence.images[:40], *(render(scene, camera, pose) for pose in turn)]
    cv2.setRNGSeed(12345)
    tracker, results = _track([extract(image, COUNT) for image in images], camera)
    assert all(r.status == TRACKING for r in results[40:])
    assert max(r.metrics.get("bearings", 0.0) for r in results[40:]) > 50
    first, final = results[39].pose, results[-1].pose
    assert first is not None and final is not None
    turned = final.R @ first.R.T
    truth = poses[-1].R @ poses[39].R.T
    error = np.degrees(np.arccos(np.clip((np.trace(turned @ truth.T) - 1.0) / 2.0, -1.0, 1.0)))
    assert error < 0.5
    # ... and the camera stays where it was, in units of the scene's depth.
    moved = np.linalg.norm(final.origin_in_target() - first.origin_in_target())
    assert moved < 0.05 * tracker.depth


def test_after_a_gap_the_camera_re_enters_the_map_it_sees_again(
    room_sequence: Sequence, room_features: list[Features]
) -> None:
    """Frames that show nothing have no pose (the estimator says so instead of extrapolating).
    When the map comes back into view its descriptors are found again: the same segment
    continues, with no new gauge."""
    blank = Features(np.empty((0, 2), np.float32), np.empty((0, 128), np.uint8))
    sequence = [*room_features[:50], *([blank] * 25), *room_features[50:]]
    cv2.setRNGSeed(12345)
    tracker, results = _track(sequence, room_sequence.camera)
    assert all(r.status == LOST and r.pose is None for r in results[50:75])
    assert results[75].status == TRACKING and tracker.map.segment == 0
    path = tracker.map.final_path()
    frames = [f for f in sorted(path) if f < 50 or f >= 75]
    estimate = np.array([path[f].origin_in_target() for f in frames])
    truth = np.array(
        [room_sequence.poses[f if f < 50 else f - 25].origin_in_target() for f in frames]
    )
    error, _ = absolute_trajectory_error(estimate, truth)
    assert error < 0.003 * path_length(truth)


def test_a_place_never_seen_starts_a_new_segment(
    room_sequence: Sequence, room_features: list[Features]
) -> None:
    """After a loss in front of a different scene nothing of the old map is found: a new
    segment is initialised from two views, placed where the camera was last posed and
    labelled as a guess until a loop link measures it."""
    from synthetic import render, room

    other = room(11)  # the same walls, another texture: nothing matches
    elsewhere = [
        extract(render(other, room_sequence.camera, pose), COUNT)
        for pose in room_sequence.poses[50:]
    ]
    blank = Features(np.empty((0, 2), np.float32), np.empty((0, 128), np.uint8))
    cv2.setRNGSeed(12345)
    tracker, results = _track(
        [*room_features[:50], *([blank] * 25), *elsewhere], room_sequence.camera
    )
    assert tracker.map.segment == 1 and tracker.map.placement_source[1] != "measured"
    assert results[-1].status == TRACKING and results[-1].segment == 1


@pytest.mark.parametrize("wrong_hfov", [58.0, 84.0])
def test_the_focal_length_is_measured_from_a_run_at_a_wrong_one(
    room_features: list[Features], wrong_hfov: float
) -> None:
    """Mapped with a 12-14 degree error in the field of view, the cost profile finds it."""
    camera = camera_for(wrong_hfov)
    cv2.setRNGSeed(12345)
    tracker, _ = _track(room_features, camera)
    estimate = estimate_focal(tracker.map, camera, tracker.sigma_px)
    assert estimate.determined, estimate.reason
    assert abs(estimate.hfov_deg - HFOV_DEG) < 3.0, estimate.profile


def test_a_lens_s_radial_distortion_is_measured_with_the_focal_length(
    room_sequence: Sequence,
) -> None:
    """Barrel distortion (k1 = -0.2) applied to the rendered room: the joint profile over k1
    and the field of view finds both."""
    camera = room_sequence.camera
    h, w = room_sequence.images[0].shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    grid = np.stack([xx.ravel(), yy.ravel()], 1).reshape(-1, 1, 2)
    source = cv2.undistortPoints(grid, camera.K, np.array([-0.2, 0, 0, 0]), P=camera.K)
    source = source.reshape(h, w, 2)
    distorted = [
        np.asarray(cv2.remap(image, source[..., 0], source[..., 1], cv2.INTER_LINEAR), np.uint8)
        for image in room_sequence.images
    ]
    cv2.setRNGSeed(12345)
    tracker, _ = _track([extract(image, COUNT) for image in distorted], camera)
    focal, lens = estimate_lens(tracker.map, camera, tracker.sigma_px)
    assert lens.determined, (lens.reason, lens.profile)
    assert abs(lens.k1 + 0.2) < 0.05, lens.profile
    assert abs(focal.hfov_deg - HFOV_DEG) < 4.0, lens.profile
