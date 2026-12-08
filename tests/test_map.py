"""The map's bookkeeping: landmarks by id, the path record and the final path's spreading."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest

from sightline.map import Landmarks, Map
from sightline.motion import rotation_from_vector
from sightline.rigid import LOCAL_FRAME_ID, Rigid, rotation_angle_deg

F64 = npt.NDArray[np.float64]


def _pose(frame: int, centre: F64, rotation: F64 | None = None) -> Rigid:
    r = np.eye(3) if rotation is None else rotation
    return Rigid(LOCAL_FRAME_ID, frame, r, -r @ centre)


def _straight(frame: int) -> Rigid:
    return _pose(frame, np.array([0.1 * frame, 0.0, 0.0]))


def _keyframe(the_map: Map, pose: Rigid) -> None:
    ids = np.arange(5, dtype=np.int64)
    the_map.add_keyframe(pose.target, pose, ids, np.zeros((5, 2), np.float32))
    the_map.record(pose.target, pose)


def _mapped(frames: int = 11, every: int = 5) -> Map:
    """Keyframes at 0, 5, 10 on a straight path, every other frame recorded against them."""
    the_map = Map()
    for frame in range(frames):
        if frame % every == 0:
            _keyframe(the_map, _straight(frame))
        else:
            the_map.record(frame, _straight(frame))
    return the_map


def _centres(path: dict[int, Rigid]) -> F64:
    return np.stack([path[frame].origin_in_target() for frame in sorted(path)])


def test_the_final_path_is_the_recorded_one_until_the_map_moves() -> None:
    the_map = _mapped()
    path = the_map.final_path()
    assert sorted(path) == list(range(11))
    for frame, pose in path.items():
        assert (pose.source, pose.target) == (LOCAL_FRAME_ID, frame)
        np.testing.assert_allclose(pose.origin_in_target(), _straight(frame).origin_in_target())
    current = the_map.current_pose(7)
    assert current is not None
    np.testing.assert_allclose(current.origin_in_target(), [0.7, 0.0, 0.0], atol=1e-12)
    assert the_map.current_pose(99) is None


def test_a_keyframe_correction_is_spread_over_both_neighbouring_intervals() -> None:
    """Moving the middle keyframe moves the path as a tent: no step anywhere.

    Frames are stored relative to their keyframe; the discrepancy between the chain measured
    through an interval and the adjusted next keyframe is spread along the interval on the
    SE(3) geodesic, so frames 1-4 take 1/5 ... 4/5 of the correction, frame 5 all of it,
    frames 6-9 the remainder towards the unmoved keyframe at 10.
    """
    the_map = _mapped()
    before = _centres(the_map.final_path())
    delta = np.array([0.0, 0.05, 0.0])
    middle = the_map.keyframes[1]
    middle.pose = _pose(5, middle.pose.origin_in_target() + delta)
    after = _centres(the_map.final_path())
    shift = after - before
    tent = np.minimum(np.arange(11), 10 - np.arange(11)) / 5.0
    np.testing.assert_allclose(shift, tent[:, None] * delta, atol=1e-12)
    np.testing.assert_allclose(after[5], middle.pose.origin_in_target(), atol=1e-12)
    steps = np.linalg.norm(np.diff(shift, axis=0), axis=1)
    assert float(steps.max()) == pytest.approx(0.2 * float(np.linalg.norm(delta)))


def test_a_rotated_correction_is_spread_along_the_geodesic() -> None:
    the_map = _mapped()
    turn = rotation_from_vector([0.0, 0.0, np.radians(4.0)])
    middle = the_map.keyframes[1]
    middle.pose = _pose(5, middle.pose.origin_in_target() + np.array([0.0, 0.02, 0.01]), turn)
    path = the_map.final_path()
    angles = [rotation_angle_deg(path[frame].R) for frame in range(11)]
    np.testing.assert_allclose(angles, np.minimum(np.arange(11), 10 - np.arange(11)) * 0.8)
    np.testing.assert_allclose(path[5].R, middle.pose.R, atol=1e-12)
    np.testing.assert_allclose(path[5].t, middle.pose.t, atol=1e-12)


def test_no_correction_is_spread_across_a_segment_boundary() -> None:
    the_map = _mapped(frames=6)  # keyframes 0 and 5, frames 1-4
    the_map.new_segment(2.0, the_map.keyframes[-1].pose)
    _keyframe(the_map, _pose(9, np.array([5.0, 0.0, 0.0])))  # a new segment's gauge
    assert the_map.keyframes[-1].measured is None and the_map.keyframes[-1].segment == 1
    assert [kf.frame_id for kf in the_map.segment_keyframes()] == [9]
    path = the_map.final_path()
    np.testing.assert_allclose(path[5].origin_in_target(), [0.5, 0.0, 0.0])
    np.testing.assert_allclose(path[9].origin_in_target(), [5.0, 0.0, 0.0])


def test_a_new_segment_is_placed_by_its_bridge() -> None:
    the_map = _mapped(frames=6)
    anchor = the_map.keyframes[-1].pose  # the last measured camera of segment 0
    the_map.new_segment(2.0, anchor)
    # The new segment's origin is the anchor camera; its unit is 2 of segment 0's.
    origin = the_map.placed_points(np.zeros((1, 3)), 1)[0]
    np.testing.assert_allclose(origin, anchor.origin_in_target(), atol=1e-12)
    ahead = the_map.placed_points(np.array([[0.0, 0.0, 1.0]]), 1)[0]
    axis = anchor.R.T @ np.array([0.0, 0.0, 1.0])
    np.testing.assert_allclose(ahead - origin, 2.0 * axis, atol=1e-12)
    camera = the_map.placed(_pose(9, np.zeros(3)), 1)
    np.testing.assert_allclose(camera.origin_in_target(), anchor.origin_in_target(), atol=1e-12)
    np.testing.assert_allclose(camera.R, anchor.R, atol=1e-12)


def test_landmarks_are_kept_sorted_by_id_with_symmetric_covariances() -> None:
    landmarks = Landmarks()
    cov = np.array([[2.0, 0.5, 0.0], [0.4, 1.0, 0.2], [0.0, 0.3, 3.0]])
    landmarks.insert(
        np.array([7, 3], np.int64), np.array([[7.0, 0, 1], [3.0, 0, 1]]), np.stack([cov, cov]), 0, 1
    )
    landmarks.insert(np.array([5], np.int64), np.array([[5.0, 0, 1]]), cov[None], 1, 2)
    assert landmarks.ids.tolist() == [3, 5, 7] and len(landmarks) == 3
    assert landmarks.means[:, 0].tolist() == [3.0, 5.0, 7.0]
    assert landmarks.segment.tolist() == [0, 1, 0] and landmarks.created.tolist() == [1, 2, 1]
    np.testing.assert_array_equal(landmarks.covariances[0], landmarks.covariances[0].T)
    assert landmarks.rows(np.array([5, 4, 7, 99])).tolist() == [1, -1, 2, -1]
    assert landmarks.rows(np.array([5, 7]), segment=0).tolist() == [-1, 2]
    assert landmarks.remove(np.array([3, 99], np.int64)) == 1
    assert landmarks.ids.tolist() == [5, 7]
    assert Landmarks().rows(np.array([1])).tolist() == [-1]


def test_observations_are_the_trusted_ones() -> None:
    the_map = Map()
    pose = _straight(0)
    the_map.add_keyframe(0, pose, np.array([1, 2, 3], np.int64), np.ones((3, 2), np.float32))
    the_map.add_keyframe(
        4, _straight(4), np.array([2, 3, 4], np.int64), np.ones((3, 2), np.float32)
    )
    the_map.keyframes[1].inlier[0] = False  # id 2 in keyframe 1 was an outlier
    position, ids, pixels = the_map.observations(the_map.keyframes, np.array([2, 3], np.int64))
    assert position.tolist() == [0, 0, 1] and ids.tolist() == [2, 3, 3]
    assert pixels.shape == (3, 2)


def test_a_keyframe_whose_step_is_an_outlier_releases_the_anchor() -> None:
    """A degenerate keyframe must not anchor the adjustment that rescales the map to it.

    house video: the associated landmarks' median depth runs 9 -> 324 over 500 frames while the
    path stays smooth, because a degenerate keyframe was held as the hard anchor and the
    window adjustment conformed the map to it.  A keyframe whose step
    is an outlier against the segment's own keyframe steps is left free for its solve; a
    normal one keeps the anchor.
    """
    from sightline.camera import Camera

    the_map = Map()
    for frame in range(0, 100, 10):  # nine keyframes on a steady 1-unit-per-keyframe walk
        _keyframe(the_map, _pose(frame, np.array([1.0 * frame, 0.0, 0.0])))
    camera = Camera(fx=500.0, fy=500.0, cx=320.0, cy=180.0, width=640, height=360)
    # A normal next keyframe: 1 unit on, like every step before it.
    _keyframe(the_map, _pose(100, np.array([100.0, 0.0, 0.0])))
    the_map.adjust(camera, 0.5, window=4, fixed=2, iterations=2)
    assert not the_map.last_release_newest
    # A degenerate one: 200 units in one interval, 20x the median step (the bound is ~6x).
    the_map.add_keyframe(
        140,
        _pose(140, np.array([300.0, 0.0, 0.0])),
        np.arange(5),
        np.zeros((5, 2), np.float32),
    )
    the_map.record(140, _pose(140, np.array([300.0, 0.0, 0.0])))
    the_map.adjust(camera, 0.5, window=4, fixed=2, iterations=2)
    assert the_map.last_release_newest
