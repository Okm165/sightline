"""Estimator behaviour through the public step(Frame) -> Snapshot API."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from sightline import Estimator, Frame, Status, closure
from sightline.bench.demo import build_scene, demo_config
from sightline.bench.score import _similarity
from sightline.camera import Camera
from sightline.relocalize import relocalize
from sightline.rigid import Rigid


@pytest.fixture(scope="module")
def scene(tmp_path_factory: pytest.TempPathFactory) -> tuple[Camera, list[np.ndarray], np.ndarray]:
    camera, images, truth = build_scene(
        tmp_path_factory.mktemp("scene"), frames=40, width=640, height=480, seed=7
    )
    return camera, images, np.array(truth)


def test_repeated_or_out_of_order_frames_are_rejected(scene) -> None:  # type: ignore[no-untyped-def]
    camera, images, _ = scene
    est = Estimator(demo_config(False))
    est.step(Frame(frame_id=0, timestamp_s=0.0, image=images[0], camera=camera))
    with pytest.raises(ValueError):
        est.step(Frame(frame_id=0, timestamp_s=0.1, image=images[1], camera=camera))
    with pytest.raises(ValueError):
        est.step(Frame(frame_id=1, timestamp_s=0.0, image=images[1], camera=camera))
    other = Camera(fx=600, fy=600, cx=319.5, cy=239.5, width=640, height=480)
    with pytest.raises(ValueError):
        est.step(Frame(frame_id=2, timestamp_s=0.2, image=images[1], camera=other))


def test_frame_validates_image_shape_and_dtype(scene) -> None:  # type: ignore[no-untyped-def]
    camera, images, _ = scene
    with pytest.raises(ValueError):
        Frame(frame_id=0, timestamp_s=0.0, image=images[0][:100], camera=camera)
    with pytest.raises(ValueError):
        Frame(frame_id=0, timestamp_s=0.0, image=images[0].astype(np.float32), camera=camera)


def test_featureless_frames_return_no_pose_and_no_map(scene) -> None:  # type: ignore[no-untyped-def]
    camera, _, _ = scene
    est = Estimator(demo_config(False))
    for i in range(3):
        snap = est.step(
            Frame(
                frame_id=i,
                timestamp_s=i / 30,
                image=np.full((480, 640), 90, np.uint8),
                camera=camera,
            )
        )
        assert snap.status is Status.NO_FEATURES and snap.pose is None and snap.map.revision == 0


def test_textured_nonplanar_scene_tracks_and_failure_keeps_map_bytes(scene) -> None:  # type: ignore[no-untyped-def]
    camera, images, truth = scene
    est = Estimator(demo_config(False))
    snaps = [
        est.step(Frame(frame_id=i, timestamp_s=i / 30, image=img, camera=camera))
        for i, img in enumerate(images)
    ]
    accepted = np.array([s.accepted for s in snaps])
    # 6 of 40 frames are bootstrap accumulation (reference + parallax build-up); the
    # sigma measurement now happens at the successful bootstrap pair, which can shift
    # the bootstrap boundary by one frame, so the bound is inclusive.
    assert accepted.mean() >= 0.85
    first = next(s for s in snaps if s.accepted)
    assert first.map.keyframe_poses[0].R.tolist() == np.eye(3).tolist()  # L is the first camera
    np.testing.assert_allclose(first.map.keyframe_centres[0], 0.0)
    assert np.linalg.norm(first.map.keyframe_poses[1].t) == pytest.approx(
        1.0
    )  # first baseline = 1 map unit
    centres = np.array([s.pose.origin_in_target() for s in snaps if s.pose is not None])
    scale, rotation, translation = _similarity(centres, truth[accepted])
    rmse = float(
        np.sqrt(
            np.mean(
                np.sum((scale * centres @ rotation.T + translation - truth[accepted]) ** 2, axis=1)
            )
        )
    )
    path = float(np.sum(np.linalg.norm(np.diff(truth, axis=0), axis=1)))
    assert rmse < 0.03 * path
    last = snaps[-1].map
    assert last.revision > 1 and last.landmarks.count > 100 and last.occupancy.observed_count > 0

    before = {
        name: getattr(last.occupancy, name).tobytes()
        for name in ("keys", "log_odds", "seen", "hits")
    }
    blank = est.step(
        Frame(
            frame_id=len(images),
            timestamp_s=len(images) / 30,
            image=np.full((480, 640), 90, np.uint8),
            camera=camera,
        )
    )
    assert blank.status in (Status.REJECTED, Status.NO_FEATURES) and blank.pose is None
    assert blank.map is last and blank.map.revision == last.revision
    assert {name: getattr(blank.map.occupancy, name).tobytes() for name in before} == before


def test_published_arrays_are_read_only(scene) -> None:  # type: ignore[no-untyped-def]
    camera, images, _ = scene
    est = Estimator(demo_config(False))
    snap = None
    for i, img in enumerate(images[:12]):
        snap = est.step(Frame(frame_id=i, timestamp_s=i / 30, image=img, camera=camera))
    assert snap is not None and snap.map.revision > 0
    for array in (
        snap.map.landmarks.means,
        snap.map.occupancy.log_odds,
        snap.tracks.pixels if snap.tracks else None,
    ):
        if array is not None:
            with pytest.raises(ValueError):
                array[...] = 0


def test_duplicated_view_after_motion_does_not_fuse_map_evidence(scene) -> None:  # type: ignore[no-untyped-def]
    """A stale image (camera apparently jumped back) must not corrupt the map.

    The frame looks like a perfect match to the previous one, so every track is
    consistent - but the constant-velocity prediction says otherwise.  Whatever the
    estimator decides, the invariant is that the anomaly does not add map evidence
    and that tracking recovers on the next honest frame.
    """

    camera, images, _ = scene
    est = Estimator(demo_config(False))
    revision = 0
    for i in range(8):
        snap = est.step(Frame(frame_id=i, timestamp_s=i / 30, image=images[i], camera=camera))
        revision = snap.map.revision
    stale = images[7]
    snap = est.step(Frame(frame_id=8, timestamp_s=8 / 30, image=stale, camera=camera))
    assert snap.map.revision == revision, "anomaly must not commit map evidence"
    snap = est.step(Frame(frame_id=9, timestamp_s=9 / 30, image=images[8], camera=camera))
    assert snap.pose is not None, "tracking must recover after the anomaly"


def test_snapshot_carries_the_pose_update_of_every_tracked_landmark(scene) -> None:  # type: ignore[no-untyped-def]
    """Prior prediction and posterior reprojection per landmark track; the posterior fits better."""
    camera, images, _ = scene
    est = Estimator(demo_config(False))
    for i in range(20):
        snap = est.step(Frame(frame_id=i, timestamp_s=i / 30, image=images[i], camera=camera))
    view = snap.tracks
    assert snap.pose is not None and view is not None
    assert view.predicted is not None and view.reprojected is not None
    both = np.all(np.isfinite(view.predicted), axis=1) & np.all(
        np.isfinite(view.reprojected), axis=1
    )
    assert both.sum() > 50 and np.all(view.mapped[both])  # only landmark tracks carry one
    prior = np.linalg.norm(view.pixels[both] - view.predicted[both], axis=1)
    posterior = np.linalg.norm(view.pixels[both] - view.reprojected[both], axis=1)
    assert np.median(posterior) <= np.median(prior)
    diagnostics = dict(snap.diagnostics)
    np.testing.assert_allclose(diagnostics["prior_median_px"], np.median(prior), rtol=0.2)
    with pytest.raises(ValueError):
        view.predicted[...] = 0.0


def test_a_restarted_segment_is_measured_against_the_map_it_revisits(scene) -> None:  # type: ignore[no-untyped-def]
    """A segment 7x too small, turned and shifted is put back by its image links alone.

    The second half of a tracked map is moved into an arbitrary frame and unit, as a restart
    leaves it; every reprojection is unchanged by that, so only the links can tell.
    """
    from sightline.keyframes import Keyframe
    from sightline.motion import rotation_from_vector
    from sightline.revisits import Revisits

    camera, images, _ = scene
    est = Estimator(demo_config(False))
    for i in range(40):
        est.step(Frame(frame_id=i, timestamp_s=i / 30, image=images[i], camera=camera))
    trajectory, store = est._trajectory, est._landmarks
    half = len(trajectory.keyframes) // 2
    assert half >= 4
    before = {f: pose.origin_in_target() for f, pose in trajectory.final_path().items()}

    def labelled(index: int, keyframe: Keyframe) -> Keyframe:
        return dataclasses.replace(keyframe, segment=int(index >= half))

    trajectory.keyframes = [labelled(i, kf) for i, kf in enumerate(trajectory.keyframes)]
    trajectory.chain.clear()
    moved = (rotation_from_vector(np.array([0.2, 1.1, -0.4])), 1.0 / 7.0, np.array([5.0, 1.0, 2.0]))
    closure.apply_similarities(trajectory, store, {1: moved})
    revisits = Revisits()
    revisits.observe(trajectory, camera, est.config)
    transform = revisits.placement(trajectory, 1, frozenset({0}), {}, camera, est.config)
    assert transform is not None
    assert abs(np.log(transform[1] / 7.0)) < 0.05
    closure.apply_similarities(trajectory, store, {1: transform})
    after = {f: pose.origin_in_target() for f, pose in trajectory.final_path().items()}
    travel = np.linalg.norm(before[39] - before[min(before)])
    error = max(
        np.linalg.norm(after[kf.frame_id] - before[kf.frame_id]) for kf in trajectory.keyframes
    )
    assert error < 0.05 * travel


def test_a_short_loss_is_recovered_in_the_same_segment(scene) -> None:  # type: ignore[no-untyped-def]
    """A short loss is recovered from the images instead of starting a new segment.

    Blurred frames carry the tracks off; the landmarks stay in the map (an outlier match
    ends a track, never the point), so the first sharp frame finds them again and must
    reach the pose an uninterrupted run measures, in the same segment.
    """
    import cv2

    camera, images, _ = scene
    reference = Estimator(demo_config(False))
    uninterrupted: dict[int, Rigid | None] = {}
    for i in range(20):
        snapshot = reference.step(
            Frame(frame_id=i, timestamp_s=i / 30, image=images[i], camera=camera)
        )
        uninterrupted[i] = snapshot.pose

    est = Estimator(demo_config(False))
    for i in range(10):
        est.step(Frame(frame_id=i, timestamp_s=i / 30, image=images[i], camera=camera))
    revision = est.map_state.revision
    for j in range(4):  # blurred frames kill the tracks
        snapshot = est.step(
            Frame(
                frame_id=10 + j,
                timestamp_s=(10 + j) / 30,
                image=cv2.GaussianBlur(images[10 + j], (0, 0), 8.0),
                camera=camera,
            )
        )
        # No measurement: any pose is the motion prior's mean, and no evidence is fused.
        assert snapshot.pose is None or snapshot.provisional
        assert snapshot.map.revision == revision
    snapshot = est.step(Frame(frame_id=14, timestamp_s=14 / 30, image=images[14], camera=camera))
    assert snapshot.pose is not None and snapshot.status is Status.TRACKING
    assert set(est.map_state.keyframe_segments) == {0}, "the loss must not start a segment"
    expected = uninterrupted[14]
    assert expected is not None
    np.testing.assert_allclose(
        snapshot.pose.origin_in_target(), expected.origin_in_target(), atol=0.1
    )


def test_relocalisation_places_a_frame_against_the_maps_own_landmarks(scene) -> None:  # type: ignore[no-untyped-def]
    """A view that shares no track with the map is placed by PnP on its landmarks.

    Keyframes carry descriptors of the points they tracked; matching a frame's own ORB
    corners to them gives 2-D/3-D correspondences on existing landmarks, so the pose is in
    the map's coordinates and unit with no parallax requirement, and nothing is inserted.
    """
    camera, images, _ = scene
    est = Estimator(demo_config(False))
    poses: dict[int, Rigid | None] = {}
    for i in range(18):
        poses[i] = est.step(
            Frame(frame_id=i, timestamp_s=i / 30, image=images[i], camera=camera)
        ).pose
    # The state of a lost frame: its live tracks are new - none carries a landmark's id.
    est._live.ids = est._live.new_ids(est._live.ids.size)
    assert not np.any(est._landmarks.contains(est._live.ids))
    landmarks_before = len(est._landmarks)
    diagnostics: dict[str, float] = {}
    placement = relocalize(
        Frame(frame_id=18, timestamp_s=18 / 30, image=images[17], camera=camera),
        est._trajectory.keyframes,
        {},
        est._landmarks,
        est._live.ids,
        est._live.points,
        camera,
        est.config,
        diagnostics,
    )
    assert placement is not None, diagnostics
    assert len(est._landmarks) == landmarks_before, "relocalisation must not insert geometry"
    assert np.all(est._landmarks.contains(placement.ids))
    assert not np.any(est._landmarks.contains(placement.tracks))
    expected = poses[17]
    assert expected is not None
    np.testing.assert_allclose(
        placement.pose.origin_in_target(), expected.origin_in_target(), atol=0.05
    )


def test_final_path_is_derived_from_the_maps_final_keyframes(scene) -> None:  # type: ignore[no-untyped-def]
    """A frame's pose is its measured pose relative to a keyframe, at the keyframe's
    *current* pose.

    The window adjustment keeps correcting keyframe poses after the frames measured
    against them have been returned, so the pose returned at the time is stale by exactly
    that correction - which is what made the recorded trajectory step at keyframes (15 of
    15 largest steps on a test recording, each equal to the keyframe's own adjustment).
    ``final_path`` must therefore follow the map, not the history of the map.
    """
    camera, images, _ = scene
    est = Estimator(demo_config(False))
    snapshots = [
        est.step(Frame(frame_id=i, timestamp_s=i / 30, image=images[i], camera=camera))
        for i in range(20)
    ]
    online = {s.frame_id: s.pose for s in snapshots if s.pose is not None and not s.provisional}
    before = est.final_path()
    assert set(online) <= set(before)  # the bootstrap reference frame has no snapshot pose
    # A keyframe's own pose in the path is the pose the map holds, not the one it had when
    # the frame was processed.
    keyframes = {kf.frame_id: kf.pose for kf in est._trajectory.keyframes}
    assert keyframes
    for frame_id, pose in keyframes.items():
        np.testing.assert_allclose(
            before[frame_id].origin_in_target(), pose.origin_in_target(), atol=1e-9
        )
    # The correspondence is real: each frame carries the relative pose of the keyframe it
    # was measured against, so an adjustment of that keyframe moves those frames.  The
    # correction is spread over the interval (geodesic, both ends fixed), so frames nearer
    # the moved keyframe move more and the keyframe itself moves exactly the adjustment.
    newest = est._trajectory.keyframes[-1]
    anchor = newest.frame_id
    est._trajectory.keyframes[-1] = dataclasses.replace(
        newest,
        pose=Rigid.from_rotation_translation(
            rotation=newest.pose.R,
            translation=newest.pose.t + np.array([0.0, 0.0, 0.5]),
            source=newest.pose.source,
            target=newest.pose.target,
        ),
    )
    after = est.final_path()
    shift = {
        frame_id: float(
            np.linalg.norm(after[frame_id].origin_in_target() - pose.origin_in_target())
        )
        for frame_id, pose in before.items()
    }
    path, last = est._trajectory.path, len(est._trajectory.keyframes) - 1
    anchored = {frame_id for frame_id, index, _ in path if index == last}
    # Frames in the interval *before* the one that ends at the moved keyframe are untouched.
    earlier = {frame_id for frame_id, index, _ in path if index < last - 1}
    assert anchored and earlier
    assert shift[anchor] > 0.49
    assert max(shift[frame_id] for frame_id in earlier) < 1e-9
    assert min(shift[frame_id] for frame_id in anchored) > 1e-9


def test_loop_closure_spreads_a_measured_similarity_over_the_chain(scene) -> None:  # type: ignore[no-untyped-def]
    """A revisit that sees the chain's end 10 % off in scale is closed by a smooth ramp.

    Scale drift is a random walk of equal steps, so the maximum-likelihood correction is a
    ramp in log scale along the chain.  The pose graph closes the link, the gauge keyframe
    keeps its pose, and the recorded path follows: every frame takes its keyframe's new
    unit, so the path's steps change by the ramp and nowhere jump - the sawtooth a
    rescaled keyframe with unscaled frames would draw.
    """
    from sightline import posegraph
    from sightline.loop import LoopMeasurement

    camera, images, _ = scene
    est = Estimator(demo_config(False))
    for i in range(20):
        est.step(Frame(frame_id=i, timestamp_s=i / 30, image=images[i], camera=camera))
    count = len(est._trajectory.keyframes)
    assert count >= 3
    nodes = posegraph.Sim3.rigid(
        np.stack([kf.pose.R for kf in est._trajectory.keyframes]),
        np.stack([kf.pose.t for kf in est._trajectory.keyframes]),
    )
    # The truth the revisit sees: the same chain with its unit drifting 10 % in equal log
    # steps, S*_{k+1} = D_k Z_k S*_k (D_k the pure scale step, Z_k the measured motion).
    unit = 0.9 ** (np.arange(count) / (count - 1))
    truth = [nodes[np.array([0])]]
    for k in range(count - 1):
        motion = nodes[np.array([k + 1])] @ nodes[np.array([k])].inverse()
        step = posegraph.Sim3(np.eye(3)[None], np.zeros((1, 3)), np.array([unit[k + 1] / unit[k]]))
        truth.append(step @ motion @ truth[-1])
    Z = truth[-1] @ truth[0].inverse()
    measurement = LoopMeasurement(
        Z.R[0], Z.t[0], float(Z.s[0]), np.eye(7) * 1e6, np.ones(100, bool), 1.0
    )
    assert closure.contradicts(est._trajectory, [(0, count - 1, measurement)], 1.0)
    path_before = est.final_path()
    gauge = est._trajectory.keyframes[0].pose
    diagnostics: dict[str, float] = {}
    assert closure.close_loops(
        est._trajectory,
        est._landmarks,
        [(0, count - 1, measurement)],
        est._depths,
        camera,
        est.config,
        diagnostics,
    )
    assert diagnostics["loop_graph_log_scale_before"] == pytest.approx(-np.log(0.9), abs=1e-9)
    assert (
        diagnostics["loop_graph_log_scale_after"] < 0.1 * diagnostics["loop_graph_log_scale_before"]
    )
    # The same measurement in the keyframes' new units agrees with the corrected map.
    units = est._trajectory.units
    ends = [units[est._trajectory.keyframes[k].frame_id] for k in (0, -1)]
    loose = dataclasses.replace(measurement.in_units(*ends), information=np.eye(7) * 1e3)
    assert not closure.contradicts(est._trajectory, [(0, count - 1, loose)], 1.0)
    np.testing.assert_allclose(est._trajectory.keyframes[0].pose.R, gauge.R, atol=1e-12)
    np.testing.assert_allclose(est._trajectory.keyframes[0].pose.t, gauge.t, atol=1e-12)
    path_after = est.final_path()
    frames = sorted(set(path_before) & set(path_after))
    before = np.array([path_before[f].origin_in_target() for f in frames])
    after = np.array([path_after[f].origin_in_target() for f in frames])
    step_before = np.linalg.norm(np.diff(before, axis=0), axis=1)
    step_after = np.linalg.norm(np.diff(after, axis=0), axis=1)
    moving = step_before > 1e-3 * step_before.max()
    ratio = step_after[moving] / step_before[moving]
    # Steps grow by the inverse unit of their keyframe: from 1 to 1/0.9, one ramp step per
    # keyframe and no jump anywhere.
    ramp = -np.log(0.9) / (count - 1)
    assert ratio.min() > 0.995 and ratio.max() < 1.0 / 0.9 + 0.005
    assert np.max(np.abs(np.diff(np.log(ratio)))) < 1.2 * ramp


def test_prediction_cannot_swing_the_centre() -> None:
    """A pose is t = -R c: replacing R must recompute t, never keep t.

    Regression: the prediction replaced the rotation with the compounded measured one but
    kept ``t``, which rotated the camera centre around the local origin (on a test recording a 60
    degree pan moved the predicted camera tens of map units although the loss' two-view
    geometry measured 0.4 units of net travel).

    The travel is deliberately *not* clamped to a precision budget: freezing the centre
    instead of extrapolating it made the recorded path discontinuous by exactly the
    distance travelled (a 19.6 unit step at the end of the 780 frame blind stretch of
    a test recording).  The path is reconciled with its measured endpoints when the gap closes -
    see ``test_continuous_path_joins_its_measured_endpoints``.
    """
    from sightline.coast import Accepted, MotionModel
    from sightline.motion import rotation_from_vector
    from sightline.rigid import LOCAL_FRAME_ID

    centre_older = np.array([5.0, 1.0, 2.0])
    centre_newer = centre_older + np.array([0.05, 0.0, 0.0])
    identity = np.eye(3)
    step = rotation_from_vector([0.0, 0.0, 0.2])
    model = MotionModel(
        accepted=[
            Accepted(
                1, Rigid(source=LOCAL_FRAME_ID, target=1, R=identity, t=-identity @ centre_older)
            ),
            Accepted(
                2, Rigid(source=LOCAL_FRAME_ID, target=2, R=identity, t=-identity @ centre_newer)
            ),
        ],
        steps={frame: step for frame in range(2, 20)},
    )
    predicted = model.predict(20)
    assert predicted is not None
    # Linear travel over the 18-frame interval: 18 * 0.05 = 0.9 map units.
    np.testing.assert_allclose(
        predicted.origin_in_target(), centre_newer + np.array([0.9, 0.0, 0.0])
    )
    # The rotation is the measured compound, not one interval of constant velocity plus it.
    expected = np.linalg.matrix_power(step, 18)
    np.testing.assert_allclose(predicted.R, expected, atol=1e-12)


def test_continuous_path_joins_its_measured_endpoints() -> None:
    """An unobserved stretch gets one path: through both measured ends, joining smoothly.

    Regression: a provisional frame carried the motion model's mean, clamped to a
    per-frame precision budget.  Through the 780 frame blind stretch of a test recording the
    camera was frozen in space and then teleported 19.6 map units on re-acquisition - the
    visible cut in the recording, and a path whose total displacement was zero.
    """
    from sightline.bench.video import continuous_path
    from sightline.frames import MapState, Snapshot, Status
    from sightline.rigid import LOCAL_FRAME_ID

    shell = MapState.shell(1)

    def snapshot(frame_id: int, centre: np.ndarray, *, measured: bool) -> tuple[Snapshot, float]:
        identity = np.eye(3)
        pose = Rigid(source=LOCAL_FRAME_ID, target=frame_id, R=identity, t=-identity @ centre)
        status = Status.TRACKING if measured else Status.REJECTED
        return (
            Snapshot(
                frame_id=frame_id,
                timestamp_s=float(frame_id),
                status=status,
                pose=pose,
                map=shell,
                provisional=not measured,
            ),
            0.0,
        )

    measured = [np.array([0.1 * k, 0.0, 0.0]) for k in range(2)]
    rows = [snapshot(0, measured[0], measured=True), snapshot(1, measured[1], measured=True)]
    # The gap: 10 provisional frames frozen at the last measured centre (the old clamp).
    rows += [snapshot(2 + k, measured[1], measured=False) for k in range(10)]
    after = np.array([1.1, 0.0, 0.0])
    rows.append(snapshot(12, after, measured=True))

    patched, corrected = continuous_path(rows)
    assert len(corrected) == 10
    centres = np.array([snapshot_.pose.origin_in_target() for snapshot_, _ in patched])  # type: ignore[union-attr]
    steps = np.linalg.norm(np.diff(centres, axis=0), axis=1)
    # Position is continuous: every step is a normal frame's travel, not the gap's whole
    # displacement (1.0) delivered at the seam.
    assert steps.max() <= 0.15
    assert steps[0] <= 0.15 and steps[-2] <= 0.15
    # The stretch spans the displacement, monotonically, and both ends are untouched.
    np.testing.assert_allclose(centres[0], measured[0])
    np.testing.assert_allclose(centres[1], measured[1])
    np.testing.assert_allclose(centres[-1], after)
    assert np.all(np.diff(centres[:, 0]) > 0.0)
    # The stretch accounts for exactly the measured displacement (1.0), across 11 intervals.
    np.testing.assert_allclose(steps[1:].sum(), 1.0, atol=1e-9)
    assert all(
        dict(snapshot_.diagnostics)["path_interpolated"] == 1.0
        for snapshot_, _ in patched
        if snapshot_.provisional
    )
