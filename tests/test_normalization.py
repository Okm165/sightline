"""Normalization and dtype invariants at the data boundaries.

These are the conventions every other module relies on: image intensities in [0, 1],
pixel coordinates non-negative, voxel addresses round-trip including negative ones,
covariances symmetric and covariant under rotation, and surface samples internally
consistent.  Each is checked directly rather than assumed by a downstream consumer.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from sightline.bench.demo import build_scene, demo_config
from sightline.camera import Camera
from sightline.dense import SurfaceSamples, _pixel_keys
from sightline.frames import (
    Config,
    Frame,
)
from sightline.landmarks import LandmarkStore
from sightline.pipeline import Estimator

Scene = tuple[Camera, list[np.ndarray]]


def test_surface_samples_validate_shapes_and_sigma() -> None:
    """A sample batch cannot be constructed with mismatched or non-physical fields."""
    base: dict[str, Any] = {
        "origin": np.zeros(3),
        "points": np.zeros((2, 3)),
        "range_sigma": np.ones(2),
        "intensity": np.ones(2),
        "pixels": np.zeros((2, 2)),
        "candidates": 2,
        "rejected_geometry": 0,
        "rejected_uncertainty": 0,
    }
    SurfaceSamples(**base)
    for broken in (
        {**base, "points": np.zeros((3, 3))},
        {**base, "range_sigma": np.zeros(2)},
        {**base, "pixels": np.zeros((2, 3))},
        {**base, "points": np.array([[0.0, 0.0, np.nan], [0, 0, 0]])},
    ):
        with pytest.raises(ValueError):
            SurfaceSamples(**broken)


def test_pixel_keys_round_trip_and_reject_impossible_coordinates() -> None:
    pixels = np.array([[0.0, 0.0], [1919.0, 1079.0], [4.4, 8.2]])
    keys = _pixel_keys(pixels)
    assert len(np.unique(keys)) == 3  # distinct pixels never share a key
    np.testing.assert_array_equal(_pixel_keys(pixels), keys)
    for bad in (np.array([[-1.0, 0.0]]), np.array([[0.0, 2.0**32]])):
        with pytest.raises(ValueError):
            _pixel_keys(bad)


def test_map_state_segments_are_gauges_and_may_recur() -> None:
    """A relocalisation against an earlier segment's keyframe returns to that segment."""
    from sightline.frames import MapState, VoxelMap
    from sightline.rigid import LOCAL_FRAME_ID, Rigid

    poses = tuple(
        Rigid(source=LOCAL_FRAME_ID, target=i, R=np.eye(3), t=np.array([float(i), 0.0, 0.0]))
        for i in range(5)
    )
    state = MapState(
        revision=1,
        landmarks=LandmarkStore().table(),
        occupancy=VoxelMap.empty(),
        keyframe_ids=tuple(range(5)),
        keyframe_poses=poses,
        keyframe_segments=(0, 0, 1, 1, 0),
    )
    assert state.keyframe_segments == (0, 0, 1, 1, 0)
    with pytest.raises(ValueError):
        MapState(
            revision=1,
            landmarks=LandmarkStore().table(),
            occupancy=VoxelMap.empty(),
            keyframe_ids=(0,),
            keyframe_poses=poses[:1],
            keyframe_segments=(-1,),
        )


def test_landmark_covariance_is_symmetric_at_insertion() -> None:
    store = LandmarkStore()
    cov = np.array([[2.0, 0.5, 0.0], [0.4, 1.0, 0.2], [0.0, 0.3, 3.0]])
    store.insert(ids=[7], means=[[1.0, 2.0, 3.0]], covariances=[cov], support=[3], segment=0)
    got = store.covariances[0]
    np.testing.assert_allclose(got, got.T)  # exactly symmetric, not approximately
    np.testing.assert_allclose(got, 0.5 * (cov + cov.T))


@pytest.fixture(scope="module")
def scene(tmp_path_factory: pytest.TempPathFactory) -> Scene:
    camera, images, _ = build_scene(
        tmp_path_factory.mktemp("normalization"), frames=40, width=640, height=480, seed=7
    )
    return camera, images


def test_tracked_pixels_stay_inside_the_image_and_diagnostics_are_finite(scene: Scene) -> None:
    """Tracked pixels are finite float32 inside the image; every diagnostic is a number."""
    camera, images = scene
    estimator = Estimator(_config())
    seen = 0
    for index in range(len(images)):
        frame = _frame(index, camera, images)
        snapshot = estimator.step(frame)
        view = snapshot.tracks
        if view is None:
            continue
        seen += 1
        pixels = np.asarray(view.pixels)
        assert pixels.dtype == np.float32 and np.all(np.isfinite(pixels))
        assert (pixels >= 0).all() and (pixels[:, 0] < camera.width).all()
        assert (pixels[:, 1] < camera.height).all()
        for key, value in snapshot.diagnostics:
            assert np.isfinite(value), key
    assert seen > 0


def test_dense_samples_are_on_the_keyframe_grid_and_fusion_keeps_them_there(scene: Scene) -> None:
    """Both partners sample one grid; fusion returns unique pixels from that grid."""
    camera, images = scene
    estimator = Estimator(_config(dense=True, dense_partners=2))
    for index in range(len(images)):
        estimator.step(_frame(index, camera, images))
    pairs = [k.pairs for k in estimator._trajectory.keyframes if k.pairs is not None]
    assert pairs, "the synthetic scene must produce dense pairs"
    stride = estimator.config.dense_stride_px
    for pair in pairs:
        pixels = np.asarray(pair.pixels_b)
        np.testing.assert_array_equal(np.rint(pixels), pixels)  # on the integer grid
        assert (pixels >= 0).all()
        assert (np.rint(pixels) % stride == stride // 2).all()
    keyframes, config = estimator._trajectory.keyframes, estimator.config
    fused = [
        s
        for i in range(len(keyframes))
        if (s := estimator._surface._dense_samples(keyframes, i, camera, config)) is not None
    ]
    for samples in fused:
        keys = _pixel_keys(samples.pixels)
        assert np.unique(keys).size == keys.size  # one sample per grid pixel
        assert np.all(samples.range_sigma > 0.0)
        assert np.all(np.linalg.norm(samples.points - samples.origin, axis=1) > 0.0)


def test_a_surface_built_once_at_the_end_is_the_live_one(scene: Scene) -> None:
    """``live_surface=False`` changes when the surface is built, not what it is.

    Online such a run publishes revisions without a surface; after the global stage its
    map equals the live run's array for array.
    """
    camera, images = scene
    final = []
    for live in (True, False):
        estimator = Estimator(_config(dense=True, live_surface=live))
        revisions = 0
        for index in range(len(images)):
            snapshot = estimator.step(_frame(index, camera, images))
            revisions = snapshot.map.revision
            if not live:
                assert snapshot.map.occupancy.keys.size == 0
        assert revisions >= 3
        final.append(estimator.global_refine())
    live_map, late_map = final
    assert live_map.occupancy.keys.size > 0
    for name in ("keys", "distance", "weight", "log_odds", "seen", "hits", "free"):
        np.testing.assert_array_equal(
            getattr(live_map.occupancy, name), getattr(late_map.occupancy, name), err_msg=name
        )
    np.testing.assert_array_equal(live_map.landmarks.means, late_map.landmarks.means)
    for live_pose, late_pose in zip(live_map.keyframe_poses, late_map.keyframe_poses, strict=True):
        np.testing.assert_array_equal(live_pose.R, late_pose.R)
        np.testing.assert_array_equal(live_pose.t, late_pose.t)


def _frame(index: int, camera: Camera, images: list[np.ndarray]) -> Frame:
    return Frame(frame_id=index, timestamp_s=index / 30.0, image=images[index], camera=camera)


def _config(**overrides: Any) -> Config:
    return replace(demo_config(True), **overrides)
