"""Front end and dense measurements on images with a known answer."""

from __future__ import annotations

from typing import cast

import cv2
import numpy as np
import pytest
from scipy.spatial import cKDTree

from sightline import dense, tracks
from sightline.camera import Camera
from sightline.frames import Config
from sightline.rigid import LOCAL_FRAME_ID, Rigid


def _texture(shape: tuple[int, int], seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = cv2.GaussianBlur(rng.random(shape), (0, 0), 2.0)
    base = (base - base.min()) / (base.max() - base.min())
    return (30 + 200 * base).astype(np.uint8)


def test_structure_eigenvalue_matches_its_definition() -> None:
    image = _texture((120, 160))
    window = 9
    f = image.astype(np.float32) / 255.0
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3, scale=1 / 8)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3, scale=1 / 8)
    a, b, c = (
        cv2.boxFilter(v, -1, (window, window), normalize=False) for v in (gx * gx, gx * gy, gy * gy)
    )
    reference = 0.5 * (a + c) - np.sqrt(0.25 * (a - c) ** 2 + b * b)
    np.testing.assert_allclose(
        tracks.structure_min_eigenvalue(image, window)[10:-10, 10:-10],
        reference[10:-10, 10:-10],
        rtol=1e-3,
        atol=1e-7,
    )


def test_detection_respects_minimum_distance_even_on_plateaus() -> None:
    board = np.kron((np.indices((12, 16)).sum(axis=0) % 2) * 200 + 25, np.ones((40, 40))).astype(
        np.uint8
    )
    cam = Camera(fx=500, fy=500, cx=319.5, cy=239.5, width=640, height=480)
    config = Config(
        max_features=600, grid_cols=8, grid_rows=6, feature_min_distance_px=12.0, lk_window_px=21
    )
    points = tracks.detect(board, cam, config, 2.0 / 255.0)
    assert points.shape[0] > 50
    assert cKDTree(points).query_pairs(12.0 - 1e-6).__len__() == 0


def test_template_realignment_recovers_the_shift_from_a_drifted_seed() -> None:
    """The keyframe-template pass corrects a seed that has drifted, and its own round trip
    rejects points it cannot confirm (the pipeline's defence against repeated structure)."""
    image = _texture((480, 640), seed=2)
    shifted = np.roll(image, (4, -6), axis=(0, 1))  # content moves (-6, +4) px
    cam = Camera(fx=500, fy=500, cx=319.5, cy=239.5, width=640, height=480)
    config = Config(lk_window_px=21, lk_levels=3)
    pts = tracks.detect(image, cam, config, 2.0 / 255.0)
    inner = (pts[:, 0] > 40) & (pts[:, 0] < 600) & (pts[:, 1] > 40) & (pts[:, 1] < 440)
    seed = pts + np.array([1.5, 1.0], np.float32)  # a chained estimate, not the answer
    aligned, ok = tracks.align_to_reference(image, shifted, pts, seed, cam, config)
    good = ok & inner
    assert good.mean() > 0.6 * inner.mean()
    np.testing.assert_allclose(
        aligned[good] - pts[good], np.tile([-6.0, 4.0], (int(good.sum()), 1)), atol=0.1
    )
    with pytest.raises(ValueError):
        tracks.align_to_reference(image, shifted, pts, seed[:-1], cam, config)


def test_loop_keypoints_are_where_the_feature_is_on_every_pyramid_level() -> None:
    """A feature at ``x`` reappears at ``W - 1 - x`` in the mirrored image, whatever its level.

    OpenCV's own report misses that by up to two pixels on the coarse levels (a level is
    resized with pixel centres aligned; the report scales its corner-based coordinate).
    """
    from sightline.loop import extract_features

    rng = np.random.default_rng(3)
    blurred = cv2.GaussianBlur(rng.random((480, 640)), (0, 0), 2.5)
    image = (255 * (blurred - blurred.min()) / np.ptp(blurred)).astype(np.uint8)
    width = image.shape[1]
    here = extract_features(image, Config()).keypoints
    mirrored = extract_features(np.ascontiguousarray(image[:, ::-1]), Config()).keypoints
    back = np.column_stack((width - 1.0 - mirrored[:, 0], mirrored[:, 1]))
    gap = np.linalg.norm(here[:, None, :] - back[None, :, :], axis=2)
    nearest = gap.argmin(axis=1)
    paired = gap[np.arange(len(here)), nearest] < 2.5
    assert paired.sum() > 300
    miss = here[paired, 0] - back[nearest[paired], 0]
    assert np.percentile(np.abs(miss), 90) < 0.01


def test_config_rejects_values_that_break_its_invariants() -> None:
    with pytest.raises(ValueError):
        Config(lk_window_px=8)  # even window has no centre pixel
    with pytest.raises(ValueError):
        Config(max_features=4)  # below the eight a two-view bootstrap needs
    with pytest.raises(ValueError):
        Config(occupancy_batch_correlation=1.0)  # undiscounted batches carry no limit
    with pytest.raises(ValueError):
        Config(chi2_2dof_reject=4.0, chi2_2dof=9.0)  # removal below inlier quantile
    with pytest.raises(TypeError):
        Config(lk_levels=cast(int, 2.0))  # integer fields are not silently truncated
    with pytest.raises(TypeError):
        Config(close_loops=cast(bool, "false"))  # a truthy string must not pass as a bool
    with pytest.raises(TypeError):
        Config(pixel_sigma_px=cast(float, True))  # nor a bool as a number


def test_config_pickles_by_field_name() -> None:
    """A dump survives fields being added or removed (slots dataclasses pickle by position)."""
    import pickle

    from sightline.frames import _config_from_fields

    config = Config(pixel_sigma_px=0.7, seed=3)
    assert pickle.loads(pickle.dumps(config)) == config
    fields = {name: getattr(config, name) for name in Config.__dataclass_fields__}
    del fields["lk_levels"]  # a field the dump's code did not have yet
    fields["retired_parameter"] = 0.85  # one this code no longer has
    restored = _config_from_fields(fields)
    assert restored.pixel_sigma_px == 0.7 and restored.lk_levels == Config().lk_levels


def test_blank_image_has_no_features() -> None:
    cam = Camera(fx=500, fy=500, cx=319.5, cy=239.5, width=640, height=480)
    assert tracks.detect(
        np.full((480, 640), 128, np.uint8), cam, Config(lk_window_px=21), 2.0 / 255.0
    ).shape == (0, 2)


def test_tracking_recovers_a_known_shift_and_flags_lost_points() -> None:
    image = _texture((480, 640), seed=1)
    shifted = np.roll(image, (3, 7), axis=(0, 1))
    cam = Camera(fx=500, fy=500, cx=319.5, cy=239.5, width=640, height=480)
    config = Config(lk_window_px=21, lk_levels=3)
    pts = tracks.detect(image, cam, config, 2.0 / 255.0)
    result = tracks.track(image, shifted, pts, cam, config)
    inner = (pts[:, 0] > 40) & (pts[:, 0] < 600) & (pts[:, 1] > 40) & (pts[:, 1] < 440)
    good = result.valid & inner
    assert good.mean() > 0.6 * inner.mean()
    np.testing.assert_allclose(
        result.points[good] - pts[good], np.tile([7.0, 3.0], (int(good.sum()), 1)), atol=0.1
    )
    assert result.photometric_sigma > 0.0  # floored even for an exact shift


def test_dense_pairs_triangulate_a_known_depth_plane() -> None:
    """Independent known-depth scene: a textured fronto-parallel plane at depth 8, two cameras."""
    width, height, depth = 640, 480, 8.0
    cam = Camera(fx=500, fy=500, cx=319.5, cy=239.5, width=width, height=height)
    rng = np.random.default_rng(2)
    # ~2 pixels per texel (no aliasing) and structure at several scales, like real images, so
    # coarse-to-fine flow can find a 50 px displacement: 30 texels per world unit.
    layers = sum(
        cv2.GaussianBlur(rng.random((400, 400)), (0, 0), s) * s**0.5 for s in (1.0, 4.0, 16.0)
    )
    texture = (30 + 200 * (layers - layers.min()) / (layers.max() - layers.min())).astype(np.uint8)
    pose_a = Rigid(source=LOCAL_FRAME_ID, target=0, R=np.eye(3), t=np.zeros(3))
    pose_b = Rigid(
        source=LOCAL_FRAME_ID, target=1, R=np.eye(3), t=np.array([-0.8, 0.0, 0.0])
    )  # centre x = +0.8

    def render(pose: Rigid) -> np.ndarray:
        u, v = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
        rays = cam.rays(np.column_stack((u.ravel(), v.ravel())))
        x = pose.origin_in_target() + rays * depth  # R = I: ray hits the plane z = depth
        tx = ((x[:, 0] + 6.0) * 30.0).astype(np.float32).reshape(height, width)
        ty = ((x[:, 1] + 6.0) * 30.0).astype(np.float32).reshape(height, width)
        return cv2.remap(texture, tx, ty, cv2.INTER_LINEAR)

    config = Config(dense_stride_px=4, pixel_sigma_px=0.5)
    pairs = dense.dense_pairs(render(pose_a), render(pose_b), 0, 1, cam, config, 1.5 / 255.0)
    samples = dense.triangulate_pairs(pairs, pose_a, pose_b, cam, config)
    assert samples.points.shape[0] > 0.5 * pairs.count > 1000
    np.testing.assert_allclose(np.median(samples.points[:, 2]), depth, rtol=0.005)
    assert np.percentile(np.abs(samples.points[:, 2] - depth), 90) < 0.1
    np.testing.assert_allclose(samples.origin, [0.8, 0.0, 0.0])


def test_dense_pairs_of_identical_images_give_no_depth() -> None:
    image = _texture((480, 640), seed=3)
    cam = Camera(fx=500, fy=500, cx=319.5, cy=239.5, width=640, height=480)
    pose = Rigid(source=LOCAL_FRAME_ID, target=0, R=np.eye(3), t=np.zeros(3))
    same = Rigid(source=LOCAL_FRAME_ID, target=1, R=np.eye(3), t=np.zeros(3))
    pairs = dense.dense_pairs(image, image, 0, 1, cam, Config(), 1.5 / 255.0)
    assert dense.triangulate_pairs(pairs, pose, same, cam, Config()).points.shape[0] == 0


def test_cross_view_agreement_separates_consistent_and_contradicting_views() -> None:
    """Independent samples in the same pixel cell agree or contradict by their range."""
    from sightline.dense import SurfaceSamples, cross_view_agreement

    cam = Camera(fx=500, fy=500, cx=319.5, cy=239.5, width=640, height=480)
    pose = Rigid(source=LOCAL_FRAME_ID, target=1, R=np.eye(3), t=np.zeros(3))
    pixels = np.array([[100.0, 100.0], [300.0, 200.0], [500.0, 400.0]])
    rays = cam.rays(pixels)
    points = rays * 10.0  # optical depth 10

    def samples(pts: np.ndarray, sigma: float, pixels: np.ndarray | None = None) -> SurfaceSamples:
        n = pts.shape[0]
        px = pixels if pixels is not None else np.zeros((n, 2))
        return SurfaceSamples(
            origin=np.zeros(3),
            points=pts,
            range_sigma=np.full(n, sigma),
            intensity=np.full(n, 0.5),
            pixels=px,
            candidates=n,
            rejected_geometry=0,
            rejected_uncertainty=0,
        )

    mine = samples(points, 0.1)
    # view 1: same surface for sample 0, 20 sigma off for sample 1, nothing near sample 2
    other = samples(np.vstack((rays[0] * 10.05, rays[1] * 12.9)), 0.1)
    result = cross_view_agreement(mine, pose, [other], cam, 4.0, 6.635)
    assert result.agreeing.tolist() == [1, 0, 0]
    assert result.z.size == 2  # both comparisons were formed; one passed
    # a point one full cell away is not a comparison
    shifted = samples(cam.rays(pixels[:1] + np.array([[4.0, 0.0]])) * 10.0, 0.1)
    assert cross_view_agreement(mine, pose, [shifted], cam, 4.0, 6.635).z.size == 0
    assert cross_view_agreement(mine, pose, [], cam, 4.0, 6.635).z.size == 0


def test_fuse_views_rejects_contradictions_and_keeps_the_smaller_sigma() -> None:
    """Two partners of one keyframe: agreeing pixels fuse, contradicting pixels drop."""
    from sightline.dense import SurfaceSamples, fuse_views

    def view(depths: np.ndarray, sigma: float, pixels: np.ndarray) -> SurfaceSamples:
        rays = np.column_stack((np.zeros(depths.size), np.zeros(depths.size), np.ones(depths.size)))
        points = rays * depths[:, None]
        return SurfaceSamples(
            origin=np.zeros(3),
            points=points,
            range_sigma=np.full(depths.size, sigma),
            intensity=np.full(depths.size, 0.5),
            pixels=pixels,
            candidates=10,
            rejected_geometry=0,
            rejected_uncertainty=0,
        )

    pixels = np.array([[10.0, 10.0], [20.0, 20.0], [30.0, 30.0], [40.0, 40.0]])
    primary = view(np.array([10.0, 10.0, 10.0, 10.0]), 0.10, pixels)
    # pixel 0 agrees within 1 sigma; pixel 1 is 100 sigma away and is dropped; pixel 2
    # is only in the primary; pixel 3 only in the secondary and is appended.
    secondary = view(
        np.array([10.05, 11.0, 99.0]), 0.10, np.array([[10.0, 10.0], [20.0, 20.0], [50.0, 50.0]])
    )
    fused = fuse_views([primary, secondary], chi2_1dof=6.635)

    np.testing.assert_allclose(fused.pixels[:, 0], [10.0, 30.0, 40.0, 50.0])
    np.testing.assert_allclose(fused.range_sigma, 0.10)
    # agreeing samples are averaged in inverse variance, never more confident than one view
    assert 10.0 < fused.points[0, 2] < 10.05
    np.testing.assert_allclose(fused.points[1:, 2], [10.0, 10.0, 99.0])
    assert fused.rejected_uncertainty == 1
    assert fuse_views([primary], 6.635) is primary


def test_live_tracks_stay_parallel_and_ordered() -> None:
    """Every edit keeps the four arrays aligned and sorted by ID; a new track has no template."""
    from sightline.tracks import LiveTracks

    live = LiveTracks()
    first = live.new_ids(3)
    live.add(first, [[10.0, 1.0], [20.0, 2.0], [30.0, 3.0]], np.zeros((3, 2)))
    live.template_px = live.points.astype(np.float64)
    late = np.array([7, 5], np.int64)
    live.add(late, [[70.0, 7.0], [50.0, 5.0]], [[1.0, 0.0], [0.0, 1.0]])
    assert live.ids.tolist() == [0, 1, 2, 5, 7] and len(live) == 5
    assert live.points[:, 0].tolist() == [10.0, 20.0, 30.0, 50.0, 70.0]
    assert np.isnan(live.template_px[3:]).all() and np.isfinite(live.template_px[:3]).all()
    assert live.new_ids(1).tolist() == [3]  # an ID is never issued twice

    measured = live.points + np.float32(2.0)
    live.moved(measured, np.array([True, False, True, True, False]))
    assert live.ids.tolist() == [0, 2, 5]
    assert np.all(live.velocity == 2.0) and live.points[:, 0].tolist() == [12.0, 32.0, 52.0]
    assert live.template_px[:2, 0].tolist() == [10.0, 30.0]

    live.end(np.array([2, 9], np.int64))
    assert live.ids.tolist() == [0, 5]
    assert live.points.shape == live.velocity.shape == live.template_px.shape == (2, 2)
