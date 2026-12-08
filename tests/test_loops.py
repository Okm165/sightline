"""Loop closure: a link's similarity from synthetic views, and the correction's bookkeeping."""

from __future__ import annotations

import cv2
import numpy as np

from sightline import loops
from sightline.camera import Camera
from sightline.map import Map
from sightline.posegraph import Sim3
from sightline.rigid import LOCAL_FRAME_ID, Rigid, so3_exp

CAMERA = Camera(fx=600.0, fy=600.0, cx=320.0, cy=240.0, width=640, height=480)


def _pose(frame: int, rotation: np.ndarray, centre: np.ndarray) -> Rigid:
    return Rigid(LOCAL_FRAME_ID, frame, rotation, -rotation @ centre)


def _view(index: int, pixels: np.ndarray, descriptors: np.ndarray, depth: np.ndarray) -> loops.View:
    return loops.View(index, pixels, descriptors, depth, np.full(len(depth), 0.01))


def test_a_link_recovers_rotation_translation_and_scale() -> None:
    """Two views of one cloud, the second mapped in a unit 0.6 as long: Z has that scale.

    This is what the house video's revisit measured (0.55-0.62 after 15 s): the same wall, mapped
    twice, in two different units.
    """
    rng = np.random.default_rng(4)
    cloud = np.column_stack(
        (rng.uniform(-2, 2, 400), rng.uniform(-1.5, 1.5, 400), rng.uniform(4, 9, 400))
    )
    rotation = so3_exp(np.array([[0.03, -0.12, 0.05]]))[0]
    shift = np.array([0.7, -0.1, 0.3])  # camera a -> camera b, in a's unit
    scale = 0.6
    in_a = cloud
    in_b = scale * (cloud @ rotation.T + shift)  # the same points in b's (shorter) unit
    pixels_a = np.column_stack(
        (600 * in_a[:, 0] / in_a[:, 2] + 320, 600 * in_a[:, 1] / in_a[:, 2] + 240)
    )
    pixels_b = np.column_stack(
        (600 * in_b[:, 0] / in_b[:, 2] + 320, 600 * in_b[:, 1] / in_b[:, 2] + 240)
    )
    pixels_a += rng.normal(scale=0.3, size=pixels_a.shape)
    pixels_b += rng.normal(scale=0.3, size=pixels_b.shape)
    descriptors = rng.uniform(0, 255, (400, 128)).astype(np.float32)
    # Half the points have a depth on each side, a quarter on both.
    depth_a = np.where(np.arange(400) % 2 == 0, in_a[:, 2], np.nan)
    depth_b = np.where(np.arange(400) % 4 < 2, in_b[:, 2] * rng.normal(1.0, 0.01, 400), np.nan)
    link = loops.measure(
        _view(0, pixels_a, descriptors, depth_a),
        _view(1, pixels_b, descriptors, depth_b),
        CAMERA,
        0.5,
        cv2.BFMatcher(cv2.NORM_L2),
    )
    assert link is not None and link.scale_pairs >= 50
    assert abs(float(link.Z.s) - scale) < 0.01
    turn = link.Z.R @ rotation.T
    assert np.degrees(np.arccos(np.clip((np.trace(turn) - 1) / 2, -1, 1))) < 0.2
    assert np.linalg.norm(link.Z.t - scale * shift) < 0.02
    # The information is that of a measurement: positive definite, scale included.
    assert np.all(np.linalg.eigvalsh(link.information) > 0)


def test_unrelated_views_give_no_link() -> None:
    rng = np.random.default_rng(5)

    def make() -> loops.View:
        return _view(
            0,
            rng.uniform(0, 480, (300, 2)),
            rng.uniform(0, 255, (300, 128)).astype(np.float32),
            rng.uniform(2, 8, 300),
        )

    assert loops.measure(make(), make(), CAMERA, 0.5, cv2.BFMatcher(cv2.NORM_L2)) is None


def _map_with_path() -> tuple[Map, np.ndarray]:
    """Three keyframes on a line, landmarks ahead, one tracked frame after each keyframe."""
    rng = np.random.default_rng(6)
    the_map = Map()
    points = np.column_stack(
        (rng.uniform(-2, 4, 60), rng.uniform(-1, 1, 60), rng.uniform(5, 9, 60))
    )
    ids = np.arange(60, dtype=np.int64)
    for k in range(3):
        pose = _pose(10 * k, np.eye(3), np.array([0.5 * k, 0.0, 0.0]))
        pixels, _front = CAMERA.project_safe(pose.apply(points))
        the_map.add_keyframe(10 * k, pose, ids, pixels.astype(np.float32))
        the_map.record(10 * k, pose)
        if k == 0:
            the_map.landmarks.insert(ids, points, np.tile(0.01 * np.eye(3), (60, 1, 1)), 0, 0)
        tracked = _pose(10 * k + 5, np.eye(3), np.array([0.5 * k + 0.25, 0.0, 0.0]))
        the_map.record(10 * k + 5, tracked, np.eye(6))
    return the_map, points


def test_a_uniform_similarity_keeps_every_projection_and_the_path() -> None:
    """Nodes that are one similarity of the old ones change the gauge, not the geometry."""
    the_map, _points = _map_with_path()
    keyframes = list(the_map.keyframes)
    before = [CAMERA.project_safe(kf.pose.apply(the_map.landmarks.means))[0] for kf in keyframes]
    path_before = the_map.final_path()
    centres_before = np.array([path_before[f].origin_in_target() for f in sorted(path_before)])
    s = 1.7
    world = Sim3(
        so3_exp(np.array([[0.2, -0.1, 0.4]]))[0], np.array([1.0, -2.0, 0.5]), np.asarray(s)
    )
    old = Sim3.rigid(
        np.stack([kf.pose.R for kf in keyframes]), np.stack([kf.pose.t for kf in keyframes])
    )
    # new node = old pose o world^-1: the corrected world is the old one moved by ``world``.
    inverse = world.inverse()
    nodes = Sim3(
        old.R @ inverse.R,
        np.einsum("nij,j->ni", old.R, inverse.t) + old.t,
        np.full(len(keyframes), float(inverse.s)),
    )
    loops.apply(the_map, keyframes, nodes)
    for kf, expected in zip(keyframes, before, strict=True):
        projected, front = CAMERA.project_safe(kf.pose.apply(the_map.landmarks.means))
        assert np.all(front) and np.allclose(projected, expected, atol=1e-6)
    path_after = the_map.final_path()
    centres_after = np.array([path_after[f].origin_in_target() for f in sorted(path_after)])
    assert np.allclose(centres_after, world.act(centres_before), atol=1e-9)
    # A frame's pose information stays a valid (positive semi-definite) matrix.
    for information in the_map.path.information:
        if information is not None:
            assert np.all(np.linalg.eigvalsh(np.asarray(information, np.float64)) > -1e-6)
