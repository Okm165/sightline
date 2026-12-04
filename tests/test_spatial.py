"""Spatial contract: rigid transforms, pinhole algebra, voxel addressing."""

from __future__ import annotations

import numpy as np
import pytest

from sightline.camera import Camera
from sightline.frames import VoxelMap, pack_voxel_keys, unpack_voxel_keys
from sightline.motion import predict_constant_velocity, rotation_from_vector
from sightline.occupancy import voxel_keys
from sightline.rigid import LOCAL_FRAME_ID, Rigid


def test_composition_requires_matching_inner_frames() -> None:
    t_ab = Rigid(
        source=2, target=1, R=rotation_from_vector([0.1, 0.0, 0.0]), t=np.array([1.0, 0.0, 0.0])
    )
    t_bc = Rigid(source=3, target=2, R=np.eye(3), t=np.array([0.0, 2.0, 0.0]))
    t_ac = t_ab.compose(t_bc)
    assert (t_ac.source, t_ac.target) == (3, 1)
    x = np.array([0.3, -0.2, 4.0])
    np.testing.assert_allclose(t_ac.apply(x), t_ab.apply(t_bc.apply(x)))
    with pytest.raises(ValueError):
        t_bc.compose(t_ab)  # wrong order: inner identifiers differ


def test_identity_snap_holds_far_from_the_origin_and_rotations_are_projected() -> None:
    """``T.compose(T.inverse())`` is the identity whatever the gauge.

    Regression: a rotation accepted within the 1e-7 orthonormality tolerance was stored
    unprojected, so ``(I - R R^T) t`` was ~1e-7 |t| - 6e-4 at |t| = 5719, a run's real
    gauge - against an absolute 1e-9 snap tolerance, and the composition raised.
    """
    rng = np.random.default_rng(4)
    for _ in range(20):
        rotation = rotation_from_vector(rng.normal(0.0, 1.0, 3))
        rotation = rotation + rng.uniform(-3e-8, 3e-8, (3, 3))  # inside the tolerance
        pose = Rigid(source=LOCAL_FRAME_ID, target=9, R=rotation, t=rng.normal(0.0, 1e4, 3))
        np.testing.assert_allclose(pose.R @ pose.R.T, np.eye(3), atol=1e-14)
        assert np.linalg.det(pose.R) == pytest.approx(1.0, abs=1e-14)
        identity = pose.compose(pose.inverse())
        assert identity.source == identity.target == 9
        np.testing.assert_array_equal(identity.t, np.zeros(3))
    # A genuine self-map that is not the identity is still refused.
    pose = Rigid(source=LOCAL_FRAME_ID, target=9, R=np.eye(3), t=np.array([1e4, 0.0, 0.0]))
    shifted = Rigid(source=9, target=LOCAL_FRAME_ID, R=np.eye(3), t=np.array([-1e4 + 1.0, 0, 0]))
    with pytest.raises(ValueError):
        pose.compose(shifted)


def test_projection_round_trip_and_worked_example() -> None:
    cam = Camera(fx=260.0, fy=260.0, cx=160.0, cy=120.0, width=320, height=240)
    x_c = cam.backproject([[160.0, 120.0]], [5.0])[0]
    np.testing.assert_allclose(x_c, [0.0, 0.0, 5.0])
    pose = Rigid(source=LOCAL_FRAME_ID, target=0, R=np.eye(3), t=np.array([-1.0, 0.0, 0.0]))
    x_l = pose.inverse().apply(x_c)
    np.testing.assert_allclose(x_l, [1.0, 0.0, 5.0])
    keys, inside = voxel_keys(x_l[None], 0.5)
    assert inside[0]
    np.testing.assert_array_equal(unpack_voxel_keys(keys)[0], [2, 0, 10])
    np.testing.assert_allclose(
        cam.project(pose.apply(x_l)), [[160.0, 120.0]]
    )  # original landmark: exact
    rng = np.random.default_rng(0)
    pixels = rng.uniform([0, 0], [320, 240], (50, 2))
    depths = rng.uniform(0.5, 30.0, 50)
    np.testing.assert_allclose(cam.project(cam.backproject(pixels, depths)), pixels, atol=1e-9)


def test_projection_is_scale_invariant() -> None:
    cam = Camera(fx=500.0, fy=500.0, cx=320.0, cy=240.0, width=640, height=480)
    rng = np.random.default_rng(1)
    points = rng.uniform([-3, -2, 4], [3, 2, 12], (40, 3))
    pose = Rigid(
        source=LOCAL_FRAME_ID,
        target=0,
        R=rotation_from_vector([0.05, 0.1, -0.02]),
        t=np.array([0.3, 0.1, -0.2]),
    )
    for s in (0.01, 3.0, 250.0):
        scaled = Rigid(source=LOCAL_FRAME_ID, target=0, R=pose.R, t=s * pose.t)
        np.testing.assert_allclose(
            cam.project(scaled.apply(s * points)), cam.project(pose.apply(points)), atol=1e-9
        )


def test_rescaled_camera_keeps_pixel_centres() -> None:
    cam = Camera(fx=1000.0, fy=1000.0, cx=959.5, cy=539.5, width=1920, height=1080)
    half = cam.rescaled(0.5, 0.5)
    assert (half.width, half.height) == (960, 540)
    assert half.cx == pytest.approx(479.5) and half.cy == pytest.approx(269.5)


def test_voxel_addressing_floors_negative_coordinates_and_rejects_out_of_range() -> None:
    keys, inside = voxel_keys(
        np.array([[-1e-12, 0.0, 0.0], [-0.5, 0.49, 0.51], [1e9, 0.0, 0.0]]), 0.5
    )
    assert inside.tolist() == [True, True, False]
    np.testing.assert_array_equal(unpack_voxel_keys(keys[:2]), [[-1, 0, 0], [-1, 0, 1]])
    rng = np.random.default_rng(2)
    ijk = rng.integers(-(1 << 20), 1 << 20, (1000, 3))
    np.testing.assert_array_equal(unpack_voxel_keys(pack_voxel_keys(ijk)), ijk)
    order = np.lexsort((ijk[:, 2], ijk[:, 1], ijk[:, 0]))
    assert np.all(
        np.diff(pack_voxel_keys(ijk[order])) >= 0
    )  # keys sort lexicographically by (i, j, k)
    vm = VoxelMap(
        resolution=0.5,
        keys=pack_voxel_keys([[2, 0, 10]]),
        distance=np.zeros(1, np.float32),
        weight=np.ones(1, np.float32),
        log_odds=np.zeros(1, np.float32),
        seen=np.ones(1, np.uint32),
        hits=np.zeros(1, np.uint32),
        free=np.zeros(1, np.uint32),
        intensity=np.full(1, np.nan, np.float32),
    )
    np.testing.assert_allclose(vm.centres(), [[1.25, 0.25, 5.25]])


def test_constant_velocity_prediction_has_a_linear_centre_and_screw_rotation() -> None:
    a = Rigid(source=LOCAL_FRAME_ID, target=0, R=np.eye(3), t=np.zeros(3))
    step_r, step_t = rotation_from_vector([0.1, 0.25, -0.05]), np.array([0.3, -0.1, 1.0])

    def advance(p: Rigid, target: int) -> Rigid:
        return Rigid(source=p.target, target=target, R=step_r, t=step_t).compose(p)

    b = advance(a, 1)
    c3 = advance(advance(b, 2), 3)
    predicted = predict_constant_velocity(a, b, 3, 2.0)
    np.testing.assert_allclose(predicted.R, c3.R, atol=1e-12)
    # The centre moves linearly at the measured world velocity, not along the screw arc:
    # the screw's translation term grows with the rotation and is unbounded over a gap.
    np.testing.assert_allclose(
        predicted.origin_in_target(),
        b.origin_in_target() + 2.0 * (b.origin_in_target() - a.origin_in_target()),
        atol=1e-12,
    )
