"""Spatial contract: rigid transforms, pinhole algebra, motion helpers and the noise model."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from sightline import noise
from sightline.camera import Camera
from sightline.motion import (
    flow_statistics,
    predict_constant_velocity,
    relative_motion,
    rotation_from_vector,
    rotation_warp,
)
from sightline.rigid import LOCAL_FRAME_ID, Rigid, rotation_angle_deg, se3_exp, se3_log, so3_log

CAM = Camera(fx=500.0, fy=500.0, cx=319.5, cy=239.5, width=640, height=480)


def test_composition_requires_matching_inner_frames() -> None:
    t_ab = Rigid(
        source=2, target=1, R=rotation_from_vector([0.1, 0.0, 0.0]), t=np.array([1.0, 0.0, 0.0])
    )
    t_bc = Rigid(source=3, target=2, R=np.eye(3), t=np.array([0.0, 2.0, 0.0]))
    t_ac = t_ab.compose(t_bc)
    assert (t_ac.source, t_ac.target) == (3, 1)
    x = np.array([0.3, -0.2, 4.0])
    np.testing.assert_allclose(t_ac.apply(x), t_ab.apply(t_bc.apply(x)))
    np.testing.assert_allclose(t_ac.inverse().apply(t_ac.apply(x)), x, atol=1e-12)
    with pytest.raises(ValueError):
        t_bc.compose(t_ab)  # wrong order: inner identifiers differ
    with pytest.raises(ValueError):
        Rigid(source=0, target=0, R=np.eye(3), t=np.array([1.0, 0.0, 0.0]))  # self-map
    with pytest.raises(ValueError):
        Rigid(source=0, target=1, R=np.diag([1.0, 1.0, -1.0]), t=np.zeros(3))  # a reflection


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


def test_se3_log_and_exp_are_inverse_and_geodesic() -> None:
    """``exp(log(T)) == T``, and a fraction of the twist is that fraction of the turn.

    The final path moves a frame by a *fraction* of its keyframe's correction, so the
    fraction must be the SE(3) geodesic: 0 leaves the pose, 1 lands on the correction.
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
        twist = se3_log(rotation, translation)
        if scale > 1e-6:
            quarter_rotation, _ = se3_exp(0.25 * twist)
            np.testing.assert_allclose(
                rotation_angle_deg(quarter_rotation), 0.25 * np.degrees(angle), atol=1e-6
            )
    np.testing.assert_allclose(se3_exp(np.zeros(6))[0], np.eye(3))


def test_so3_log_is_exact_up_to_a_half_turn() -> None:
    rng = np.random.default_rng(5)
    for angle in (0.0, 1e-9, 0.5, 3.0, np.pi - 1e-7, np.pi):
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        phi = so3_log(rotation_from_vector(angle * axis)[None])[0]
        np.testing.assert_allclose(rotation_from_vector(phi), rotation_from_vector(angle * axis))
        assert float(np.linalg.norm(phi)) == pytest.approx(angle, abs=1e-7)


def test_projection_round_trip_and_worked_example() -> None:
    cam = Camera(fx=260.0, fy=260.0, cx=160.0, cy=120.0, width=320, height=240)
    x_c = cam.backproject([[160.0, 120.0]], [5.0])[0]
    np.testing.assert_allclose(x_c, [0.0, 0.0, 5.0])
    pose = Rigid(source=LOCAL_FRAME_ID, target=0, R=np.eye(3), t=np.array([-1.0, 0.0, 0.0]))
    x_l = pose.inverse().apply(x_c)
    np.testing.assert_allclose(x_l, [1.0, 0.0, 5.0])
    np.testing.assert_allclose(pose.origin_in_target(), [1.0, 0.0, 0.0])
    np.testing.assert_allclose(cam.project(pose.apply(x_l)), [[160.0, 120.0]])
    rng = np.random.default_rng(0)
    pixels = rng.uniform([0, 0], [320, 240], (50, 2))
    depths = rng.uniform(0.5, 30.0, 50)
    np.testing.assert_allclose(cam.project(cam.backproject(pixels, depths)), pixels, atol=1e-9)
    with pytest.raises(ValueError):
        cam.project([[0.0, 0.0, -1.0]])
    projected, valid = cam.project_safe(np.array([[0.0, 0.0, 2.0], [0.0, 0.0, -1.0]]))
    assert valid.tolist() == [True, False] and np.isnan(projected[1]).all()


def test_projection_is_scale_invariant() -> None:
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
            CAM.project(scaled.apply(s * points)), CAM.project(pose.apply(points)), atol=1e-9
        )


def test_linearize_matches_finite_differences() -> None:
    rng = np.random.default_rng(2)
    points = rng.uniform([-2, -1, 3], [2, 1, 9], (20, 3))
    pixels, jacobian = CAM.linearize(points, points[:, 2])
    np.testing.assert_allclose(pixels, CAM.project(points))
    h = 1e-6
    for k in range(3):
        step = np.zeros(3)
        step[k] = h
        numeric = (CAM.project(points + step) - CAM.project(points - step)) / (2 * h)
        np.testing.assert_allclose(jacobian[:, :, k], numeric, rtol=1e-6, atol=1e-6)


def test_rescaled_camera_keeps_pixel_centres() -> None:
    cam = Camera(fx=1000.0, fy=1000.0, cx=959.5, cy=539.5, width=1920, height=1080)
    half = cam.rescaled(0.5, 0.5)
    assert (half.width, half.height) == (960, 540)
    assert half.cx == pytest.approx(479.5) and half.cy == pytest.approx(269.5)
    assert half.fx == pytest.approx(500.0)


def test_camera_rejects_invalid_intrinsics() -> None:
    with pytest.raises(ValueError):
        Camera(fx=0.0, fy=500.0, cx=0.0, cy=0.0, width=10, height=10)
    with pytest.raises(ValueError):
        Camera(fx=500.0, fy=500.0, cx=float("nan"), cy=0.0, width=10, height=10)
    with pytest.raises(ValueError):
        Camera(fx=500.0, fy=500.0, cx=0.0, cy=0.0, width=0, height=10)


def test_constant_velocity_prediction_has_a_linear_centre_and_screw_rotation() -> None:
    a = Rigid(source=LOCAL_FRAME_ID, target=0, R=np.eye(3), t=np.zeros(3))
    step_r, step_t = rotation_from_vector([0.1, 0.25, -0.05]), np.array([0.3, -0.1, 1.0])

    def advance(p: Rigid, target: int) -> Rigid:
        return Rigid(source=p.target, target=target, R=step_r, t=step_t).compose(p)

    b = advance(a, 1)
    c3 = advance(advance(b, 2), 3)
    predicted = predict_constant_velocity(a, b, 3, 2.0)
    assert (predicted.source, predicted.target) == (LOCAL_FRAME_ID, 3)
    np.testing.assert_allclose(predicted.R, c3.R, atol=1e-12)
    # The centre moves linearly at the measured world velocity, not along the screw arc:
    # the screw's translation term grows with the rotation and is unbounded over a gap.
    np.testing.assert_allclose(
        predicted.origin_in_target(),
        b.origin_in_target() + 2.0 * (b.origin_in_target() - a.origin_in_target()),
        atol=1e-12,
    )
    distance, turn = relative_motion(a, b)
    assert distance == pytest.approx(float(np.linalg.norm(b.origin_in_target())))
    assert turn == pytest.approx(rotation_angle_deg(step_r))


def test_flow_statistics_separate_rotation_from_translation() -> None:
    rng = np.random.default_rng(6)
    points = rng.uniform([-4, -3, 4], [4, 3, 12], (300, 3))
    turn = rotation_from_vector([0.01, 0.04, -0.02])
    pixels_a = CAM.project(points)
    rotated = CAM.project(points @ turn.T)
    np.testing.assert_allclose(rotation_warp(CAM, pixels_a, turn), rotated, atol=1e-9)
    total, translational = flow_statistics(CAM, pixels_a, rotated, turn)
    assert total > 10.0 and translational < 1e-9
    moved = CAM.project(points @ turn.T + np.array([0.3, 0.0, 0.0]))
    total, translational = flow_statistics(CAM, pixels_a, moved, turn)
    assert translational > 5.0
    assert flow_statistics(CAM, np.empty((0, 2)), np.empty((0, 2)), turn) == (0.0, 0.0)


def test_gates_are_the_quantiles_of_the_noise_model() -> None:
    assert math.isclose(noise.CHI2_2DOF, 9.2103, abs_tol=1e-4)
    assert math.isclose(noise.CHI2_2DOF_REJECT, 13.8155, abs_tol=1e-4)
    assert math.isclose(noise.CHI2_1DOF, 6.6349, abs_tol=1e-4)
    rng = np.random.default_rng(0)
    sigma = 0.7
    residual = rng.normal(0.0, sigma, (200_000, 2))
    inside = np.linalg.norm(residual, axis=1) <= noise.reprojection_gate(sigma)
    assert float(np.mean(inside)) == pytest.approx(noise.CONFIDENCE, abs=2e-3)
    median = float(np.median(np.linalg.norm(residual, axis=1)))
    assert median / sigma == pytest.approx(noise.RAYLEIGH_MEDIAN, rel=0.01)
