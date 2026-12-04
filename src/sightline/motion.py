"""Rotations, rays, image flow and relative motion: what the other geometry modules share.

Poses are ``T_CL`` (local -> camera); pixels belong to the processed image; float64 throughout.
"""

from __future__ import annotations

import cv2
import numpy as np
import numpy.typing as npt

from .camera import Camera
from .rigid import Rigid, rotation_angle_deg

FloatArray = npt.NDArray[np.float64]


def as_pixels(value: npt.ArrayLike, name: str) -> FloatArray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError(f"{name} must have shape (N, 2), got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    return array


def rotation_from_vector(vector: npt.ArrayLike) -> FloatArray:
    rotation, _ = cv2.Rodrigues(np.asarray(vector, dtype=np.float64).reshape(3, 1))
    return np.asarray(rotation, dtype=np.float64)


def vector_from_rotation(rotation: npt.ArrayLike) -> FloatArray:
    vector, _ = cv2.Rodrigues(np.asarray(rotation, dtype=np.float64))
    return np.asarray(vector, dtype=np.float64).reshape(3)


def unit_bearings(camera: Camera, pixels: npt.ArrayLike) -> FloatArray:
    rays = camera.rays(pixels)
    return np.asarray(rays / np.linalg.norm(rays, axis=1, keepdims=True), np.float64)


def rotation_warp(camera: Camera, pixels: npt.ArrayLike, rotation_ba: npt.ArrayLike) -> FloatArray:
    """Pixels of view A mapped into view B under pure rotation ``R_BA`` (infinite homography)."""
    rays = camera.rays(pixels) @ np.asarray(rotation_ba, np.float64).T
    out = np.full((rays.shape[0], 2), np.nan)
    front = rays[:, 2] > 1e-12
    out[front, 0] = camera.fx * rays[front, 0] / rays[front, 2] + camera.cx
    out[front, 1] = camera.fy * rays[front, 1] / rays[front, 2] + camera.cy
    return out


def flow_statistics(
    camera: Camera, pixels_a: npt.ArrayLike, pixels_b: npt.ArrayLike, rotation_ba: npt.ArrayLike
) -> tuple[float, float]:
    """RMS total flow and RMS rotation-compensated flow from view A to view B [px]."""
    a = as_pixels(pixels_a, "pixels_a")
    b = as_pixels(pixels_b, "pixels_b")
    if a.shape[0] == 0:
        return 0.0, 0.0
    total = float(np.sqrt(np.mean(np.sum((b - a) ** 2, axis=1))))
    warped = rotation_warp(camera, a, rotation_ba)
    ok = np.all(np.isfinite(warped), axis=1)
    if not np.any(ok):
        return total, float("inf")
    translational = float(np.sqrt(np.mean(np.sum((b[ok] - warped[ok]) ** 2, axis=1))))
    return total, translational


HALF_NORMAL_MEDIAN = 0.6744897501960817  # median of |x| for x ~ N(0, 1)


def relative_motion(previous: Rigid, current: Rigid) -> tuple[float, float]:
    """Camera-centre distance (map units) and rotation angle (deg) between two T_CL."""
    if previous.source != current.source:
        raise ValueError("poses must share the local source frame")
    distance = float(np.linalg.norm(current.origin_in_target() - previous.origin_in_target()))
    return distance, rotation_angle_deg(current.R @ previous.R.T)


def predict_constant_velocity(
    older: Rigid, newer: Rigid, frame_id: int, frames_ahead: float
) -> Rigid:
    """Extrapolate ``T_CL`` with a linear camera centre and a repeated rotation increment.

    The centre moves at the world velocity measured between ``older`` and ``newer``; the
    rotation repeats the measured world-frame increment, and ``t`` is recomputed from the
    centre so the pose stays ``t = -R c``.  ``frames_ahead`` is in units of the
    older->newer interval.
    """
    delta = newer.compose(older.inverse())  # T_{new,old}
    phi = vector_from_rotation(delta.R)
    step_r = rotation_from_vector(frames_ahead * phi) @ newer.R
    # The camera centre moves at the measured world velocity, linearly in time.  The
    # SE(3) left-Jacobian form rotates the increment with the rotation and diverges as
    # ``frames_ahead * |phi|`` grows: extrapolating to the end of a loss produced bridge
    # baselines of 55, 783 and 42,930 map units on a test recording against a measured speed of
    # ~0.005 median depth per frame.  For the one-frame-ahead case the two agree to first
    # order; for a gap the linear centre is the only bounded extrapolation.
    centre_older = older.origin_in_target()
    centre_newer = newer.origin_in_target()
    centre = centre_newer + (centre_newer - centre_older) * frames_ahead
    return Rigid(
        source=older.source,
        target=frame_id,
        R=step_r,
        t=-step_r @ centre,
    )


__all__ = [
    "HALF_NORMAL_MEDIAN",
    "as_pixels",
    "flow_statistics",
    "predict_constant_velocity",
    "relative_motion",
    "rotation_from_vector",
    "rotation_warp",
    "unit_bearings",
    "vector_from_rotation",
]
