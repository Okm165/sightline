"""Calibrated pinhole camera algebra for rectified images.

Pixel coordinates use the image convention ``u`` right and ``v`` down.  Camera
coordinates use ``x`` right, ``y`` down and ``z`` forward.  A pixel ``(u, v)``
at optical-axis depth ``z`` corresponds to::

    X_C = z * K^-1 @ [u, v, 1]

Only the rectified pinhole model is implemented.  Fisheye, omnidirectional and
rolling-shutter camera models are intentionally outside this boundary.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


def _positive_finite(value: float, name: str) -> float:
    number = float(value)
    if not np.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be finite and positive, got {value!r}")
    return number


@dataclass(frozen=True, slots=True)
class Camera:
    """An immutable calibrated pinhole camera for a processed image."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    calibration_id: str = "camera"
    rectified: bool = True
    model: str = "pinhole"

    def __post_init__(self) -> None:
        object.__setattr__(self, "fx", _positive_finite(self.fx, "fx"))
        object.__setattr__(self, "fy", _positive_finite(self.fy, "fy"))
        if not np.isfinite(self.cx) or not np.isfinite(self.cy):
            raise ValueError("principal point must be finite")
        object.__setattr__(self, "cx", float(self.cx))
        object.__setattr__(self, "cy", float(self.cy))
        width = int(self.width)
        height = int(self.height)
        if width <= 0 or height <= 0:
            raise ValueError("image dimensions must be positive")
        object.__setattr__(self, "width", width)
        object.__setattr__(self, "height", height)
        if not isinstance(self.calibration_id, str) or not self.calibration_id:
            raise ValueError("calibration_id must be a non-empty string")
        if self.model != "pinhole":
            raise ValueError(f"unsupported camera model: {self.model!r}")
        if not self.rectified:
            raise ValueError("Camera describes a processed image and must be rectified")

    @property
    def K(self) -> FloatArray:
        matrix = np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        matrix.setflags(write=False)
        return matrix

    @property
    def image_shape(self) -> tuple[int, int]:
        return (self.height, self.width)

    def _pixel_array(self, pixels: npt.ArrayLike) -> FloatArray:
        array = np.asarray(pixels, dtype=np.float64)
        if array.shape == (2,):
            array = array.reshape(1, 2)
        if array.ndim != 2 or array.shape[1] != 2:
            raise ValueError(f"pixels must have shape (N, 2), got {array.shape}")
        if not np.all(np.isfinite(array)):
            raise ValueError("pixels must be finite")
        return array

    def project(self, points_C: npt.ArrayLike) -> FloatArray:
        """Project camera points with positive depth into pixels."""
        points = np.asarray(points_C, dtype=np.float64)
        if points.shape == (3,):
            points = points.reshape(1, 3)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(f"camera points must have shape (N, 3), got {points.shape}")
        if not np.all(np.isfinite(points)):
            raise ValueError("camera points must be finite")
        depth = points[:, 2]
        if np.any(depth <= 0.0):
            raise ValueError("camera points must have positive depth")
        x = points[:, 0] / depth
        y = points[:, 1] / depth
        return np.column_stack((self.fx * x + self.cx, self.fy * y + self.cy))

    def project_safe(self, points_C: npt.ArrayLike) -> tuple[FloatArray, npt.NDArray[np.bool_]]:
        """Project points, returning a validity mask instead of raising on depth."""
        points = np.asarray(points_C, dtype=np.float64)
        if points.ndim == 1:
            points = points.reshape(1, 3)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(f"camera points must have shape (N, 3), got {points.shape}")
        valid = np.all(np.isfinite(points), axis=1) & (points[:, 2] > 0.0)
        projected = np.full((points.shape[0], 2), np.nan, dtype=np.float64)
        if np.any(valid):
            depth = points[valid, 2]
            projected[valid, 0] = self.fx * points[valid, 0] / depth + self.cx
            projected[valid, 1] = self.fy * points[valid, 1] / depth + self.cy
        return projected, valid

    def linearize(self, points_C: FloatArray, depth: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Pixels (N, 2) and Jacobians d pixel / d X_C (N, 2, 3) of camera points (N, 3).

        ``depth`` is their z, made non-zero by the caller, who also decides what a point at or
        behind the camera means.
        """
        x, y = points_C[:, 0], points_C[:, 1]
        pixels = np.column_stack((self.fx * x / depth + self.cx, self.fy * y / depth + self.cy))
        jacobian = np.zeros((depth.size, 2, 3))
        jacobian[:, 0, 0] = self.fx / depth
        jacobian[:, 0, 2] = -self.fx * x / depth**2
        jacobian[:, 1, 1] = self.fy / depth
        jacobian[:, 1, 2] = -self.fy * y / depth**2
        return pixels, jacobian

    def rays(self, pixels: npt.ArrayLike) -> FloatArray:
        """Back-project pixels to camera rays with optical-axis depth equal to 1."""
        array = self._pixel_array(pixels)
        x = (array[:, 0] - self.cx) / self.fx
        y = (array[:, 1] - self.cy) / self.fy
        return np.column_stack((x, y, np.ones(array.shape[0], dtype=np.float64)))

    def backproject(self, pixels: npt.ArrayLike, depths: npt.ArrayLike) -> FloatArray:
        """Back-project pixels at optical-axis depths (in map units)."""
        array = self._pixel_array(pixels)
        depth_values = np.asarray(depths, dtype=np.float64)
        if depth_values.ndim == 0:
            depth_values = np.full(array.shape[0], float(depth_values), dtype=np.float64)
        if depth_values.shape != (array.shape[0],):
            raise ValueError(
                f"depths must have shape ({array.shape[0]},), got {depth_values.shape}"
            )
        if not np.all(np.isfinite(depth_values)) or np.any(depth_values <= 0.0):
            raise ValueError("depths must be finite and positive")
        return self.rays(array) * depth_values[:, None]

    def rescaled(self, sx: float, sy: float) -> Camera:
        """Return intrinsics for an image resized by ``sx`` and ``sy``."""
        width = round(self.width * _positive_finite(sx, "sx"))
        height = round(self.height * _positive_finite(sy, "sy"))
        # The realised scale is set by the integer output size; pixel centres sit at
        # integer coordinates, so u' = (u + 1/2) s - 1/2 (cv2.resize convention).
        scale_x = width / self.width
        scale_y = height / self.height
        return Camera(
            fx=self.fx * scale_x,
            fy=self.fy * scale_y,
            cx=(self.cx + 0.5) * scale_x - 0.5,
            cy=(self.cy + 0.5) * scale_y - 0.5,
            width=width,
            height=height,
            calibration_id=self.calibration_id,
            rectified=True,
            model=self.model,
        )


__all__ = ["Camera"]
