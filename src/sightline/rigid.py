"""Checked rigid transforms between named coordinate frames.

Convention
----------
``T_AB`` maps coordinates of frame ``B`` into frame ``A``::

    X_A = X_B @ R.T + t

The composition ``T_AB.compose(T_BC)`` is therefore ``T_AC`` and requires
``T_AB.target == T_BC.source``.  Camera poses are stored as ``T_CL`` (local
coordinates to camera coordinates); the camera centre in local coordinates is
``-R.T @ t``.

Frame identifiers are plain integers owned by the caller.  The local map frame
uses ``LOCAL_FRAME_ID``.  An identity mapping between two distinct identifiers
is valid; a mapping whose source and target identifiers are equal is forced to
be the identity so that accidental self-composition cannot hide a bug.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

LOCAL_FRAME_ID = -1

FloatArray = npt.NDArray[np.float64]


def _vector3(value: npt.ArrayLike, name: str) -> FloatArray:
    array = np.array(value, dtype=np.float64, copy=True)
    if array.shape != (3,):
        raise ValueError(f"{name} must have shape (3,), got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    return array


def _rotation(value: npt.ArrayLike) -> FloatArray:
    array = np.array(value, dtype=np.float64, copy=True)
    if array.shape != (3, 3):
        raise ValueError(f"R must have shape (3, 3), got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError("R must be finite")
    gram = array @ array.T
    if not np.allclose(gram, np.eye(3), atol=1e-7):
        raise ValueError("R is not orthonormal")
    determinant = float(np.linalg.det(array))
    if not np.isclose(determinant, 1.0, atol=1e-7):
        raise ValueError(f"R must have determinant +1, got {determinant:.9f}")
    return _nearest_rotation(array)


def _nearest_rotation(array: FloatArray) -> FloatArray:
    """The rotation closest to ``array`` in the Frobenius norm: ``U V^T`` of its SVD.

    The validation above accepts matrices up to 1e-7 from orthonormal - products of
    rotations accumulate that much round-off - but storing them as they are lets the
    error act on everything downstream: ``(I - R R^T) t`` is an absolute ``1e-7 |t|``,
    which at ``|t| = 5719`` was 6e-4 and failed the identity snap of ``compose``.  The
    orthogonal polar factor is the unique nearest orthogonal matrix, and within the
    tolerance its determinant is +1.  An exact rotation (the identity in particular, on
    which the equal-identifier invariant relies) is returned unchanged.
    """
    if np.array_equal(array, np.eye(3)):
        return array
    u, _, vt = np.linalg.svd(array)
    return np.asarray(u @ vt, np.float64)


def _read_only(array: FloatArray) -> FloatArray:
    array.setflags(write=False)
    return array


def rotation_angle_deg(rotation: FloatArray) -> float:
    """Return the rotation angle of a valid rotation matrix in degrees."""
    value = float((np.trace(rotation) - 1.0) * 0.5)
    return float(np.degrees(np.arccos(np.clip(value, -1.0, 1.0))))


@dataclass(frozen=True, slots=True)
class Rigid:
    """An immutable, validated rigid transform ``T_target_source``."""

    source: int
    target: int
    R: FloatArray
    t: FloatArray

    def __post_init__(self) -> None:
        source = int(self.source)
        target = int(self.target)
        if source < LOCAL_FRAME_ID or target < LOCAL_FRAME_ID:
            raise ValueError(f"frame identifiers must be >= {LOCAL_FRAME_ID}")
        rotation = _rotation(self.R)
        translation = _vector3(self.t, "t")
        identity = np.array_equal(rotation, np.eye(3)) and np.array_equal(translation, np.zeros(3))
        if source == target and not identity:
            raise ValueError("a transform with equal source and target must be the identity")
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "target", target)
        object.__setattr__(self, "R", _read_only(rotation))
        object.__setattr__(self, "t", _read_only(translation))

    # -- construction -------------------------------------------------
    @classmethod
    def identity(cls, frame_id: int) -> Rigid:
        """Return the identity transform on one identifier."""
        return cls(
            source=int(frame_id),
            target=int(frame_id),
            R=np.eye(3),
            t=np.zeros(3),
        )

    @classmethod
    def from_rotation_translation(
        cls,
        *,
        rotation: npt.ArrayLike,
        translation: npt.ArrayLike,
        source: int,
        target: int,
    ) -> Rigid:
        return cls(
            source=source,
            target=target,
            R=np.asarray(rotation, np.float64),
            t=np.asarray(translation, np.float64),
        )

    # -- operations ---------------------------------------------------
    def compose(self, other: Rigid) -> Rigid:
        """Compose ``self`` (T_AB) with ``other`` (T_BC) into T_AC."""
        if not isinstance(other, Rigid):
            raise TypeError("other must be a Rigid")
        if self.source != other.target:
            raise ValueError(
                f"cannot compose T_{self.target}{self.source} with "
                f"T_{other.target}{other.source}: inner identifiers differ"
            )
        rotation = self.R @ other.R
        translation = self.R @ other.t + self.t
        # T.compose(T.inverse()) produces the identity up to float error; snap it so the
        # equal-identifier invariant holds.  The rotation error is scale-free, but the
        # translation is ``(I - R R^T) t`` plus the rounding of ``R t``, both proportional to
        # the translations involved: the tolerance is relative to the gauge, not absolute.
        scale = max(1.0, float(np.linalg.norm(self.t)), float(np.linalg.norm(other.t)))
        near_identity = np.allclose(rotation, np.eye(3), atol=1e-9) and np.allclose(
            translation, 0.0, atol=1e-9 * scale
        )
        if other.source == self.target and near_identity:
            return Rigid.identity(self.target)
        return Rigid(
            source=other.source,
            target=self.target,
            R=rotation,
            t=translation,
        )

    def inverse(self) -> Rigid:
        """Return the inverse transform."""
        rotation = self.R.T
        translation = -(rotation @ self.t)
        return Rigid(
            source=self.target,
            target=self.source,
            R=rotation,
            t=translation,
        )

    def apply(self, points: npt.ArrayLike) -> FloatArray:
        """Map a point or row-oriented point batch from source to target."""
        array = np.asarray(points, dtype=np.float64)
        if array.ndim == 1:
            if array.shape != (3,):
                raise ValueError(f"a point must have shape (3,), got {array.shape}")
            if not np.all(np.isfinite(array)):
                raise ValueError("points must be finite")
            return array @ self.R.T + self.t
        if array.ndim != 2 or array.shape[1] != 3:
            raise ValueError(f"a point batch must have shape (N, 3), got {array.shape}")
        if not np.all(np.isfinite(array)):
            raise ValueError("points must be finite")
        return array @ self.R.T + self.t

    def origin_in_target(self) -> FloatArray:
        """Return the target-frame origin expressed in source coordinates.

        For a camera pose ``T_CL`` (source L, target C) this is the camera
        centre in local coordinates: ``-R.T @ t``.
        """
        return -(self.R.T @ self.t)


def so3_log(R: FloatArray) -> FloatArray:
    """Rotation vectors, angle in ``[0, pi]``, of rotation matrices ``(..., 3, 3)``.

    ``theta = atan2(|vee| / 2, (tr R - 1) / 2)``.  The axis is the antisymmetric part
    ``vee(R - R^T) = 2 sin(theta) a``, except near a
    half turn where that vanishes: there it is the dominant column of the symmetric part,
    ``a a^T = (S - cos(theta) I) / (1 - cos(theta))`` with ``S = (R + R^T) / 2``, signed by
    the antisymmetric part (both signs are the same rotation at exactly ``pi``).
    """
    R = np.asarray(R, np.float64)
    cos = np.clip((np.trace(R, axis1=-2, axis2=-1) - 1.0) * 0.5, -1.0, 1.0)
    vee = np.stack(
        (R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]),
        axis=-1,
    )
    # atan2 of (sin, cos) is well conditioned everywhere; arccos(cos) loses sqrt(eps) of the
    # angle at both ends (1.4e-8 rad from one rounding of the trace at a half turn).
    theta = np.arctan2(0.5 * np.linalg.norm(vee, axis=-1), cos)
    small = theta < 1e-6
    factor = np.where(
        small, 0.5 + theta**2 / 12.0, theta / (2.0 * np.sin(np.where(small, 1.0, theta)))
    )
    phi = np.asarray(factor[..., None] * vee, np.float64)
    near = theta > 3.0
    if np.any(near):
        S = 0.5 * (R[near] + np.swapaxes(R[near], -1, -2))
        c = cos[near][:, None, None]
        B = (S - c * np.eye(3)) / (1.0 - c)  # = a a^T
        k = np.argmax(np.diagonal(B, axis1=-2, axis2=-1), axis=-1)
        column = np.take_along_axis(B, k[:, None, None].repeat(3, axis=1), axis=2)[..., 0]
        axis = column / np.sqrt(
            np.maximum(
                np.take_along_axis(np.diagonal(B, axis1=-2, axis2=-1), k[:, None], axis=1), 1e-300
            )
        )
        sign = np.where(np.einsum("ni,ni->n", axis, vee[near]) < 0.0, -1.0, 1.0)
        phi[near] = (sign * theta[near])[:, None] * axis
    return phi


__all__ = [
    "LOCAL_FRAME_ID",
    "Rigid",
    "rotation_angle_deg",
    "se3_exp",
    "se3_log",
    "so3_log",
]


def skew(v: FloatArray) -> FloatArray:
    """Cross-product matrices, batched: ``(N, 3) -> (N, 3, 3)`` (a single ``(3,)`` too).

    The one implementation in the package (``hat(omega) @ x == cross(omega, x)``).
    """
    out = np.zeros((*v.shape[:-1], 3, 3))
    out[..., 0, 1], out[..., 0, 2] = -v[..., 2], v[..., 1]
    out[..., 1, 0], out[..., 1, 2] = v[..., 2], -v[..., 0]
    out[..., 2, 0], out[..., 2, 1] = -v[..., 1], v[..., 0]
    return out


def so3_exp(phi: FloatArray) -> FloatArray:
    """Rodrigues' formula, batched: ``(N, 3) -> (N, 3, 3)``; second-order near zero."""
    theta = np.linalg.norm(phi, axis=-1)
    small = theta < 1e-8
    safe = np.where(small, 1.0, theta)
    a = np.where(small, 1.0 - theta**2 / 6.0, np.sin(safe) / safe)
    b = np.where(small, 0.5 - theta**2 / 24.0, (1.0 - np.cos(safe)) / safe**2)
    k = skew(phi)
    return np.eye(3) + a[..., None, None] * k + b[..., None, None] * (k @ k)


def se3_log(rotation: FloatArray, translation: FloatArray) -> FloatArray:
    """Twist ``(omega, rho)`` of a rigid transform, its SE(3) logarithm.

    ``rotation`` and ``translation`` are the two halves of ``T``; the result is the
    6-vector whose exponential reproduces them (:func:`se3_exp`).  Used to move a pose
    by a fraction of a correction: the geodesic from the identity to ``T`` is
    ``exp(t * log(T))``, which is the maximum-entropy interpolation between two poses -
    the solution of a chain of equal-information relative-motion constraints with both
    ends fixed.
    """
    r = _rotation(rotation)
    t = _vector3(translation, "t")
    omega = so3_log(r)
    angle = float(np.linalg.norm(omega))
    if angle < 1e-8:
        omega_squared = skew(omega) @ skew(omega)
        inverse_v = np.eye(3) - 0.5 * skew(omega) + omega_squared / 12.0
        return np.concatenate((omega, inverse_v @ t))
    omega_hat = skew(omega)
    coefficient = 1.0 - (angle * np.sin(angle)) / (2.0 * (1.0 - np.cos(angle)))
    inverse_v = np.eye(3) - 0.5 * omega_hat + (coefficient / angle**2) * (omega_hat @ omega_hat)
    return np.concatenate((omega, inverse_v @ t))


def se3_exp(twist: npt.ArrayLike) -> tuple[FloatArray, FloatArray]:
    """Rigid transform ``(R, t)`` of a twist ``(omega, rho)``, the inverse of :func:`se3_log`."""
    xi = np.array(twist, dtype=np.float64, copy=True)
    if xi.shape != (6,):
        raise ValueError(f"a twist must have shape (6,), got {xi.shape}")
    if not np.all(np.isfinite(xi)):
        raise ValueError("a twist must be finite")
    omega, rho = xi[:3], xi[3:]
    angle = float(np.linalg.norm(omega))
    omega_hat = skew(omega)
    omega_squared = omega_hat @ omega_hat
    if angle < 1e-8:
        rotation = np.eye(3) + omega_hat + 0.5 * omega_squared
        v = np.eye(3) + 0.5 * omega_hat + omega_squared / 6.0
    else:
        sine, cosine = np.sin(angle), np.cos(angle)
        rotation = (
            np.eye(3) + (sine / angle) * omega_hat + ((1.0 - cosine) / angle**2) * omega_squared
        )
        v = (
            np.eye(3)
            + ((1.0 - cosine) / angle**2) * omega_hat
            + ((angle - sine) / angle**3) * omega_squared
        )
    return rotation, v @ rho
