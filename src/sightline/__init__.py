"""Sightline: frame-driven local visual mapping from a calibrated moving camera.

Public boundary: build a :class:`Camera`, wrap each image in a :class:`Frame`
and call :meth:`Estimator.step`, which returns an immutable :class:`Snapshot`
holding the frame's status, its pose ``T_CL`` when accepted, and the current
:class:`MapState` (landmark Gaussians, sparse voxel occupancy, keyframe path).
The core imports NumPy, OpenCV and SciPy only; decoding and plotting live in
``sightline.bench``.
"""

from __future__ import annotations

from .camera import Camera
from .frames import Config, Frame, LandmarkTable, MapState, Snapshot, Status, TrackView, VoxelMap
from .pipeline import Estimator
from .rigid import LOCAL_FRAME_ID, Rigid, rotation_angle_deg

__version__ = "0.2.0"

__all__ = [
    "LOCAL_FRAME_ID",
    "Camera",
    "Config",
    "Estimator",
    "Frame",
    "LandmarkTable",
    "MapState",
    "Rigid",
    "Snapshot",
    "Status",
    "TrackView",
    "VoxelMap",
    "rotation_angle_deg",
]
