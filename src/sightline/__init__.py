"""Sightline: monocular visual odometry and dense mapping from a video.

``sightline run VIDEO`` does all of it from a video file (see :mod:`sightline.run`).  As a
library, :class:`sightline.track.Tracker` is the estimator::

    from sightline import Camera, Settings
    from sightline.track import Tracker, extract

    tracker = Tracker(Settings(), camera)
    for frame_id, (timestamp, grey) in enumerate(frames):  # grey: uint8 H x W
        result = tracker.step(frame_id, timestamp, extract(grey, 2000))
    path = tracker.map.final_path()                        # frame id -> T_CL
"""

from __future__ import annotations

from .camera import Camera
from .config import Settings
from .rigid import LOCAL_FRAME_ID, Rigid

__all__ = ["LOCAL_FRAME_ID", "Camera", "Rigid", "Settings"]
