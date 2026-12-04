"""The keyframe record and the map points at its ORB keypoints.

Shared by relocalisation and revisit-based loop closure: both place a view against map
points that a keyframe's ORB keypoints triangulate with its segment neighbours.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from . import dense, loop
from .camera import Camera
from .frames import Config
from .rigid import Rigid

FloatArray = npt.NDArray[np.float64]
IdArray = npt.NDArray[np.int64]
# Per keyframe index: the poses an entry was computed at, its points, their covariances and
# their relative sigmas.
KeypointCache = dict[int, tuple[tuple[Rigid, ...], FloatArray, FloatArray, FloatArray]]


@dataclass(frozen=True, slots=True)
class Keyframe:
    """A keyframe: its pose, segment, tracked pixels, dense pairs and ORB features."""

    frame_id: int
    pose: Rigid
    segment: int
    ids: IdArray  # track IDs visible at this keyframe
    pixels: FloatArray  # their pixels
    greys: FloatArray  # grey level at each track pixel, [0, 1]
    pairs: dense.PixelPairs | None  # dense pairs (previous keyframe, this keyframe)
    coverage: float = 1.0  # image-grid share of tracked landmarks right after creation
    extra_pairs: tuple[dense.PixelPairs, ...] = ()  # further partners, same B grid
    # ORB keypoints for revisits and relocalisation.  Keyword-only so it can stay in place:
    # a slots dataclass pickles by field position, and dumps must keep loading.
    features: loop.KeyframeFeatures = field(kw_only=True)


def _neighbours(keyframes: Sequence[Keyframe], index: int) -> list[int]:
    """The keyframes that triangulate ``index``'s keypoints: two on each side, same segment."""
    return [
        j
        for j in (index - 2, index - 1, index + 1, index + 2)
        if 0 <= j < len(keyframes) and keyframes[j].segment == keyframes[index].segment
    ]


def triangulation_baseline(keyframes: Sequence[Keyframe], index: int) -> float:
    """Mean distance from keyframe ``index`` to the keyframes that triangulate its keypoints.

    Zero when it has no such neighbour (and then no keypoint point either).
    """
    centre = keyframes[index].pose.origin_in_target()
    distances = [
        float(np.linalg.norm(keyframes[j].pose.origin_in_target() - centre))
        for j in _neighbours(keyframes, index)
    ]
    return float(np.mean(distances)) if distances else 0.0


def keypoint_points(
    keyframes: Sequence[Keyframe], index: int, cache: KeypointCache, camera: Camera, config: Config
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Local-frame points, covariances and relative sigmas at keyframe ``index``'s ORB keypoints.

    Triangulated against up to two keyframes on each side within its segment, at the
    current poses (``loop.triangulate_keypoints``); NaN where a keypoint has no point.
    ``cache`` keeps each entry with the poses it was computed at: poses are immutable
    and replaced by every adjustment, so an entry is valid exactly while they are the
    keyframes' current pose objects.
    """
    keyframe = keyframes[index]
    views = _neighbours(keyframes, index)
    poses = (keyframe.pose, *(keyframes[j].pose for j in views))
    entry = cache.get(index)
    if (
        entry is not None
        and len(entry[0]) == len(poses)
        and all(a is b for a, b in zip(entry[0], poses, strict=True))
    ):
        return entry[1], entry[2], entry[3]
    neighbours = [
        (features, (keyframes[j].pose.R, keyframes[j].pose.t))
        for j in views
        if (features := keyframes[j].features) is not None
    ]
    points, covariances, relative = loop.triangulate_keypoints(
        keyframe.features,
        (keyframe.pose.R, keyframe.pose.t),
        neighbours,
        camera,
        config,
    )
    cache[index] = (poses, points, covariances, relative)
    return points, covariances, relative
