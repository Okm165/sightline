"""The trajectory: keyframes, the measured chain between them, and every frame relative to one.

A frame is measured against a keyframe, and adjustments move keyframes.  So nothing here
stores an absolute pose for an ordinary frame: each is kept *relative to its keyframe* and
composed with the keyframe's current pose when asked, which is what lets a window or global
adjustment, a loop closure or a segment registration move the whole record consistently.
Loop closure and segment alignment operate on this object and the landmark store.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType

import numpy as np
import numpy.typing as npt

from . import rigid
from .keyframes import Keyframe
from .rigid import Rigid

FloatArray = npt.NDArray[np.float64]
IdArray = npt.NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class FrameTracks:
    """Track observations of one accepted frame; its pose is stored relative to a keyframe."""

    frame_id: int
    keyframe_index: int  # index into Trajectory.keyframes of the reference keyframe
    relative: Rigid  # T_{frame, keyframe}: follows BA corrections of the keyframe
    ids: IdArray  # sorted track IDs
    pixels: FloatArray


class Trajectory:
    """Keyframes of every segment and the frames recorded against them."""

    # Defaults for states saved before the attributes; both are replaced, never mutated.
    regauged: tuple[tuple[int, int], ...] = ()
    units: Mapping[int, float] = MappingProxyType({})  # per keyframe: present unit over its first

    def __init__(self) -> None:
        self.keyframes: list[Keyframe] = []
        self.segment_start = 0  # index of the first keyframe of the current segment
        # Relocalisations into another segment: (index of the first keyframe placed after
        # it, that segment).  The estimate lives in that segment's frame and unit from
        # there to the next bridge; the labels say so once the run is over
        # (``closure.apply_regauges``) - online the label is only a name.
        self.regauged = ()
        # For each keyframe, the pose it was *measured* at relative to the previous
        # keyframe of its segment.  The adjustment then moves the keyframe, and this is
        # the only record of how much the measured chain disagreed: the correction is
        # spread over the frames between the two keyframes (see ``final_path``).
        self.chain: dict[int, Rigid] = {}
        # Every accepted frame as (frame id, keyframe index, pose relative to that
        # keyframe), kept for the whole run.
        self.path: list[tuple[int, int, Rigid]] = []
        # Track observations: every keyframe's for the whole run (the observations of the
        # global refinement), ordinary frames' within the observation window.
        self.history: list[FrameTracks] = []

    def window(self, size: int) -> list[Keyframe]:
        """The newest ``size`` keyframes of the current segment (whose track data is retained)."""
        recent = self.keyframes[max(self.segment_start, len(self.keyframes) - size) :]
        return list(recent)

    def record(
        self, frame_id: int, pose: Rigid, ids: IdArray, points: FloatArray, window: int
    ) -> None:
        """Append this accepted frame's track observations to the history and prune it."""
        index = len(self.keyframes) - 1
        relative = pose.compose(self.keyframes[index].pose.inverse())
        self.path.append((frame_id, index, relative))
        self.history.append(FrameTracks(frame_id, index, relative, ids, points))
        retained = self.window(window)
        oldest = retained[0].frame_id if retained else frame_id
        # Keyframe records are tiny and are the observations of the offline global
        # refinement; only ordinary-frame records outside the window are dropped.
        keyframe_ids = {kf.frame_id for kf in self.keyframes}
        self.history = [
            h for h in self.history if h.frame_id >= oldest or h.frame_id in keyframe_ids
        ]

    def pose_of(self, record: FrameTracks) -> Rigid:
        """A record's absolute pose at its keyframe's current pose."""
        return record.relative.compose(self.keyframes[record.keyframe_index].pose)

    def observations(
        self, ids: IdArray, records: list[FrameTracks] | None = None
    ) -> tuple[IdArray, FloatArray, FloatArray, FloatArray, IdArray]:
        """Original observations of ``ids``: (id, pixel, R, t, frame), oldest first."""
        out_id, out_px, out_r, out_t, out_frame = [], [], [], [], []
        for record in self.history if records is None else records:
            _, ia, _ = np.intersect1d(record.ids, ids, assume_unique=True, return_indices=True)
            if ia.size == 0:
                continue
            view = self.pose_of(record)
            out_id.append(record.ids[ia])
            out_px.append(record.pixels[ia])
            out_r.append(np.broadcast_to(view.R, (ia.size, 3, 3)))
            out_t.append(np.broadcast_to(view.t, (ia.size, 3)))
            out_frame.append(np.full(ia.size, record.frame_id, np.int64))
        if not out_id:
            return (
                np.empty(0, np.int64),
                np.empty((0, 2)),
                np.empty((0, 3, 3)),
                np.empty((0, 3)),
                np.empty(0, np.int64),
            )
        return (
            np.concatenate(out_id),
            np.concatenate(out_px),
            np.concatenate(out_r),
            np.concatenate(out_t),
            np.concatenate(out_frame),
        )

    def current_pose(self, frame_id: int, fallback: Rigid) -> Rigid:
        """An accepted frame's pose in the map as it stands now.

        A frame's measurement is its pose *relative* to the keyframe it was tracked against
        (``path``); the keyframe's pose keeps moving under adjustment, so the frame's pose
        in L is the relative pose composed with the keyframe's current pose - the same
        rule :meth:`final_path` applies to the whole record.  ``fallback`` when the frame
        has no record.
        """
        for recorded, index, relative in reversed(self.path):
            if recorded == frame_id:
                return relative.compose(self.keyframes[index].pose)
            if recorded < frame_id:
                break
        return fallback

    def final_path(self) -> dict[int, Rigid]:
        """Absolute pose of every accepted frame, from the map's final keyframe poses.

        A frame is measured against the newest keyframe (``record`` stores exactly that
        relative pose), and the keyframe's absolute pose is what the window and global
        adjustments keep correcting.  So the frame's pose is ``relative . keyframe.pose``
        evaluated *now*: the path is a function of the map's final state, not of the
        intermediate states it passed through while the map was being built.  Measured on
        a test recording: 15 of the 15 largest trajectory steps were at keyframes, and their size
        was the keyframe's own adjustment (p50 0.31 map units) - the record reported the
        pose the estimator had before the adjustment, which is not a pose the map holds.
        """
        poses = {keyframe.frame_id: keyframe.pose for keyframe in self.keyframes}
        intervals: dict[int, list[tuple[int, Rigid]]] = {}
        for frame_id, index, relative in self.path:
            intervals.setdefault(index, []).append((frame_id, relative))
        for index, entries in intervals.items():
            anchor = self.keyframes[index]
            following = self.keyframes[index + 1] if index + 1 < len(self.keyframes) else None
            measured = self.chain.get(following.frame_id) if following is not None else None
            if following is None or measured is None or following.segment != anchor.segment:
                for frame_id, relative in entries:
                    poses[frame_id] = relative.compose(anchor.pose)
                continue
            # The adjustment moved the next keyframe by Delta against the chain that was
            # measured through this interval: Delta = final . (measured chain)^-1.  The
            # frames between the keyframes are constrained by their own measured relative
            # motions and nothing else, so with both ends fixed the ML path is the one that
            # spreads Delta evenly - the SE(3) geodesic, exp(t log Delta) - exactly as a
            # one-dimensional chain of equal-information factors distributes its residual.
            # Without it the whole Delta appears as one step into the keyframe, which is
            # what was visible as a jump (15 of 15 largest steps on a test recording).
            chain_end = measured.compose(anchor.pose)
            rotation = following.pose.R @ chain_end.R.T
            translation = following.pose.t - rotation @ chain_end.t
            twist = rigid.se3_log(rotation, translation)
            span = max(following.frame_id - anchor.frame_id, 1)
            for frame_id, relative in entries:
                chain = relative.compose(anchor.pose)
                step = float(frame_id - anchor.frame_id) / span
                correction_rotation, correction_translation = rigid.se3_exp(step * twist)
                poses[frame_id] = Rigid(
                    source=chain.source,
                    target=chain.target,
                    R=correction_rotation @ chain.R,
                    t=correction_rotation @ chain.t + correction_translation,
                )
        return poses

    def rescale(self, unit: FloatArray) -> None:
        """Express every frame's pose relative to its keyframe in that keyframe's new unit.

        Frames are stored relative to a keyframe (``path``, ``history``,
        ``chain``) in the camera units of the map that measured them.  A
        similarity correction changes keyframe ``k``'s camera units by ``unit[k]`` (new =
        ``unit[k]`` x old); the frames anchored to it must follow, or the recorded path
        between keyframes keeps the old unit and steps back at every keyframe.
        """

        def scaled(relative: Rigid, factor: float) -> Rigid:
            return Rigid(
                source=relative.source, target=relative.target, R=relative.R, t=relative.t * factor
            )

        self.units = {
            kf.frame_id: self.units.get(kf.frame_id, 1.0) * float(unit[k])
            for k, kf in enumerate(self.keyframes)
        }
        self.path = [(f, i, scaled(rel, float(unit[i]))) for f, i, rel in self.path]
        self.history = [
            replace(h, relative=scaled(h.relative, float(unit[h.keyframe_index])))
            for h in self.history
        ]
        position = {kf.frame_id: k for k, kf in enumerate(self.keyframes)}
        self.chain = {
            frame_id: scaled(rel, float(unit[position[frame_id] - 1]))
            if position.get(frame_id, 0) > 0
            else rel
            for frame_id, rel in self.chain.items()
        }
