"""The motion model: where the camera is expected, from its last accepted poses and what the
tracks have measured since.

Between two accepted frames the estimator knows three things without a map: the rotation the
tracks measured for every frame, the direction the camera moved while the pose was lost, and
how fast the image flowed.  The model chains them from the last accepted pose
(:meth:`MotionModel.predict`), and widens its own prior by the errors it has made
(:meth:`MotionModel.prior`).  It owns no image and no map.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
from scipy.stats import chi2

from .motion import (
    predict_constant_velocity,
    relative_motion,
    rotation_from_vector,
    vector_from_rotation,
)
from .pnp import PosePrior
from .rigid import Rigid

FloatArray = npt.NDArray[np.float64]
# Median of |e| / sigma for an isotropic 3-D Gaussian e (chi with 3 dof): sqrt(chi2_3(0.5)).
CHI3_MEDIAN = float(np.sqrt(chi2.ppf(0.5, 3)))


def _scale_of(values: deque[float]) -> float:
    """Per-axis sigma of recent 3-D prediction errors from their magnitudes, 0 when none.

    The samples are magnitudes |e| of 3-D errors (a turn angle, a centre shift), so the
    per-axis sigma is the robust median over its chi-3 median.  (An 80th percentile of the
    magnitude used here before overstated the per-axis sigma 2.15x.)
    """
    if not values:
        return 0.0
    return float(np.median(np.fromiter(values, np.float64))) / CHI3_MEDIAN


@dataclass(frozen=True, slots=True)
class Accepted:
    frame_id: int
    pose: Rigid


@dataclass(slots=True)
class MotionModel:
    """The last accepted poses and the track measurements since, keyed by the earlier frame."""

    accepted: list[Accepted] = field(default_factory=list)  # the last two accepted frames
    # Frame-to-frame rotations measured from the tracks: S_f = R_{f+1} R_f^T maps a camera
    # direction at frame f to frame f+1.
    steps: dict[int, FloatArray] = field(default_factory=dict)
    # One-frame direction of the camera centre while the pose is lost, in the earlier
    # frame's camera coordinates.  With the last measured step length it makes the coast
    # through a loss visual odometry instead of a dead-reckoned guess, so the map keeps one
    # gauge across the loss.
    increments: dict[int, FloatArray] = field(default_factory=dict)
    step_length: float = 0.0  # measured map units per frame, last accepted interval
    # Median track flow of each frame: the coast's step length scales with it, so a camera
    # that slows or speeds up during a loss is followed instead of being given the pre-loss
    # speed for the whole gap.
    flows: dict[int, float] = field(default_factory=dict)
    flow_last: float = 0.0
    # The model's own one-step errors (see :meth:`prior`): the shift over the frame's median
    # depth, the turn in degrees.
    shift_errors: deque[float] = field(default_factory=lambda: deque(maxlen=64))
    turn_errors: deque[float] = field(default_factory=lambda: deque(maxlen=64))

    def predict(self, frame_id: int) -> Rigid | None:
        """Linear centre, measured angles, no clamp on the travel.

        Two facts about a pose ``T_CL`` decide this function:

        * ``R`` and ``t`` are not independent: the camera centre is ``c = -R^T t``.  Replacing
          the predicted rotation with the compounded measured one while keeping ``t`` rotates
          the centre around the local origin, moving it by ``2 |c| sin(theta/2)``.  On
          a test recording (``|c|`` about 17 map units in the run frame) a 60 degree accumulated pan
          moved the predicted camera tens of units although the two-view geometry of the same
          loss measured 0.4 units of net travel.  The centre is therefore carried explicitly
          and ``t`` is recomputed from it.
        * The compound rotation covers exactly the frames from ``newer`` to ``frame_id``, so
          the constant-angular-velocity step of the *previous* interval must not be applied on
          top (that rotated every prediction one frame ahead).  Measured steps replace the
          constant-velocity step; a missing measurement uses the per-frame fraction of the
          last measured interval.

        When no observation says where the camera is, the dead-reckoned position is a
        prior, not a measurement: the snapshot is marked provisional and the path through
        the gap is interpolated between its measured endpoints once the gap closes (see
        :func:`sightline.bench.video.continuous_path`).  It is *not* clamped.  Clamping the
        travel to a per-frame precision budget froze the camera in space through the 780
        frame blind stretch of a test recording and then teleported it 19.6 map units on
        re-acquisition: a step of the whole accumulated displacement, which is the visible
        cut in the recording.  A frozen pose is as fabricated as an extrapolated one, and it
        additionally makes the recorded path discontinuous by exactly the distance travelled.
        """
        if len(self.accepted) < 2:
            return None
        older, newer = self.accepted[-2], self.accepted[-1]
        interval = float(newer.frame_id - older.frame_id)
        if interval <= 0.0:
            return None
        ahead = (frame_id - newer.frame_id) / interval
        prediction = predict_constant_velocity(older.pose, newer.pose, frame_id, ahead)
        per_frame = rotation_from_vector(
            vector_from_rotation(newer.pose.R @ older.pose.R.T) / interval
        )
        anchor = newer.pose.origin_in_target()
        rotation = newer.pose.R
        centre = anchor
        chained = 0
        for f in range(int(newer.frame_id), int(frame_id)):
            direction = self.increments.get(f)
            if direction is not None and self.step_length > 0.0:
                # ``direction`` is in frame f's camera and ``rotation`` is R_f; the centre
                # is in L.  The step length is the last measured one, scaled by how much the
                # image flow changed: translation per frame is proportional to image
                # displacement at a fixed scene depth, so the coast follows a camera that
                # slows down or speeds up instead of holding one speed for the whole gap.
                flow = self.flows.get(f)
                ratio = 1.0
                if flow is not None and self.flow_last > 1e-6 and flow > 1e-6:
                    ratio = float(np.clip(flow / self.flow_last, 0.2, 5.0))
                centre = centre + self.step_length * ratio * (rotation.T @ direction)
                chained += 1
            rotation = self.steps.get(f, per_frame) @ rotation
        # No measured direction at all: the constant-velocity prediction is the only
        # statement available.  Either way the travel is carried through; a gap's path is
        # reconciled with its measured endpoints when it closes.
        if not chained:
            centre = prediction.origin_in_target()
        return Rigid(source=prediction.source, target=frame_id, R=rotation, t=-rotation @ centre)

    def prior(self, frame_id: int, depth: float, noise: float) -> PosePrior | None:
        """The prediction as a prior, with its width measured from its own recent errors.

        The mean is :meth:`predict`.  The width is not a tuning constant: every accepted
        pose records how far the one-step prediction missed it (:meth:`missed`), and the
        prior's per-axis sigma is the robust scale of those errors, floored at the
        displacement of one tracking-noise pixel (``noise``, radians: the model cannot
        predict better than the tracker measures).  ``depth`` is the scene's, in map units.

        Over a gap the width grows with the number of unobserved frames.  Translation
        error grows linearly: measured on a test recording, the constant-velocity prediction
        misses by p50 1.0 px after one frame, 2.0 after two, 6.0 after five, 21 after
        twelve and 127 after fifty.  Rotation grows as a random walk, because between
        lost frames the rotations are measured from the tracks rather than extrapolated.
        """
        prediction = self.predict(frame_id)
        if prediction is None:
            return None
        gap = max(float(frame_id - self.accepted[-1].frame_id), 1.0)
        shift = max(_scale_of(self.shift_errors), noise) * depth * gap
        turn = max(_scale_of(self.turn_errors), float(np.degrees(noise))) * np.sqrt(gap)
        return PosePrior(prediction, float(np.radians(turn)), float(shift))

    def coast_error(self, frame_id: int, noise: float) -> float:
        """Relative error the coast has accumulated since the last accepted frame.

        Its direction is measured every frame, but its step length is the last measured one
        carried forward: an extrapolation, whose error grows linearly with the gap - the
        model :meth:`prior` uses for its width.
        """
        gap = float(frame_id - self.accepted[-1].frame_id)
        return max(_scale_of(self.shift_errors), noise) * max(gap, 1.0)

    def missed(self, predicted: Rigid, pose: Rigid, depth: float) -> tuple[float, float]:
        """Record how far a one-step prediction missed the accepted pose: (shift / depth, deg)."""
        shift, turn = relative_motion(predicted, pose)
        self.shift_errors.append(shift / max(depth, 1e-9))
        self.turn_errors.append(turn)
        return shift / max(depth, 1e-9), turn

    def measured(self, frame_id: int, centre: FloatArray) -> None:
        """A pose was measured at ``frame_id``: the step length it gives; the coast ends.

        The per-frame rotations are *kept*.  They used to be cleared on every accepted
        frame, so the "measured compounded rotation" never happened: every lookup missed
        and the per-frame fraction of the last interval was used instead (over 600 frames:
        81 of 81 keyframes had a complete chain of missing steps while 700 tracks per frame
        had measured them).  Only the coast directions end here; they are gap-local.
        """
        self.increments.clear()
        gap = float(frame_id - self.accepted[-1].frame_id)
        if gap > 0.0 and self.accepted:
            shift = float(np.linalg.norm(centre - self.accepted[-1].pose.origin_in_target()))
            if np.isfinite(shift) and shift > 0.0:
                self.step_length = shift / gap
        self.flow_last = self.flows.get(int(frame_id) - 1, self.flow_last)

    def accept(self, frame_id: int, pose: Rigid, previous: Rigid | None = None) -> None:
        """``pose`` is the newest accepted pose; ``previous`` re-reads the one before it."""
        last = self.accepted[-1]
        older = last if previous is None else Accepted(last.frame_id, previous)
        self.accepted = [older, Accepted(frame_id, pose)]

    def restart(self, frame_id: int, pose: Rigid) -> None:
        """Continue from rest at ``pose``: the velocity across a loss is unknown."""
        self.accepted = [Accepted(frame_id - 1, pose), Accepted(frame_id, pose)]


__all__ = ["Accepted", "MotionModel"]
