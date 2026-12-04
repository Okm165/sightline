"""Revisits found while the map is built: they place restarted segments and close loops online.

After a loss the two-view restart has no scale: its baseline is one unit, whatever the camera
travelled.  And within a segment the scale drifts.  Both are measured by verified image links
between keyframes that share no track, the same links the global stage uses:

* **placement** - a restarted segment is registered to the placed map by ``loop.solve_alignment`` as
  soon as its acceptance test says the similarity is determined (a test recording: 18 of 19
  segments of three saved runs, 12 of them within 60 frames);
* **closing** - links whose two visits reconstructed the same points measure a similarity between
  the two cameras.  The scale of 1,546 of them against COLMAP was off by 1-3 % at the median,
  none by more than 20 %.

A link is verified when its newer keyframe is added and measured once, when both keyframes have the
two later neighbours their keypoints are triangulated against.  Measuring is 90 % of a closure's
time.  The measurement is in the units its keyframes had then; ``Trajectory.units`` converts it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from . import closure, loop
from .camera import Camera
from .frames import Config
from .keyframes import KeypointCache
from .trajectory import Trajectory

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class _Measured:
    link: loop.ImageLink
    similarity: loop.LoopMeasurement
    units: tuple[float, float]  # of the two keyframes when it was measured


class Revisits:
    """Every verified link of the run so far, and the similarities measured from them."""

    def __init__(self) -> None:
        self._vocabulary: loop.Vocabulary | None = None
        self._trained = 0  # keyframes the vocabulary was learnt from
        self._words: list[FloatArray] = []  # word counts per keyframe
        self._tried: set[tuple[int, int]] = set()
        self._links: list[loop.ImageLink] = []
        self._unmeasured: list[loop.ImageLink] = []
        self._measured: list[_Measured] = []
        self.variance = 1.0  # of the loop edges, as the last closure measured it

    def observe(self, trajectory: Trajectory, camera: Camera, config: Config) -> None:
        """Verify links from the keyframes added since the last call to all earlier ones."""
        keyframes = trajectory.keyframes
        if len(keyframes) < 2:
            return
        # Retrained whenever the keyframes have doubled: all trainings together cost a constant
        # multiple of the last one, and the words never describe less than half the recording.
        if self._vocabulary is None or len(keyframes) >= 2 * self._trained:
            self._vocabulary = loop.train_vocabulary(
                np.concatenate([kf.features.descriptors for kf in keyframes]),
                config.loop_vocabulary_words,
            )
            self._trained = len(keyframes)
            known, self._words = len(self._words), []
        else:
            known = len(self._words)
        self._words += [
            self._vocabulary.histogram(kf.features.descriptors)
            for kf in keyframes[len(self._words) :]
        ]
        new = range(known, len(keyframes))
        covisible = closure.covisible(
            np.array([kf.segment for kf in keyframes], np.int64), [kf.ids for kf in keyframes]
        )
        seeds: set[tuple[int, int]] = set()
        for row, score in zip(new, loop.bow_scores(np.stack(self._words), new), strict=True):
            seeds |= loop.best_places(row, score, ~covisible[row], covisible, config)
        found = loop.expand_links(
            [(kf.frame_id, kf.segment, kf.features) for kf in keyframes],
            seeds,
            ~covisible,
            self._tried,
            camera,
            config,
        )
        self._links += found
        self._unmeasured += found

    def placement(
        self,
        trajectory: Trajectory,
        segment: int,
        placed: frozenset[int],
        cache: KeypointCache,
        camera: Camera,
        config: Config,
    ) -> loop.Similarity | None:
        """Similarity of ``segment`` into the ``placed`` ones' frame, once links measure it."""
        keyframes = trajectory.keyframes
        label = {kf.frame_id: kf.segment for kf in keyframes}

        def joins(a: int, b: int) -> bool:
            return (a == segment and b in placed) or (b == segment and a in placed)

        links = [link for link in self._links if joins(label[link.a], label[link.b])]
        if not links:
            return None
        pairs = []
        for link in links:
            points_a, _, points_b, _ = closure.link_points(
                trajectory, link, cache, camera, config, config.max_relative_sigma
            )
            pairs.append(loop.LandmarkPairs(points_a, points_b))
        # The placed segments are one body here; the new one is registered to it.
        alignment = loop.solve_alignment(
            [
                (kf.frame_id, int(kf.segment == segment), kf.pose.R, kf.pose.origin_in_target())
                for kf in keyframes
                if kf.segment == segment or kf.segment in placed
            ],
            links,
            config,
            angle_sigma=config.pixel_sigma_px / camera.fx,
            pairs=pairs,
        )
        return alignment.transforms[1] if 1 in alignment.measured else None

    def measure(
        self, trajectory: Trajectory, cache: KeypointCache, camera: Camera, config: Config
    ) -> list[closure.Loop]:
        """Measure the links that became measurable; returns them."""
        settled = {kf.frame_id for kf in trajectory.keyframes[:-2]}
        ready = [k for k in self._unmeasured if k.a in settled and k.b in settled]
        self._unmeasured = [k for k in self._unmeasured if not (k.a in settled and k.b in settled)]
        units = trajectory.units
        added: list[_Measured] = []
        for link in ready:
            now = (units.get(link.a, 1.0), units.get(link.b, 1.0))
            found = closure.loop_measurements(trajectory, [link], camera, config, cache)
            added += [_Measured(link, similarity, now) for _, _, similarity in found]
        self._measured += added
        return self._loops(trajectory, added)

    def loops(self, trajectory: Trajectory) -> list[closure.Loop]:
        """Every measured link, in the keyframes' present units."""
        return self._loops(trajectory, self._measured)

    @staticmethod
    def _loops(trajectory: Trajectory, measured: list[_Measured]) -> list[closure.Loop]:
        index_of = {kf.frame_id: k for k, kf in enumerate(trajectory.keyframes)}
        units = trajectory.units
        return [
            (
                index_of[m.link.a],
                index_of[m.link.b],
                m.similarity.in_units(
                    units.get(m.link.a, 1.0) / m.units[0], units.get(m.link.b, 1.0) / m.units[1]
                ),
            )
            for m in measured
        ]


__all__ = ["Revisits"]
