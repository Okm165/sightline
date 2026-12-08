"""The map: keyframes with their observations, landmarks, and every frame's path record.

Memory is bounded by design.  A keyframe keeps its track ids and pixels (the observations
every triangulation and adjustment re-derives estimates from) with a persisted inlier mask;
ordinary frames keep only their pose relative to the keyframe they were tracked against
(~120 bytes), from which the final path is composed.  Images live elsewhere, for the few
newest keyframes only.

Gauge: the first keyframe's camera is the map frame L (x right, y down, z forward) and the
first baseline is one map unit.  A re-initialisation after a loss opens a new *segment*:
its landmarks are tracked only within it, and its keyframes carry its label.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import numpy.typing as npt

from . import rigid, triangulate
from .adjust import WindowSolution, problem_from_poses, solve_window
from .camera import Camera
from .noise import CHI2_2DOF_REJECT
from .rigid import Rigid

FloatArray = npt.NDArray[np.float64]
IdArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]
IntArray = IdArray

# The newest keyframe is the window's least constrained camera: its own batch shares few
# points with the gauge, so its translation along the weak direction is a near-null
# direction - the residuals barely change while it slides.  Legitimate corrections measure
# p50 0.003 / p90 0.02 of the scene depth (measured on the old tracker); a solve that
# moved it 0.19 of the depth (a house video, frame 3705) collapsed the associations
# 123 -> 20 -> 1.  A move beyond this share of its depth is not allowed to overwrite the pose
# the tracker is using:
# ``_adjust`` holds the newest fixed and re-solves the map behind it.
REFUSE_NEWEST_SHIFT = 0.05

# A keyframe whose translation is this many robust sigmas beyond the segment's own keyframe
# step distribution is a degenerate fit, not the camera (see ``Map.adjust``).  The spread
# never counts for less than half the median: a steady stretch must still tolerate ~6x the
# median, because walking speed varies a few-fold between stretches and only a jump of that
# size in one interval is a degenerate fit.
STEP_OUTLIER_SIGMAS = 10.0
# Both still pay on the SIFT core (apartment video 0-72 s, seeded, with / without: 3 / 4 segments,
# local p90 0.82 / 1.18 px, three-view p90 4.2 / 6.7 px; house and drone videos unchanged).


@dataclass(slots=True)
class Keyframe:
    """A keyframe: its pose (mutable under adjustment) and its original observations."""

    frame_id: int
    index: int  # position in Map.keyframes
    pose: Rigid  # T_CL
    segment: int
    ids: IdArray  # sorted track ids observed here
    pixels: npt.NDArray[np.float32]
    inlier: BoolArray  # observation still trusted (cleared by adjustment outlier removal)
    coverage: float = 1.0  # image-grid share of mapped tracks when it was created
    measured: Rigid | None = None  # pose relative to the previous keyframe as tracked (chain)
    # The tracker's posterior covariance of the pose (image and motion prior, 6x6 in the
    # ``X_C -> exp(phi) X_C + dt`` perturbation), for when the landmarks cannot say.
    covariance: FloatArray | None = None
    # The depth model's log depth of each keypoint (NaN: none, or found to be an outlier):
    # a measurement of the point's depth in this camera, in the model's unit.
    depth: npt.NDArray[np.float32] | None = None


class Landmarks:
    """Struct-of-arrays landmark estimates sorted by id (the id is the track's)."""

    def __init__(self) -> None:
        self.ids: IdArray = np.empty(0, np.int64)
        self.means: FloatArray = np.empty((0, 3))
        self.covariances: FloatArray = np.empty((0, 3, 3))
        self.segment: IdArray = np.empty(0, np.int64)
        self.created: IdArray = np.empty(0, np.int64)  # keyframe index that created it

    def __len__(self) -> int:
        return int(self.ids.size)

    def rows(self, ids: npt.ArrayLike, segment: int | None = None) -> IdArray:
        """Row of each id (-1 where absent, or of another segment when one is given)."""
        query = np.asarray(ids, np.int64).reshape(-1)
        if self.ids.size == 0:
            return np.full(query.size, -1, np.int64)
        pos = np.minimum(np.searchsorted(self.ids, query), self.ids.size - 1)
        hit = self.ids[pos] == query
        if segment is not None:
            hit &= self.segment[pos] == segment
        return np.where(hit, pos, -1).astype(np.int64)

    def insert(
        self,
        ids: IdArray,
        means: FloatArray,
        covariances: FloatArray,
        segment: int,
        keyframe: int,
    ) -> None:
        if ids.size == 0:
            return
        n = ids.size
        self._merge(
            np.asarray(ids, np.int64),
            means,
            covariances,
            np.full(n, segment, np.int64),
            np.full(n, keyframe, np.int64),
        )

    def _merge(
        self,
        ids: IdArray,
        means: FloatArray,
        covariances: FloatArray,
        segment: IdArray,
        created: IdArray,
    ) -> None:
        cov = 0.5 * (covariances + covariances.transpose(0, 2, 1))
        order = np.argsort(np.concatenate((self.ids, ids)), kind="stable")
        self.ids = np.concatenate((self.ids, ids))[order]
        self.means = np.concatenate((self.means, means))[order]
        self.covariances = np.concatenate((self.covariances, cov))[order]
        self.segment = np.concatenate((self.segment, segment))[order]
        self.created = np.concatenate((self.created, created))[order]

    def remove(self, ids: IdArray) -> int:
        keep = ~np.isin(self.ids, ids)
        removed = int(np.count_nonzero(~keep))
        if removed:
            self._keep(keep)
        return removed

    def _keep(self, keep: BoolArray) -> None:
        self.ids, self.means = self.ids[keep], self.means[keep]
        self.covariances, self.segment = self.covariances[keep], self.segment[keep]
        self.created = self.created[keep]


@dataclass(slots=True)
class PathRecord:
    """Every posed frame, relative to the keyframe it was tracked against (columnar)."""

    frames: list[int] = field(default_factory=list)
    keyframe: list[int] = field(default_factory=list)  # keyframe index
    relative: list[FloatArray] = field(default_factory=list)  # 3x4 [R | t] of T_frame,keyframe
    # The pose's image information (6x6 in (phi, dc): camera-frame rotation, centre), float32.
    information: list[npt.NDArray[np.float32] | None] = field(default_factory=list)

    def add(
        self,
        frame_id: int,
        keyframe_index: int,
        relative: Rigid,
        information: FloatArray | None = None,
    ) -> None:
        self.frames.append(frame_id)
        self.keyframe.append(keyframe_index)
        self.relative.append(np.column_stack((relative.R, relative.t)).astype(np.float64))
        self.information.append(None if information is None else information.astype(np.float32))


@dataclass(frozen=True, slots=True)
class AdjustReport:
    """What one window adjustment did (the numbers the log records)."""

    accepted: bool
    free: int
    points: int
    observations: int
    outliers: int = 0
    rms_px: float = float("nan")
    median_px: float = float("nan")  # median inlier residual (the noise estimate's input)
    newest_shift: float = 0.0  # the newest free keyframe's centre move / its scene depth
    converged: bool = False


class Map:
    """Keyframes, landmarks and the path record of one run."""

    def __init__(self) -> None:
        self.keyframes: list[Keyframe] = []
        self.landmarks = Landmarks()
        # Whether the last adjustment released the newest keyframe's anchor because its own
        # step was an outlier against the segment's (see ``Map.adjust``).
        self.last_release_newest = False
        self.path = PathRecord()
        self.segment = 0
        self.segment_start = 0  # index of the current segment's first keyframe
        # Per segment, the similarity (s, R, t) placing its frame in the output frame
        # (segment 0's): X_out = s R X_segment + t.  Bridged across each loss, so a guess.
        self.placements: dict[int, tuple[float, FloatArray, FloatArray]] = {
            0: (1.0, np.eye(3), np.zeros(3))
        }
        # How each placement came about: "origin" (segment 0), "bridge"/"clamped" (the
        # guess across a loss) or "measured" (the offline merge replaced it).  The output
        # reports the unmeasured links: a composed trajectory over them is not one geometry.
        self.placement_source: dict[int, str] = {0: "origin"}
        # The depth model's noise as (sigma within an image, sigma of an image's scale), both
        # of the log depth; None: the keyframes' depths are not used.
        self.depth_sigma: tuple[float, float] | None = None

    # ------------------------------------------------------------------ keyframes
    def add_keyframe(
        self,
        frame_id: int,
        pose: Rigid,
        ids: IdArray,
        pixels: npt.NDArray[np.float32],
        depth: npt.NDArray[np.float32] | None = None,
    ) -> Keyframe:
        previous = self.keyframes[-1] if self.keyframes else None
        measured = (
            pose.compose(previous.pose.inverse())
            if previous is not None and previous.segment == self.segment
            else None
        )
        keyframe = Keyframe(
            frame_id,
            len(self.keyframes),
            pose,
            self.segment,
            np.asarray(ids, np.int64).copy(),
            np.asarray(pixels, np.float32).copy(),
            np.ones(ids.size, bool),
            measured=measured,
            depth=None if depth is None else np.asarray(depth, np.float32).copy(),
        )
        self.keyframes.append(keyframe)
        return keyframe

    def segment_keyframes(self) -> list[Keyframe]:
        return self.keyframes[self.segment_start :]

    def new_segment(self, scale: float, anchor: Rigid) -> None:
        """Open a segment whose frame is ``anchor``'s camera (in the current segment) scaled:
        ``X_previous = anchor^-1 (scale X_new)``, composed onto the previous placement.

        The placement is a guess ("bridge") until a loop link measures it.
        """
        s0, r0, t0 = self.placements[self.segment]
        if not (math.isfinite(scale) and scale > 0.0):
            scale = 1.0
        r = r0 @ anchor.R.T
        self.segment += 1
        self.segment_start = len(self.keyframes)
        self.placements[self.segment] = (s0 * scale, r, t0 - s0 * r0 @ anchor.R.T @ anchor.t)
        self.placement_source[self.segment] = "bridge"

    def placed(self, pose: Rigid, segment: int) -> Rigid:
        """A camera pose of ``segment`` in the output frame."""
        s, r, t = self.placements[segment]
        centre = s * r @ pose.origin_in_target() + t
        rotation = pose.R @ r.T
        return Rigid(pose.source, pose.target, rotation, -rotation @ centre)

    def placed_points(self, points: FloatArray, segment: int) -> FloatArray:
        s, r, t = self.placements[segment]
        return np.asarray(s * points @ r.T + t, np.float64)

    def record(self, frame_id: int, pose: Rigid, information: FloatArray | None = None) -> None:
        """This posed frame, relative to the newest keyframe (with its pose information)."""
        anchor = self.keyframes[-1]
        self.path.add(frame_id, anchor.index, pose.compose(anchor.pose.inverse()), information)

    def current_pose(self, frame_id: int) -> Rigid | None:
        """A recorded frame's pose in the map as it stands now (searches the newest records)."""
        path = self.path
        for k in range(len(path.frames) - 1, max(len(path.frames) - 64, -1), -1):
            if path.frames[k] == frame_id:
                rt = path.relative[k]
                anchor = self.keyframes[path.keyframe[k]].pose
                rotation = rt[:, :3] @ anchor.R
                return Rigid(
                    rigid.LOCAL_FRAME_ID, frame_id, rotation, rt[:, :3] @ anchor.t + rt[:, 3]
                )
        return None

    # ---------------------------------------------------------------- observations
    def observations(
        self, keyframes: list[Keyframe], ids: IdArray
    ) -> tuple[IdArray, IdArray, npt.NDArray[np.float32]]:
        """Trusted observations of ``ids`` in ``keyframes``: (keyframe position, id, pixel)."""
        out_k, out_id, out_px = [], [], []
        for position, kf in enumerate(keyframes):
            mask = kf.inlier & np.isin(kf.ids, ids, assume_unique=True)
            if np.any(mask):
                out_k.append(np.full(int(mask.sum()), position, np.int64))
                out_id.append(kf.ids[mask])
                out_px.append(kf.pixels[mask])
        if not out_k:
            return np.empty(0, np.int64), np.empty(0, np.int64), np.empty((0, 2), np.float32)
        return np.concatenate(out_k), np.concatenate(out_id), np.concatenate(out_px)

    def pose_covariance(self, keyframe: Keyframe, camera: Camera, sigma_px: float) -> FloatArray:
        """A keyframe pose's covariance given the landmarks it observes (6x6, ``(phi, dt)``).

        The perturbation is camera-frame, ``X_C -> exp(phi) X_C + dt`` (as
        :func:`triangulate.pose_jacobian`).  Each observation's noise is the pixel noise
        plus its landmark's covariance projected (as the pose estimate weighs them);
        observations beyond the chi-square rejection gate are left out.  A keyframe posed on
        few or ill-spread landmarks - a starving map - gets a large covariance: a pose that
        cannot vouch for its orientation to a fraction of the parallax between two
        keyframes must not let that parallax decide a new landmark's depth.
        """
        lm = self.landmarks
        trusted_ids = keyframe.ids[keyframe.inlier]
        rows = lm.rows(trusted_ids, keyframe.segment)
        mapped = rows >= 0
        # A pose the landmarks cannot measure is what the tracker knew of it - wide where
        # only the motion prior spoke, never infinite.  ("Unknown" here refused every new
        # landmark once the map thinned, and a thinned map could never grow back: drone video,
        # 8 s, keyframes posed on bearings with 0-7 landmarks, 0 new landmarks, lost.)
        unknown = keyframe.covariance if keyframe.covariance is not None else np.eye(6) * 1e6
        if np.count_nonzero(mapped) < 6:
            return unknown
        points = lm.means[rows[mapped]]
        seen = points @ keyframe.pose.R.T + keyframe.pose.t
        ahead = seen[:, 2] > 1e-9
        if np.count_nonzero(ahead) < 6:
            return unknown
        seen, pixels = seen[ahead], keyframe.pixels[keyframe.inlier][mapped][ahead]
        cov_points = lm.covariances[rows[mapped]][ahead]
        cov_points = np.where(np.isfinite(cov_points), cov_points, 0.0)
        j_pose = triangulate.pose_jacobian(camera, seen)
        j_point = j_pose[:, :, 3:] @ keyframe.pose.R  # d pixel / d X = d pixel / d X_C R
        noise = sigma_px**2 * np.eye(2) + j_point @ cov_points @ np.transpose(j_point, (0, 2, 1))
        # 2x2 inverses in closed form (thousands per keyframe).
        a, b, d = noise[:, 0, 0], noise[:, 0, 1], noise[:, 1, 1]
        det = a * d - b * b
        inverse_noise = np.empty_like(noise)
        inverse_noise[:, 0, 0], inverse_noise[:, 1, 1] = d / det, a / det
        inverse_noise[:, 0, 1] = inverse_noise[:, 1, 0] = -b / det
        z = seen[:, 2]
        residual = pixels.astype(np.float64) - np.column_stack(
            (camera.fx * seen[:, 0] / z + camera.cx, camera.fy * seen[:, 1] / z + camera.cy)
        )
        weighted = (inverse_noise @ residual[:, :, None])[:, :, 0]
        keep = np.sum(residual * weighted, axis=1) <= CHI2_2DOF_REJECT
        if np.count_nonzero(keep) < 6:
            return unknown
        j_keep = j_pose[keep]
        information = np.tensordot(j_keep, inverse_noise[keep] @ j_keep, axes=([0, 1], [0, 1]))
        eig = np.linalg.eigvalsh(information)
        if not (np.all(np.isfinite(eig)) and eig[0] > 1e-12 * max(eig[-1], 1e-300)):
            return unknown  # singular information (a degenerate view) - no usable covariance
        try:
            covariance = np.linalg.inv(information)
        except np.linalg.LinAlgError:
            return unknown
        return np.asarray(0.5 * (covariance + covariance.T), np.float64)

    def triangulate(
        self,
        candidates: IdArray,
        window: int,
        camera: Camera,
        sigma_px: float,
        min_views: int,
        max_relative_sigma: float,
    ) -> tuple[int, float]:
        """New landmarks from the keyframe views of unmapped tracks (newest ``window`` keyframes).

        A landmark needs ``min_views`` keyframe views and a depth sigma (pixel noise and the
        views' pose uncertainty) within ``max_relative_sigma`` of its depth: the covariance
        is the one criterion of whether a depth is measured.  Fixed parallax rules on top of
        it (1.5 deg; 0.3 deg between the two newest views) were there because the pixel noise
        sat on a 0.5 px clamp and the covariances were too tight; with the noise measured
        from the raw tracks they only starved the map (synthetic phone path: ATE 6.9 % and a
        loss with the gate, 0.7 % without).
        Returns the count created and the median parallax (deg) of the created.
        """
        if candidates.size == 0:
            return 0, float("nan")
        kfs = self.segment_keyframes()[-window:]
        position, ids, pixels = self.observations(kfs, candidates)
        if ids.size == 0:
            return 0, float("nan")
        unique, owner, views = np.unique(ids, return_inverse=True, return_counts=True)
        multi = views[owner] >= min_views
        if not np.any(multi):
            return 0, float("nan")
        unique, owner = np.unique(ids[multi], return_inverse=True)
        rotations = np.stack([kf.pose.R for kf in kfs])[position[multi]]
        translations = np.stack([kf.pose.t for kf in kfs])[position[multi]]
        # The depth gate counts the views' pose uncertainty (each keyframe's, relative to
        # the landmarks it is posed on), not only pixel noise: see ``pose_covariance``.
        involved = np.unique(position[multi])
        pose_cov = np.zeros((len(kfs), 6, 6))
        for k in involved:
            pose_cov[k] = self.pose_covariance(kfs[int(k)], camera, sigma_px)
        estimate = triangulate.estimate_points(
            camera,
            pixels[multi].astype(np.float64),
            rotations,
            translations,
            owner,
            unique.size,
            sigma_px,
            min_views=min_views,
            max_relative_sigma=max_relative_sigma,
            pose_covariances=pose_cov[position[multi]],
        )
        # Parallax: the angle between the rays of the oldest and the newest view (observations
        # are ordered by keyframe).
        centres = np.stack([kf.pose.origin_in_target() for kf in kfs])[position[multi]]
        first = np.unique(owner, return_index=True)[1]
        last = owner.size - 1 - np.unique(owner[::-1], return_index=True)[1]
        safe = np.where(np.isfinite(estimate.means), estimate.means, 0.0)

        def angle(a: IntArray, b: IntArray) -> FloatArray:
            ray_a = safe - centres[a]
            ray_b = safe - centres[b]
            cosine = np.sum(ray_a * ray_b, axis=1) / np.maximum(
                np.linalg.norm(ray_a, axis=1) * np.linalg.norm(ray_b, axis=1), 1e-300
            )
            return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))

        parallax = angle(first, last)
        chosen = np.flatnonzero(estimate.valid)
        means = estimate.means[chosen]
        covariances = estimate.covariances[chosen]
        self.landmarks.insert(
            unique[chosen], means, covariances, self.segment, len(self.keyframes) - 1
        )
        median = float(np.median(parallax[chosen])) if chosen.size else float("nan")
        return int(chosen.size), median

    # ------------------------------------------------------------------ adjustment
    def adjust(
        self, camera: Camera, sigma_px: float, window: int, fixed: int, iterations: int
    ) -> AdjustReport | None:
        """Window bundle adjustment: the newest ``window`` keyframes and their landmarks.

        The newest keyframe is the tracker's anchor and is held fixed with the gauge; the
        rest of the window is optimised.  Up to ``fixed`` older keyframes of the segment that
        observe those landmarks are held fixed too (at least two in total).  The solution
        owns its points: their means and conditional covariances are written back,
        observations it found to be outliers are no longer trusted, and landmarks left with
        fewer than two trusted views are removed.  The final sweep refines the anchor later,
        when observations from later frames constrain it.

        """
        segment = self.segment_keyframes()
        if len(segment) < 3:
            return None
        free_kfs = segment[-window:] if len(segment) > window + 1 else segment[2:]
        older = segment[: len(segment) - len(free_kfs)]
        # A keyframe whose translation is an outlier against the segment's own keyframe
        # steps is a degenerate fit, not the camera.  Held as the anchor anyway, the
        # adjustment conforms the map to it and the far landmarks it triangulates become
        # the scene (house video: the associated landmarks' median depth runs 9 -> 324 over 500
        # frames while the path stays smooth).  So the newest is left
        # free for this solve: the map's own evidence places it, and the tracker adopts
        # the corrected pose.  The bound is the segment's measured step distribution
        # (median + 10 robust sigmas, spread floored at half the median), not a constant.
        self.last_release_newest = False
        if len(segment) >= 9:
            centres = np.asarray([kf.pose.origin_in_target() for kf in segment], np.float64)
            steps = np.linalg.norm(np.diff(centres, axis=0), axis=1)
            history, newest_step = steps[:-1], float(steps[-1])
            median = float(np.median(history))
            mad = float(np.median(np.abs(history - median))) * 1.4826
            limit = median + STEP_OUTLIER_SIGMAS * max(mad, 0.5 * median, 1e-9)
            if newest_step > limit:
                self.last_release_newest = True
        return self._adjust(
            free_kfs,
            older,
            [],
            self.segment,
            camera,
            sigma_px,
            fixed,
            iterations,
            enforce_newest=not self.last_release_newest,
        )

    def refine(
        self,
        camera: Camera,
        sigma_px: float,
        window: int,
        fixed: int,
        iterations: int,
        workers: int = 0,
    ) -> list[AdjustReport]:
        """A sweep of overlapping window adjustments over every segment, oldest first.

        Online, a keyframe is adjusted only while it is among the newest ``window``; the
        sweep lets observations made after it left the window correct it, with fixed
        keyframes on both sides as the gauge.  Memory and time grow linearly with the run
        (one window at a time), unlike one adjustment over every keyframe.

        Segments are independent (the gauge and the landmarks of a window never cross a
        segment), so each segment's sweep runs in its own process when ``workers`` allows:
        the result is the serial result, only the wall time changes.  The windows *within* a
        segment overlap by ``window // 2`` and stay sequential - each window is the next
        one's starting state.  ``workers=0`` picks one process per segment, capped at 8 and
        at the host's CPU count; ``workers=1`` forces the serial sweep.
        """
        step = max(1, window // 2)
        segments = sorted({kf.segment for kf in self.keyframes})
        if workers <= 0:
            workers = min(8, len(segments), os.cpu_count() or 1)
        if workers <= 1 or len(segments) < 2 or not hasattr(os, "fork"):
            return [
                report
                for segment in segments
                for report in self._refine_segment(
                    segment, camera, sigma_px, window, fixed, iterations, step
                )
            ]
        return self._refine_parallel(
            segments,
            camera,
            sigma_px,
            window,
            fixed,
            iterations,
            step,
            min(workers, len(segments)),
        )

    def _refine_segment(
        self,
        segment: int,
        camera: Camera,
        sigma_px: float,
        window: int,
        fixed: int,
        iterations: int,
        step: int,
    ) -> list[AdjustReport]:
        """One segment's sweep (the original body of :meth:`refine`, call for call)."""
        kfs = [kf for kf in self.keyframes if kf.segment == segment]
        reports: list[AdjustReport] = []
        for start in range(2, max(len(kfs) - 1, 2), step):
            free = kfs[start : start + window]
            if len(free) < 2:
                continue
            report = self._adjust(
                free,
                kfs[:start],
                kfs[start + window :],
                segment,
                camera,
                sigma_px,
                fixed,
                iterations,
            )
            if report is not None:
                reports.append(report)
        return reports

    def _refine_parallel(
        self,
        segments: list[int],
        camera: Camera,
        sigma_px: float,
        window: int,
        fixed: int,
        iterations: int,
        step: int,
        workers: int,
    ) -> list[AdjustReport]:
        """Run each segment's sweep in a forked worker; apply the results here, by id.

        A worker only ever touches its own segment's keyframes and landmark rows, so the
        result cannot depend on the number of workers or on completion order.  A worker that
        fails (or dies without answering) leaves its segment untouched in this process: the
        segment is re-run here, unchanged, so the stage always completes with the same map.
        """
        import multiprocessing
        import queue as queue_module
        import time

        context = multiprocessing.get_context("fork")
        tasks = context.Queue()
        results = context.Queue()
        for segment in segments:
            tasks.put(segment)
        processes = [
            context.Process(
                target=_refine_worker,
                args=(self, tasks, results, camera, sigma_px, window, fixed, iterations, step),
                name=f"sightline-refine-{index}",
                daemon=True,
            )
            for index in range(workers)
        ]
        for process in processes:
            process.start()
        by_segment: dict[int, list[AdjustReport]] = {}
        deadline = time.monotonic() + 1800.0
        try:
            while len(by_segment) < len(segments) and time.monotonic() < deadline:
                try:
                    segment, payload = results.get(timeout=1.0)
                except queue_module.Empty:
                    if not any(process.is_alive() for process in processes):
                        break  # every worker is gone: re-run what is missing below
                    continue
                except (EOFError, OSError):
                    break  # the result pipe is gone: re-run what is missing below
                if payload is None:
                    continue  # a failure: re-run its segment below
                self._absorb_refined(segment, payload)
                by_segment[segment] = payload.reports
        finally:
            for process in processes:
                process.join(timeout=5.0)
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=5.0)
        for segment in segments:
            if segment not in by_segment:
                by_segment[segment] = self._refine_segment(
                    segment, camera, sigma_px, window, fixed, iterations, step
                )
        return [report for segment in segments for report in by_segment[segment]]

    def _absorb_refined(self, segment: int, payload: _RefinedSegment) -> None:
        """Write one segment's refined state back (by id, so segment order cannot matter)."""
        for index, pose in payload.poses:
            # The worker already built the Rigid (its construction polarises the rotation);
            # assigning it as is avoids a second SVD, which would move the last bit.  The
            # unpickled arrays are writable; restore the Rigid invariant.
            pose.R.setflags(write=False)
            pose.t.setflags(write=False)
            self.keyframes[index].pose = pose
        for index, inlier in payload.inliers:
            self.keyframes[index].inlier = inlier
        ids, means, covariances = payload.landmarks
        rows = self.landmarks.rows(ids, segment)
        found = rows >= 0
        self.landmarks.means[rows[found]] = means[found]
        self.landmarks.covariances[rows[found]] = covariances[found]
        if payload.removed.size:
            self.landmarks.remove(payload.removed)

    def _adjust(
        self,
        free_kfs: list[Keyframe],
        older: list[Keyframe],
        newer: list[Keyframe],
        segment: int,
        camera: Camera,
        sigma_px: float,
        fixed: int,
        iterations: int,
        hold_newest: bool = True,
        enforce_newest: bool = True,
    ) -> AdjustReport | None:
        if len(older) < 2:
            return None
        landmarks = self.landmarks
        seen: list[IdArray] = []
        for kf in free_kfs:
            rows = landmarks.rows(kf.ids[kf.inlier], segment)
            seen.append(kf.ids[kf.inlier][rows >= 0])
        point_ids = np.unique(np.concatenate(seen)) if seen else np.empty(0, np.int64)
        if point_ids.size == 0:
            return None

        def sharing(candidates: list[Keyframe]) -> list[Keyframe]:
            """The keyframes that observe the window's points: the gauge.

            The gauge must pin the window's *scale*, and scale is pinned by baselines: two
            gauge cameras a baseline ``b`` apart determine a shared point's depth to
            ``z * sigma / (f b)``.  The nearest older keyframes share the points but sit a
            few frames apart, so their baselines are a few percent of the depth and the
            window's scale is free to wander (house video seg 2: -2.7 % per keyframe, map depth
            10^7).  So the gauge is chosen for baseline: the nearest sharing keyframe keeps
            continuity with the previous window's gauge, then each next one is the sharing
            keyframe farthest from those already chosen (farthest-point sampling), up to
            ``fixed``.
            """
            sharing = [
                kf
                for kf in candidates
                if np.any(np.isin(kf.ids[kf.inlier], point_ids, assume_unique=True))
            ]
            if not sharing:
                return []
            centres = [kf.pose.origin_in_target() for kf in sharing]
            found = [sharing[0]]
            chosen = [centres[0]]
            while len(found) < min(fixed, len(sharing)):
                distances = [min(float(np.linalg.norm(c - g)) for g in chosen) for c in centres]
                k = int(np.argmax(distances))
                if k in {sharing.index(f) for f in found}:
                    break
                found.append(sharing[k])
                chosen.append(centres[k])
            return found

        before = sharing(list(reversed(older)))
        after = sharing(newer)
        # Only keyframes that observe the window's points can gauge it.  With fewer than two
        # of them the window's own pose and scale are null directions of the normal matrix.
        # The old fallback fixed the two nearest older keyframes even when they shared
        # *nothing* with the window, so the solver was free to pick any absolute scale while
        # the damping regularised it: converged rescales of -33 % per window, landmark depths
        # revised by 144 %, a map that is not internally consistent.  Fix the window's own
        # oldest keyframes instead - the local geometry is still optimised, and the absolute
        # pose/scale stays the one the tracker measured.
        extra_fixed: list[Keyframe] = []
        if len(before) + len(after) < 2:
            need = 2 - (len(before) + len(after))
            extra_fixed = free_kfs[:need]
            free_kfs = free_kfs[need:]
            if not free_kfs:
                return None
        context = before + after + extra_fixed
        problem_kfs = sorted(context + free_kfs, key=lambda k: k.index)
        context_index = {kf.index for kf in context}
        is_fixed = np.array([kf.index in context_index for kf in problem_kfs], bool)
        position, ids, pixels = self.observations(problem_kfs, point_ids)
        counts = np.bincount(np.searchsorted(point_ids, ids), minlength=point_ids.size)
        usable = point_ids[counts >= 2]
        use = np.isin(ids, usable)
        position, ids, pixels = position[use], ids[use], pixels[use]
        if usable.size == 0:
            return None
        rows = landmarks.rows(usable)
        # Solved about the free cameras' mean centre: the (phi, tau) parameterisation couples
        # rotation and translation through |t|, so far from the map origin it would degrade.
        origin = np.mean([kf.pose.origin_in_target() for kf in free_kfs], axis=0)
        pixel_rows = ids.size
        depth_at, depth_ids, depth_log, depth_weight = self._depth_rows(
            problem_kfs, usable, sigma_px
        )
        problem = problem_from_poses(
            [
                Rigid(kf.pose.source, kf.pose.target, kf.pose.R, kf.pose.t + kf.pose.R @ origin)
                for kf in problem_kfs
            ],
            is_fixed,
            landmarks.means[rows] - origin,
            np.concatenate([position, depth_at]),
            np.searchsorted(usable, np.concatenate([ids, depth_ids])),
            np.concatenate([pixels.astype(np.float64), np.zeros((depth_ids.size, 2))]),
            np.concatenate([np.full(pixel_rows, np.nan), depth_log]),
            np.concatenate([np.ones(pixel_rows), depth_weight]),
        )
        solution = solve_window(problem, camera, sigma_px, iterations=iterations)
        if solution.accepted and not solution.converged:
            # The budget ran out, not the geometry: give the solve the room to reach its
            # optimum.  The result is applied either way; refusing an unconverged window
            # left the map uncorrected while tracking went on, and the tracker then had to
            # follow a map the adjustment never touched.
            retry = solve_window(problem, camera, sigma_px, iterations=2 * iterations)
            if retry.accepted and retry.converged:
                solution = retry
        newest = free_kfs[-1]
        if not solution.accepted:
            return AdjustReport(False, len(free_kfs), int(usable.size), int(ids.size))
        # Back to the map's own frame.
        solution, problem = (
            replace(
                solution,
                translations=solution.translations
                - np.einsum("pij,j->pi", solution.rotations, origin),
                points=solution.points + origin,
            ),
            replace(
                problem,
                translations=problem.translations
                - np.einsum("pij,j->pi", problem.rotations, origin),
                points=problem.points + origin,
            ),
        )
        # The newest keyframe is the tracker's anchor: a solve may refine it, but a move
        # beyond ``REFUSE_NEWEST_SHIFT`` of its own depth is the weak-direction slide, not a
        # measurement.  Hold it and re-solve the map behind it; refusing the whole window
        # instead left the map uncorrected (and a held solve is what the baseline measured).
        newest_at = problem_kfs.index(newest)
        if hold_newest and enforce_newest and problem.free[newest_at] and len(free_kfs) > 1:
            centre_new = -solution.rotations[newest_at].T @ solution.translations[newest_at]
            shift_new = float(np.linalg.norm(centre_new - newest.pose.origin_in_target()))
            seen_newest = np.isin(usable, newest.ids[newest.inlier])
            z = (
                solution.points[seen_newest] @ solution.rotations[newest_at].T
                + solution.translations[newest_at]
            )[:, 2]
            z = z[z > 0.0]
            depth_new = float(np.median(z)) if z.size else float("nan")
            if depth_new > 0.0 and shift_new / depth_new > REFUSE_NEWEST_SHIFT:
                return self._adjust(
                    free_kfs[:-1],
                    older,
                    [*newer, newest],
                    segment,
                    camera,
                    sigma_px,
                    fixed,
                    iterations,
                    hold_newest=False,
                )
        before_newest = newest.pose
        for k, kf in enumerate(problem_kfs):
            if problem.free[k]:
                kf.pose = Rigid(
                    rigid.LOCAL_FRAME_ID,
                    kf.frame_id,
                    solution.rotations[k],
                    solution.translations[k],
                )
        landmarks.means[rows] = solution.points
        covariances = _point_covariances(problem, solution, camera, sigma_px)
        # A covariance that is not finite means the normal matrix was singular: the window
        # does not determine that point at all.  It is not a landmark with a large error, it
        # is not a landmark - keeping it with a sentinel (eye * 1e6) put points at 10^5-10^6
        # map units into the map and the sparse output, dominating every bounding box.
        undetermined = ~np.all(np.isfinite(covariances.reshape(-1, 9)), axis=1)
        landmarks.covariances[rows] = np.where(
            undetermined[:, None, None], np.eye(3)[None], covariances
        )
        # A depth the solve found to be an outlier (a keypoint on a depth edge) is no
        # measurement of that keypoint: it is not offered again.
        for k, bad in zip(
            depth_at[~solution.inliers[pixel_rows:]],
            depth_ids[~solution.inliers[pixel_rows:]],
            strict=True,
        ):
            kf = problem_kfs[int(k)]
            assert kf.depth is not None
            kf.depth[np.searchsorted(kf.ids, bad)] = np.nan
        solution = replace(solution, inliers=solution.inliers[:pixel_rows])
        # Persist the outlier decision on the keyframes' observations.
        outlier = ~solution.inliers
        if np.any(outlier):
            for k, kf in enumerate(problem_kfs):
                bad = ids[outlier & (position == k)]
                if bad.size:
                    kf.inlier[np.isin(kf.ids, bad)] = False
        trusted = np.bincount(
            np.searchsorted(usable, ids),
            weights=solution.inliers.astype(float),
            minlength=usable.size,
        )
        landmarks.remove(usable[(trusted < 2) | undetermined])
        # The newest keyframe's own scene depth: the points it observes (a forward-moving
        # camera has most of the window's points behind it).
        seen_newest = np.isin(usable, newest.ids[newest.inlier])
        z = (solution.points[seen_newest] @ newest.pose.R.T + newest.pose.t)[:, 2]
        z = z[z > 0]
        depth = float(np.median(z)) if z.size else float("nan")
        shift = float(
            np.linalg.norm(newest.pose.origin_in_target() - before_newest.origin_in_target())
        )
        return AdjustReport(
            True,
            len(free_kfs),
            int(usable.size),
            int(ids.size),
            int(np.count_nonzero(outlier)),
            solution.rms_residual_px,
            solution.median_residual_px,
            shift / depth if depth > 0 else float("nan"),
            solution.converged,
        )

    def _depth_rows(
        self, keyframes: list[Keyframe], ids: IdArray, sigma_px: float
    ) -> tuple[IdArray, IdArray, FloatArray, FloatArray]:
        """The depth model's measurements of ``ids`` in ``keyframes``: (keyframe position, id,
        log depth, weight in pixel-residual units).

        An image's depths share that image's scale error, which no number of points in it
        averages away.  Treating its ``n`` depths as independent with the variance
        ``sigma_point^2 + n sigma_image^2`` gives the image's scale exactly the information
        it has (``1 / sigma_image^2`` for large ``n``) and never more than the joint
        Gaussian's in any direction - the points' relative depths, which the model knows
        better, are left to the reprojection, which knows them better still.
        """
        nothing = (np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0), np.empty(0))
        if self.depth_sigma is None:
            return nothing
        within, between = self.depth_sigma
        at, found, measured, weight = [], [], [], []
        for position, kf in enumerate(keyframes):
            if kf.depth is None:
                continue
            mask = kf.inlier & np.isfinite(kf.depth) & np.isin(kf.ids, ids, assume_unique=True)
            count = int(np.count_nonzero(mask))
            if not count:
                continue
            at.append(np.full(count, position, np.int64))
            found.append(kf.ids[mask])
            measured.append(kf.depth[mask].astype(np.float64))
            weight.append(np.full(count, sigma_px / np.sqrt(within**2 + count * between**2)))
        if not at:
            return nothing
        return (
            np.concatenate(at),
            np.concatenate(found),
            np.concatenate(measured),
            np.concatenate(weight),
        )

    # ------------------------------------------------------------------ the path
    def final_path(self) -> dict[int, Rigid]:
        """Every posed frame at the map's final keyframe poses.

        A frame is stored relative to its keyframe, so it moves with every correction of
        that keyframe.  The discrepancy between the chain measured through an interval and
        the adjusted next keyframe is spread along the interval on the SE(3) geodesic, so a
        keyframe correction never shows as a step in the path.

        The path is the run's end: retired landmarks return to the working set here too, so
        the outputs written after it (the sparse map) hold every landmark.
        """
        poses: dict[int, Rigid] = {kf.frame_id: kf.pose for kf in self.keyframes}
        path = self.path
        by_keyframe: dict[int, list[int]] = {}
        for k, index in enumerate(path.keyframe):
            by_keyframe.setdefault(index, []).append(k)
        for index, entries in by_keyframe.items():
            anchor = self.keyframes[index]
            following = self.keyframes[index + 1] if index + 1 < len(self.keyframes) else None
            twist: FloatArray | None = None
            span = 1.0
            if following is not None and following.measured is not None:
                chain_end = following.measured.compose(anchor.pose)
                rotation = following.pose.R @ chain_end.R.T
                translation = following.pose.t - rotation @ chain_end.t
                twist = rigid.se3_log(rotation, translation)
                span = float(max(following.frame_id - anchor.frame_id, 1))
            for k in entries:
                frame_id = path.frames[k]
                rt = path.relative[k]
                pose_r = rt[:, :3] @ anchor.pose.R
                pose_t = rt[:, :3] @ anchor.pose.t + rt[:, 3]
                if twist is not None:
                    fraction = float(frame_id - anchor.frame_id) / span
                    cr, ct = rigid.se3_exp(fraction * twist)
                    pose_r, pose_t = cr @ pose_r, cr @ pose_t + ct
                poses[frame_id] = Rigid(rigid.LOCAL_FRAME_ID, frame_id, pose_r, pose_t)
        return poses


@dataclass
class _RefinedSegment:
    """One segment's swept state, sent from a refine worker to the parent."""

    reports: list[AdjustReport]
    poses: list[tuple[int, Rigid]]  # keyframe index, pose as the worker left it
    inliers: list[tuple[int, BoolArray]]  # keyframe index, its outlier mask
    landmarks: tuple[IdArray, FloatArray, FloatArray]  # ids, means, covariances (post-removal)
    removed: IdArray


def _refine_worker(
    the_map: Map,
    tasks: Any,
    results: Any,
    camera: Camera,
    sigma_px: float,
    window: int,
    fixed: int,
    iterations: int,
    step: int,
) -> None:
    """One refine process: take segments until the queue is empty, send each swept state.

    NumPy only.  The child inherits the parent's CUDA context through fork and must never
    touch it, so nothing here imports or calls torch on a device.  The BLAS thread count is
    inherited unchanged: changing it changes the summation order of the window solve and
    with it the last bits of the result, and the serial and parallel paths must agree
    exactly (measured: the same thread count in a forked child is bit-identical).
    """
    import queue as queue_module

    while True:
        try:
            segment = tasks.get_nowait()
        except queue_module.Empty:
            return
        try:
            before = the_map.landmarks.ids[the_map.landmarks.segment == segment].copy()
            reports = the_map._refine_segment(
                segment, camera, sigma_px, window, fixed, iterations, step
            )
            rows = np.flatnonzero(the_map.landmarks.segment == segment)
            after = the_map.landmarks.ids[rows]
            payload = _RefinedSegment(
                reports,
                [(kf.index, kf.pose) for kf in the_map.keyframes if kf.segment == segment],
                [(kf.index, kf.inlier) for kf in the_map.keyframes if kf.segment == segment],
                (
                    after.copy(),
                    the_map.landmarks.means[rows].copy(),
                    the_map.landmarks.covariances[rows].copy(),
                ),
                np.setdiff1d(before, after, assume_unique=True),
            )
            results.put((segment, payload))
        except BaseException:  # a worker failure must not lose the stage (parent re-runs)
            results.put((segment, None))


def smooth_path(
    poses: dict[int, Rigid],
    information: dict[int, FloatArray],
    segments: dict[int, int],
    keyframes: set[int],
) -> tuple[dict[int, Rigid], dict[str, float]]:
    """Fixed-interval smoothing of a path: each frame's image measurement and a motion model.

    Over every stretch of consecutive frames of one segment, the corrections ``(psi, dc)`` -
    a world-frame rotation and a centre shift of each pose - minimise

        sum_i x_i' L_i x_i  +  sum_i |a_i + second difference of x|^2 / q

    where ``L_i`` is the frame's PnP information (its measured precision) and ``a_i`` the
    path's second difference: a constant-velocity model whose acceleration noise ``q`` is
    measured from the path itself (the variance of its second differences minus what the
    measurement noise explains).  Keyframes, adjusted by bundle adjustment, count ten
    typical frames.  One banded linear solve per stretch.
    """
    from scipy import sparse
    from scipy.sparse.linalg import spsolve

    out = dict(poses)
    stats = {"stretches": 0.0, "frames": 0.0, "shift_ratio": float("nan"), "turn_deg": float("nan")}
    frames = np.array(sorted(poses), np.int64)
    if frames.size < 5:
        return out, stats
    seg = np.array([segments.get(int(f), 0) for f in frames])
    breaks = np.flatnonzero((np.diff(frames) != 1) | (np.diff(seg) != 0)) + 1
    shifts, turns = [], []
    for run in np.split(frames, breaks):
        n = run.size
        if n < 5:
            continue
        rotations = np.stack([poses[int(f)].R for f in run])  # R_cl
        centres = np.stack([poses[int(f)].origin_in_target() for f in run])
        info = np.zeros((n, 6, 6))
        known = np.zeros(n, bool)
        for k, f in enumerate(run):
            lam = information.get(int(f))
            if lam is None:
                continue
            # (phi, dc) -> (psi, dc) with phi = -R_cl psi (world-frame rotation).
            lam_c = lam
            b = np.zeros((6, 6))
            b[:3, :3] = -rotations[k]
            b[3:, 3:] = np.eye(3)
            info[k] = b.T @ lam_c @ b
            known[k] = np.all(np.isfinite(info[k]))
        if np.count_nonzero(known) < 3:
            continue
        typical = np.median(info[known], axis=0)
        for k, f in enumerate(run):
            if int(f) in keyframes:
                # Twice, not ten times: the keyframe pose is better measured, but ten times
                # pinned the very corrections the smoother exists to remove.
                info[k] = 2.0 * typical
            elif not known[k]:
                info[k] = typical
        # Path second differences (centre, and world-frame rotation increments).
        world = np.transpose(rotations, (0, 2, 1))  # R_lc
        increments = np.array([rigid.so3_log(world[k + 1] @ world[k].T) for k in range(n - 1)])
        accel_c = centres[2:] - 2.0 * centres[1:-1] + centres[:-2]
        accel_r = increments[1:] - increments[:-1]
        cov = np.linalg.inv(info + 1e-12 * np.eye(6))
        noise_r = float(np.mean(np.trace(cov[:, :3, :3], axis1=1, axis2=2)) / 3.0)
        noise_c = float(np.mean(np.trace(cov[:, 3:, 3:], axis1=1, axis2=2)) / 3.0)
        # Method of moments: the second difference of the path has variance 3 q + 6 noise
        # per frame (three axes).  The pose covariance already carries the measured residual
        # inflation (see the information stored per frame), so whatever second-difference
        # energy it does not explain is the camera's own acceleration.
        observed_c = float(np.mean(np.sum(accel_c**2, axis=1))) / 3.0
        observed_r = float(np.mean(np.sum(accel_r**2, axis=1))) / 3.0
        # q = observed - 6 noise: what the measurement covariance does not explain is the
        # camera's acceleration.  The covariance is optimistic in some directions and
        # pessimistic in others, so it may explain at most half of what is observed; when it
        # explains all of it, q = 0 forces constant velocity and a long, slow turn is
        # straightened (synthetic 600 frames: ATE 0.2 % -> 8.4 %, path 0.95x).  Half the
        # observed energy is the floor, not a scene constant: it leaves the data's own
        # acceleration in the model.
        q_c = max(observed_c - 6.0 * noise_c, 0.5 * observed_c, 1e-24)
        q_r = max(observed_r - 6.0 * noise_r, 0.5 * observed_r, 1e-24)
        if not (np.isfinite(q_c) and np.isfinite(q_r)):
            continue
        # Normal equations: block-diagonal data term + D' W D for the second differences.
        index = np.arange(n)
        data = sparse.bsr_matrix((info, index, np.arange(n + 1)), shape=(6 * n, 6 * n))
        second = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n), format="csr")
        pick_r = sparse.csr_matrix(np.hstack((np.eye(3), np.zeros((3, 3)))))
        pick_c = sparse.csr_matrix(np.hstack((np.zeros((3, 3)), np.eye(3))))
        d_r = sparse.kron(second, pick_r, format="csr")
        d_c = sparse.kron(second, pick_c, format="csr")
        matrix = (data + (d_r.T @ d_r) / q_r + (d_c.T @ d_c) / q_c).tocsc()
        rhs = -(d_r.T @ accel_r.reshape(-1)) / q_r - (d_c.T @ accel_c.reshape(-1)) / q_c
        x = np.asarray(spsolve(matrix, rhs)).reshape(n, 6)
        if not np.all(np.isfinite(x)):
            continue
        for k, f in enumerate(run):
            r_lc = rigid.so3_exp(x[k, :3][None])[0] @ world[k]
            centre = centres[k] + x[k, 3:]
            r_cl = r_lc.T
            out[int(f)] = Rigid(rigid.LOCAL_FRAME_ID, int(f), r_cl, -r_cl @ centre)
        step = float(np.median(np.linalg.norm(np.diff(centres, axis=0), axis=1)))
        shifts.append(np.linalg.norm(x[:, 3:], axis=1) / max(step, 1e-12))
        turns.append(np.degrees(np.linalg.norm(x[:, :3], axis=1)))
        stats["stretches"] += 1.0
        stats["frames"] += float(n)
    if shifts:
        stats["shift_ratio"] = float(np.median(np.concatenate(shifts)))
        stats["turn_deg"] = float(np.median(np.concatenate(turns)))
    return out, stats


def _point_covariances(
    problem: object, solution: WindowSolution, camera: Camera, sigma_px: float
) -> FloatArray:
    """Conditional covariances ``sigma^2 (sum J^T J)^-1`` of the adjusted points (inliers)."""
    from .adjust import _inverse3, _linearize

    assert hasattr(problem, "obs_point")
    _, _, j_point, _ = _linearize(
        problem,  # type: ignore[arg-type]
        solution.rotations,
        solution.translations,
        solution.points,
        camera,
    )
    assert j_point is not None
    weight = solution.inliers.astype(float)
    info = np.einsum("o,oki,okj->oij", weight, j_point, j_point)
    blocks = np.zeros((solution.points.shape[0], 3, 3))
    np.add.at(blocks, problem.obs_point, info)
    covariance = sigma_px**2 * _inverse3(blocks + 1e-12 * np.eye(3))
    # Non-finite entries are returned as they are: the caller drops those points (the window
    # does not determine them).  Substituting a sentinel kept them in the map.
    return np.asarray(covariance, np.float64)


__all__ = [
    "AdjustReport",
    "Keyframe",
    "Landmarks",
    "Map",
    "PathRecord",
    "smooth_path",
]
