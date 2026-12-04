"""One synchronous owner of frame transitions, map revisions and evidence.

Local frame and gauge
---------------------
L is the camera frame of the first bootstrap image: origin (0, 0, 0), x right,
y down, z forward.  The first accepted baseline has length one map unit.  Every
pose is ``T_CL``; every map quantity is in L.  The voxel edge is fixed for the
session at bootstrap as ``voxel_size_ratio`` times the median bootstrap depth.

Transition per frame
--------------------
1. Front end: LK association seeded by each track's last image velocity and
   re-measured against its keyframe template; forward/backward gates; map-guided
   re-acquisition of landmarks whose tracks were lost; replenishment by predicted
   corner precision.
2. Initialisation: two-view essential geometry between a reference frame and the
   current one (parallax, planarity, cheirality and point-quality gates).
3. Tracking: covariance-aware PnP on tracked landmarks, competed against the
   constant-velocity prediction; accepted with enough Mahalanobis inliers, image
   coverage and a plausible deviation from the prediction.  Associations beyond
   the 99.9 % removal quantile lose their landmark and their track.
4. Keyframe (DSO-style criteria, plus weak tracking): original observations are
   kept in a per-frame history; landmarks are created from all views of unmapped
   tracks (>= 3, chi-square tested), a local window is adjusted with older
   keyframes fixed, every landmark in the horizon is refit from its original
   pixels and a map revision is published.
5. Loss: rejected frames carry no pose and leave the map untouched.  After
   ``reinit_after_lost`` consecutive rejections the estimator re-initialises a
   new map segment from two-view geometry and joins it to L with the
   constant-velocity prediction (pose of the first view, length of the first
   baseline).  That join is a bridge, not a measurement; segments are labelled.

Evidence accounting
-------------------
Each keyframe owns one ray batch: its landmark endpoints plus (optionally) dense
samples from the pair (partner keyframe, keyframe) of the same segment, the partner
being the newest retained keyframe with a useful baseline.  A batch
is a pure function of original pixels and current poses.  Once its poses can no
longer change (older than the free BA window) it is fused once into the committed
grid; batches of still-adjustable keyframes are recomputed at every revision and
added to a copy, so a BA correction moves surfaces without duplicates.  Landmark
endpoints are taken at commit time; later refits of a committed landmark update
the landmark table but not the committed voxels.

A replay of the same frames reproduces the same result: OpenCV's RANSAC (PnP, essential
matrix, homography) draws from a fixed internal state whatever ``cv2.setRNGSeed`` is given
(measured on OpenCV 5.1: one outcome over twelve seeds at 60 % outliers and 30 iterations),
and this package's own samplers are seeded by frame id plus ``Config.seed``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.spatial import cKDTree

from . import (
    closure,
    dense,
    epipolar,
    loop,
    mapping,
    motion,
    pnp,
    relocalize,
    structure,
    tracks,
    twoview,
)
from .camera import Camera
from .coast import MotionModel
from .frames import Config, Frame, MapState, Snapshot, Status, TrackView
from .keyframes import Keyframe, KeypointCache
from .landmarks import LandmarkStore
from .revisits import Revisits
from .rigid import LOCAL_FRAME_ID, Rigid
from .trajectory import FrameTracks, Trajectory

FloatArray = npt.NDArray[np.float64]
IdArray = npt.NDArray[np.int64]
# Per keyframe index: the poses its keypoints were triangulated at, the points, covariances.
BoolArray = npt.NDArray[np.bool_]
PointArray = npt.NDArray[np.float32]
Image = npt.NDArray[np.uint8]
RAYLEIGH_MEDIAN = float(np.sqrt(2.0 * np.log(2.0)))  # median of |r| / sigma for 2D Gaussian r


@dataclass(frozen=True, slots=True)
class _Reference:
    """Two-view initialisation reference: a frame's tracks and image."""

    frame_id: int
    ids: IdArray
    pixels: FloatArray
    image: Image


class Estimator:
    """Frame-driven local visual mapper: ``step(Frame) -> Snapshot``."""

    def __init__(self, config: Config | None = None) -> None:
        # ``config`` is the effective configuration: its ``pixel_sigma_px`` is the
        # measurement-derived tracking noise (bootstrap two-view residuals), refreshed by
        # the accepted-frame innovation and bounded by ``_sigma_prior``; ``base_config``
        # keeps the caller's values and supplies every other setting.
        self.base_config = config or Config()
        self.config = self.base_config
        # Upper bound for the measured pixel sigma: the two-view epipolar noise measured
        # at bootstrap (tracking noise only).  The configured value is the fallback when a
        # session never measures it.
        self._sigma_prior = self.base_config.pixel_sigma_px
        self._camera: Camera | None = None
        self._last_id: int | None = None
        self._last_time: float | None = None
        # front end
        self._prev_image: Image | None = None
        self._live = tracks.LiveTracks()
        self._intensity_sigma = self.config.initial_intensity_sigma
        # initialisation
        self._ref: _Reference | None = None
        # map
        self._landmarks = LandmarkStore()
        self._trajectory = Trajectory()
        self._kf_images: dict[int, Image] = {}
        self._segment = 0
        self._placed = frozenset({0})  # segments in the frame and unit of the first
        self._revisits = Revisits()
        self._placing = False  # the current segment is to be placed by its revisits
        self._surface_stale = False  # keyframes moved since the surface was last derived
        self._surface_built = 0  # keyframes it was derived from
        self._unit_start = 0  # first entry of ``_depths`` in the current segment's unit
        self._keypoint_cache: KeypointCache = {}  # relocalisation's map points per keyframe
        self._surface = mapping.SurfaceMap()
        # tracking
        self._motion = MotionModel()
        self._lost = 0
        self._prev_id: int | None = None
        self._depths: list[float] = []  # median landmark range of every posed frame
        # Measured angular error of the image pose against the local-BA consensus (rad).
        # Seeded at zero: the run learns it from its own keyframes within a few keyframes.
        # this frame's pose update per landmark track: (ids, prior pixels, posterior pixels)
        self._pose_update: tuple[IdArray, FloatArray, FloatArray] | None = None

    # ================================================================== public
    def step(self, frame: Frame) -> Snapshot:
        """Consume one frame exactly once and return an immutable result."""
        if not isinstance(frame, Frame):
            raise TypeError("step expects a Frame")
        self._validate(frame)
        self._camera = self._camera or frame.camera
        self._prev_id = self._last_id
        self._last_id, self._last_time = frame.frame_id, frame.timestamp_s
        diag: dict[str, float] = {}
        self._pose_update = None
        if self._prev_image is not None:
            self._associate(frame.image, diag)
        prior = None
        placement = None
        if self._trajectory.keyframes and self._lost > 0:
            placement = relocalize.relocalize(
                frame,
                self._trajectory.keyframes,
                self._keypoint_cache,
                self._landmarks,
                self._live.ids,
                self._live.points,
                self._cam(),
                self.config,
                diag,
            )
            if placement is not None:
                # The matched landmarks become this frame's tracks, under their own ids, so PnP
                # measures the pose against the very points the map already holds.  The motion
                # model has no say: after a loss its position is dead reckoning in a unit that
                # may be unmeasured (it once vetoed 26 verified placements).
                prior = placement.pose
                self._reidentify(placement.tracks, placement.ids)
                diag["relocalized"] = 1.0
        if self._trajectory.keyframes and (
            prior is not None or self._prediction(frame.frame_id) is not None
        ):
            self._reacquire(frame, diag, prior)
        self._replenish(frame.image, diag)
        self._prev_image = frame.image
        if self._live.ids.size == 0:
            return self._snap(frame, Status.NO_FEATURES, None, "no trackable features", diag)
        if not self._trajectory.keyframes:
            return self._initialize(frame, diag, bridge=False)
        snapshot = self._track(frame, diag, prior)
        if not snapshot.accepted and snapshot.pose is None:
            # The frame has no *measurement*, but the state estimate does not vanish: the
            # posterior under the motion prior is still the prior's mean (the compounded
            # prediction), and that is what the camera physically did.  Recording it keeps
            # the trajectory continuous through a loss instead of leaving a hole that reads
            # as a teleport between the surrounding poses.  It commits no landmark, no
            # keyframe and no map evidence; ``provisional`` marks it and availability is
            # counted from status, so the two kinds of pose can never be confused.
            # This covers every rejection path, including the frames spent re-initialising
            # a segment, which is where the long holes lived (135 of 169 frames of the
            # longest loss on a test recording).
            #
            prediction = self._prediction(frame.frame_id)
            if prediction is not None:
                snapshot = replace(
                    snapshot,
                    pose=prediction,
                    provisional=True,
                    diagnostics=tuple(
                        sorted(
                            (
                                *snapshot.diagnostics,
                                ("provisional", 1.0),
                                ("pose_prior_share", 1.0),
                            )
                        )
                    ),
                )
                # A coasted frame's pose is a direction chain with a prior length; it is good enough
                # to carry the *path*, not to triangulate on.  Measured over 1,000 frames of a test
                # recording: allowing keyframes and recorded observations here turned two segments
                # into one and improved the far field (0.054/0.564) and the joint gate (0.880
                # against 0.767), but the coasted keyframes moved 2.9 map units in one frame (25x
                # the local median, against 10.7x without them).  The step *length* is the weak link
                # - it comes from the last measured step, and the direction alone cannot supply it -
                # so structure triangulated here inherits that error.  Path only; the map is
                # extended where a pose is measured.
        if prior is not None and snapshot.accepted:
            assert snapshot.pose is not None  # an accepted frame always has its pose
            assert placement is not None
            if placement.segment != self._segment:
                # Tracking accepted a pose placed against another segment's map: recorded
                # for the global stage (``closure.apply_regauges``); nothing changes here.
                first = len(self._trajectory.keyframes) - int(snapshot.keyframe)
                self._trajectory.regauged += ((first, placement.segment),)
                # From here the segment is in two frames: no one similarity places it.
                self._placing = False
            # The velocity across a loss is unknown (the last pose before it may be many
            # frames old and in a drifted frame): continue from rest, not extrapolating.
            self._motion.restart(frame.frame_id, snapshot.pose)
        return snapshot

    @property
    def map_state(self) -> MapState:
        return self._surface.state

    # ================================================================ helpers
    def _validate(self, frame: Frame) -> None:
        if self._last_id is not None and frame.frame_id <= self._last_id:
            raise ValueError(f"frame_id must increase: {frame.frame_id} after {self._last_id}")
        if self._last_time is not None and frame.timestamp_s <= self._last_time:
            raise ValueError(f"timestamp must increase: {frame.timestamp_s} <= {self._last_time}")
        if self._camera is not None and frame.camera != self._camera:
            raise ValueError("calibration or processed image size changed during the session")

    def _cam(self) -> Camera:
        if self._camera is None:
            raise RuntimeError("estimator has no camera yet")
        return self._camera

    def _snap(
        self,
        frame: Frame,
        status: Status,
        pose: Rigid | None,
        reason: str,
        diag: dict[str, float],
        keyframe: bool = False,
        inlier_ids: IdArray | None = None,
        provisional: bool = False,
    ) -> Snapshot:
        diag.setdefault("revision", float(self._surface.state.revision))
        diag.setdefault("landmarks", float(self._surface.state.landmarks.count))
        diag["tracks"] = float(self._live.ids.size)
        diag["segment"] = float(self._segment)
        predicted = np.full((self._live.ids.size, 2), np.nan, np.float32)
        reprojected = np.full((self._live.ids.size, 2), np.nan, np.float32)
        if self._pose_update is not None:
            update_ids, prior_px, posterior_px = self._pose_update
            order = np.argsort(update_ids, kind="stable")
            at = np.searchsorted(update_ids[order], self._live.ids)
            at = np.clip(at, 0, max(update_ids.size - 1, 0))
            found = (
                update_ids[order][at] == self._live.ids
                if update_ids.size
                else np.zeros(self._live.ids.size, bool)
            )
            predicted[found] = prior_px[order][at[found]]
            reprojected[found] = posterior_px[order][at[found]]
        view = TrackView(
            ids=self._live.ids,
            pixels=self._live.points,
            mapped=self._landmarks.contains(self._live.ids),
            inlier=np.isin(self._live.ids, inlier_ids)
            if inlier_ids is not None
            else np.zeros(self._live.ids.size, bool),
            predicted=predicted,
            reprojected=reprojected,
        )
        return Snapshot(
            frame_id=frame.frame_id,
            timestamp_s=frame.timestamp_s,
            status=status,
            pose=pose,
            map=self._surface.state,
            keyframe=keyframe,
            # A diagnostic is a measurement: a value that could not be measured is
            # absent, never NaN (NaN would be a number-shaped non-answer downstream).
            diagnostics=tuple(
                sorted((key, value) for key, value in diag.items() if np.isfinite(value))
            ),
            reason=reason,
            tracks=view,
            provisional=provisional,
        )

    @staticmethod
    def _greys(image: Image, pixels: npt.ArrayLike) -> FloatArray:
        px = np.asarray(pixels, np.float64).reshape(-1, 2)
        x = np.clip(np.rint(px[:, 0]).astype(np.int64), 0, image.shape[1] - 1)
        y = np.clip(np.rint(px[:, 1]).astype(np.int64), 0, image.shape[0] - 1)
        return image[y, x].astype(np.float64) / 255.0

    # =============================================================== front end
    def _associate(self, image: Image, diag: dict[str, float]) -> None:
        assert self._prev_image is not None
        cam = self._cam()
        before = self._live.points
        predicted = (self._live.points + self._live.velocity).astype(np.float64)
        prior = (
            self._prediction(self._last_id)
            if self._trajectory.keyframes and self._last_id is not None
            else None
        )
        if prior is not None:
            # Mapped tracks are seeded at their landmark's projection through the predicted pose
            # (VINS-Fusion style); unmapped ones keep their last image velocity.
            rows = self._landmarks.rows(self._live.ids)
            mapped = np.flatnonzero(rows >= 0)
            projected, front = cam.project_safe(prior.apply(self._landmarks.means[rows[mapped]]))
            predicted[mapped[front]] = projected[front]
        result = tracks.track(
            self._prev_image, image, self._live.points, cam, self.config, predicted
        )
        valid = result.valid
        measured = result.points.copy()
        templated = valid & np.all(np.isfinite(self._live.template_px), axis=1)
        last_kf_image = (
            self._kf_images.get(self._trajectory.keyframes[-1].frame_id)
            if self._trajectory.keyframes
            else None
        )
        realigned = 0
        if last_kf_image is not None and np.any(templated):
            index = np.flatnonzero(templated)
            aligned, ok = tracks.align_to_reference(
                last_kf_image,
                image,
                self._live.template_px[index],
                measured[index],
                cam,
                self.config,
            )
            measured[index[ok]] = aligned[ok]
            realigned = int(np.count_nonzero(ok))
        self._live.moved(measured, valid)
        # Rotation between the two frames from the very tracks the LK step verified
        # (forward-backward-checked): nearly free, and the only rotation measurement
        # that keeps working while the pose is lost.  Keyed by the earlier frame.
        if self._trajectory.keyframes and self._prev_id is not None and self._last_id is not None:
            measured_step = epipolar.rotation_from_tracks(
                before[valid],
                self._live.points,
                cam,
                max(2.0, 2.0 * self.config.pixel_sigma_px),
                np.random.default_rng(int(self._last_id) + self.config.seed),
            )
            if measured_step is not None:
                self._motion.steps[int(self._prev_id)] = measured_step[0]
                diag["gyro_tracks"] = float(measured_step[1])
            if self._lost > 0 and measured_step is not None:
                # Coasting through a loss instead of starting a segment (measured on the whole
                # test recording: one extra segment instead of eight).
                # The pose is lost but the tracks are still measured bearings: with the
                # rotation already measured, the epipolar constraint gives the direction
                # the camera moved (and the essential matrix only when that degenerates).
                # Store it; ``_prediction`` chains these through the loss.
                direction = epipolar.translation_direction(
                    measured_step[0],
                    before[valid],
                    self._live.points,
                    cam,
                )
                if direction is None:
                    essential = epipolar.essential_motion(
                        before[valid],
                        self._live.points,
                        cam,
                        max(2.0, 2.0 * self.config.pixel_sigma_px),
                    )
                    if essential is not None:
                        direction = essential[1]
                if direction is not None:
                    self._motion.increments[int(self._prev_id)] = direction
                    diag["coast_increment"] = 1.0
        if np.isfinite(
            result.photometric_sigma
        ):  # exponential smoothing: a stable gate over frames
            self._intensity_sigma = 0.8 * self._intensity_sigma + 0.2 * result.photometric_sigma
        if self._prev_id is not None and self._live.velocity.size:
            self._motion.flows[int(self._prev_id)] = float(
                np.median(np.linalg.norm(self._live.velocity, axis=1))
            )
        diag.update(
            {
                "tracked": float(np.count_nonzero(valid)),
                # Share of the previous frame's tracks this frame could still measure.  A
                # defocused frame loses most of them even though its smooth LK residuals
                # look small (blur lowers the photometric noise, so the detector's
                # sigma floor accepts blurred blobs as precise corners); a frame that is
                # sharp but has run out of mapped landmarks keeps them.
                "track_survival": float(np.count_nonzero(valid)) / max(before.shape[0], 1),
                "lost_status": float(result.rejected_status),
                "lost_round_trip": float(result.rejected_round_trip),
                "lost_outside": float(result.rejected_outside),
                "lost_duplicate": float(result.rejected_duplicate),
                "template_realigned": float(realigned),
                "intensity_sigma_grey": self._intensity_sigma * 255.0,
            }
        )

    def _reacquire(self, frame: Frame, diag: dict[str, float], prior: Rigid | None = None) -> None:
        """Map-guided search: re-find untracked landmarks seen by recent keyframes.

        Each such landmark is projected through the motion-model pose; the template
        of the newest retained keyframe that observed it is aligned to the current
        image, seeded at the projection, and must pass the unseeded forward/backward
        test.  Recovered tracks keep the landmark ID.
        """
        if prior is None:
            prior = self._prediction(frame.frame_id)
        assert prior is not None
        cam = self._cam()
        found_total = 0
        considered = 0
        in_view = 0
        aligned_total = 0
        taken = np.empty(0, np.int64)
        # Steady state: the two newest keyframes; after a rejected frame, all retained templates.
        depth = (
            self.config.reacquire_keyframes
            if self._lost > 0
            else min(2, self.config.reacquire_keyframes)
        )
        for kf in reversed(self._trajectory.keyframes[-depth:]):
            image = self._kf_images.get(kf.frame_id)
            if image is None:
                continue
            rows = self._landmarks.rows(kf.ids)
            lost = (rows >= 0) & ~np.isin(kf.ids, self._live.ids) & ~np.isin(kf.ids, taken)
            index = np.flatnonzero(lost)
            if index.size == 0:
                continue
            projected, front = cam.project_safe(prior.apply(self._landmarks.means[rows[index]]))
            inside = (
                front
                & (projected[:, 0] >= 0)
                & (projected[:, 0] < cam.width)
                & (projected[:, 1] >= 0)
                & (projected[:, 1] < cam.height)
            )
            considered += int(index.size)
            in_view += int(np.count_nonzero(inside))
            index, projected = index[inside], projected[inside]
            if index.size == 0:
                continue
            aligned, ok = tracks.align_to_reference(
                image, frame.image, kf.pixels[index], projected, cam, self.config
            )
            aligned_total += int(np.count_nonzero(ok))
            if np.any(ok) and self._live.points.shape[0]:
                near = (
                    cKDTree(self._live.points).query(aligned[ok], k=1)[0]
                    < 0.5 * self.config.feature_min_distance_px
                )
                ok[np.flatnonzero(ok)[near]] = False
            if not np.any(ok):
                continue
            ids = kf.ids[index[ok]]
            taken = np.concatenate((taken, ids))
            self._live.add(ids, aligned[ok], np.zeros((ids.size, 2), np.float32))
            found_total += ids.size
        # Where the map-guided re-acquisition loses landmarks: considered (mapped, seen by a
        # retained keyframe, not already tracked), projected inside the image at the motion
        # pose (the pose is good enough), aligned by template (the patch is still findable),
        # and finally accepted.  Four numbers that separate "the map does not cover this
        # view" from "the tracker cannot find it".
        diag.update(
            {
                "reacquire_considered": float(considered),
                "reacquire_in_view": float(in_view),
                "reacquire_aligned": float(aligned_total),
                "reacquired": float(found_total),
            }
        )

    def _replenish(self, image: Image, diag: dict[str, float]) -> None:
        cam = self._cam()
        requested = min(
            int(tracks.requested_per_cell(self._live.points, cam, self.config).sum()),
            max(self.config.max_features - self._live.points.shape[0], 0),
        )
        diag["requested"] = float(requested)
        fresh = tracks.detect(image, cam, self.config, self._intensity_sigma, self._live.points)
        if fresh.shape[0]:
            median_v = (
                np.median(self._live.velocity, axis=0)
                if self._live.velocity.shape[0]
                else np.zeros(2)
            )
            self._live.add(
                self._live.new_ids(fresh.shape[0]), fresh, np.tile(median_v, (fresh.shape[0], 1))
            )
        diag["detected"] = float(fresh.shape[0])

    # ============================================================ observations
    def final_path(self) -> dict[int, Rigid]:
        """Absolute pose of every accepted frame at the map's final keyframe poses."""
        return self._trajectory.final_path()

    def _record(self, frame_id: int, pose: Rigid) -> None:
        """Record this accepted frame and its live tracks against the newest keyframe."""
        self._trajectory.record(
            frame_id,
            pose,
            self._live.ids.copy(),
            self._live.points.astype(np.float64),
            self.config.observation_window,
        )

    def _remember_image(self, frame_id: int, image: Image) -> None:
        self._kf_images[frame_id] = image
        keep = {
            kf.frame_id for kf in self._trajectory.keyframes[-self.config.reacquire_keyframes :]
        } | {frame_id}
        for key in [k for k in self._kf_images if k not in keep]:
            del self._kf_images[key]

    # ========================================================== initialisation
    def _set_reference(self, frame: Frame) -> None:
        self._ref = _Reference(
            frame.frame_id, self._live.ids.copy(), self._live.points.astype(np.float64), frame.image
        )

    def _initialize(self, frame: Frame, diag: dict[str, float], *, bridge: bool) -> Snapshot:
        """Two-view (re-)initialisation of a map segment.

        Without ``bridge`` this is the session bootstrap: the reference camera is L
        and the first baseline is one map unit.  With ``bridge`` the two-view
        structure is placed in L by the constant-velocity prediction: the reference
        view takes its predicted pose and the baseline its predicted length.
        """
        status = Status.INITIALIZING if not bridge else Status.REJECTED
        if self._ref is None:
            self._set_reference(frame)
            return self._snap(frame, status, None, "initialisation reference", diag)
        ref = self._ref
        common, ia, ib = np.intersect1d(
            ref.ids, self._live.ids, assume_unique=True, return_indices=True
        )
        diag["init_correspondences"] = float(common.size)
        c = self.config
        if common.size < c.bootstrap_min_tracks:
            self._set_reference(frame)  # reference lost: restart accumulation from this frame
            return self._snap(frame, status, None, "initialisation reference reset", diag)
        proposal = twoview.bootstrap_two_view(
            ref.pixels[ia],
            self._live.points[ib].astype(np.float64),
            self._cam(),
            ref.frame_id,
            frame.frame_id,
            c,
        )
        diag.update(
            {
                "init_essential_inliers": float(proposal.essential_inliers),
                "init_homography_ratio": proposal.homography_ratio,
                "init_parallax_deg": proposal.parallax_deg,
            }
        )
        if not proposal.accepted:
            return self._snap(frame, status, None, f"initialisation: {proposal.reason}", diag)
        if not bridge:
            # Before any map exists, the pixel noise is measured from the two-view
            # epipolar residuals of this pair - only now that the pair has passed the
            # parallax and inlier gates (earlier reference-reset pairs have too little
            # baseline and underestimate: 0.33-0.54 px vs 1.24-1.38 px on real pairs).
            # The session upper bound is the larger of the two independent measurements:
            # the epipolar value (tracking noise alone, but an underestimate on synthetic
            # renders whose effective gate error includes interpolation bias) and the
            # configured prior.  max() is the conservative direction: too-tight gates
            # reject good data irrecoverably, while RANSAC still removes what wider
            # gates admit.
            measured = epipolar.epipolar_noise_sigma_px(
                ref.pixels[ia], self._live.points[ib], self._cam()
            )
            if np.isfinite(measured) and measured > 0.0:
                self._sigma_prior = max(self.base_config.pixel_sigma_px, float(measured))
                self.config = replace(c, pixel_sigma_px=float(measured))  # <= the prior above
            diag["pixel_sigma_px"] = self.config.pixel_sigma_px
        assert (
            proposal.points is not None
            and proposal.pose_a is not None
            and proposal.pose_b is not None
        )
        pose_a, pose_b, scale = proposal.pose_a, proposal.pose_b, 1.0
        if bridge:
            anchor = self._prediction(ref.frame_id)
            if anchor is None or not self._depths:
                return self._snap(
                    frame, status, None, "initialisation: no motion model to bridge", diag
                )
            # The anchor's centre is already bounded by the map's precision and its rotation
            # is the compounded measured one (see ``_prediction``): the bridge starts from
            # the last measured position plus a travel the data can support, and the two-view
            # pair then measures the net translation of the whole loss.
            assert self._motion.accepted
            # The new segment's two-view structure has a unit baseline: its scale is unknown
            # until image links measure it (``_revisit``).  Any unit will do until then; the
            # last frames' scene depth keeps the numbers in the map's range.
            scale = float(np.median(self._depths[-30:])) / proposal.median_depth
            diag["bridge_scale"] = scale
            pose_a = anchor
            pose_b = Rigid(
                source=LOCAL_FRAME_ID,
                target=frame.frame_id,
                R=proposal.pose_b.R @ anchor.R,
                t=proposal.pose_b.R @ anchor.t + scale * proposal.pose_b.t,
            )
        points = proposal.points
        keep = np.flatnonzero(points.valid & points.inlier_obs.reshape(-1, 2).all(axis=1))
        keep = keep[
            ~self._landmarks.contains(common[keep])
        ]  # tracks that survived a loss keep their landmark
        # Camera-A coordinates -> L: X_L = R_a^T (s X_a - t_a); covariance: s^2, then rotated.
        means = (scale * points.means[keep] - pose_a.t) @ pose_a.R
        cov = pose_a.R.T @ (scale**2 * points.covariances[keep]) @ pose_a.R
        if bridge:
            self._segment += 1
            self._placing = True
            self._unit_start = len(self._depths)
        self._trajectory.segment_start = len(self._trajectory.keyframes)
        self._landmarks.insert(
            ids=common[keep],
            means=means,
            covariances=cov,
            support=np.full(keep.size, 2),
            segment=self._segment,
        )
        self._surface.start(c.voxel_size_ratio * proposal.median_depth, c)
        pairs = (
            dense.dense_pairs(
                ref.image,
                frame.image,
                ref.frame_id,
                frame.frame_id,
                self._cam(),
                c,
                self._intensity_sigma,
            )
            if c.dense
            else None
        )
        pixels = self._live.points.astype(np.float64)
        self._trajectory.keyframes.append(
            Keyframe(
                ref.frame_id,
                pose_a,
                self._segment,
                ref.ids,
                ref.pixels,
                self._greys(ref.image, ref.pixels),
                None,
                features=loop.extract_features(ref.image, c),
            )
        )
        self._trajectory.keyframes.append(
            Keyframe(
                frame.frame_id,
                pose_b,
                self._segment,
                self._live.ids.copy(),
                pixels,
                self._greys(frame.image, pixels),
                pairs,
                features=loop.extract_features(frame.image, c),
            )
        )
        self._remember_image(ref.frame_id, ref.image)
        self._remember_image(frame.frame_id, frame.image)
        self._live.template_px = pixels.copy()
        # Earlier segments keep their keyframe records - they are the observations the
        # global refinement and every later refit of those landmarks use (replacing the
        # whole history here made ``global_refine`` skip segment 0).  Only their
        # ordinary-frame records go: they serve the windowed triangulation of one segment.
        earlier = {kf.frame_id for kf in self._trajectory.keyframes[:-2]}
        self._trajectory.history = [
            h for h in self._trajectory.history if h.frame_id in earlier
        ] + [
            FrameTracks(
                ref.frame_id,
                len(self._trajectory.keyframes) - 2,
                Rigid.identity(ref.frame_id),
                ref.ids,
                ref.pixels,
            )
        ]
        self._record(frame.frame_id, pose_b)
        self._depths.append(proposal.median_depth * scale)
        # The bridge baseline measures the whole loss, not one frame: keeping it as the last
        # step would make the next prediction extrapolate it as one frame of motion.  The
        # velocity across a loss is unknown, so the chain restarts from rest and the first
        # measured step after the bridge re-establishes it.
        self._motion.restart(frame.frame_id, pose_b)
        self._ref = None
        self._lost = 0
        self._motion.steps.clear()
        self._commit_revision(diag)
        diag.update(
            {
                "new_landmarks": float(keep.size),
                "init_median_depth": proposal.median_depth * scale,
                "voxel_size": float(self._surface.resolution or 0.0),
                "bridged": float(bridge),
            }
        )
        reason = (
            "bootstrap accepted" if not bridge else "re-initialised segment bridged by motion model"
        )
        return self._snap(
            frame, Status.TRACKING, pose_b, reason, diag, keyframe=True, inlier_ids=common[keep]
        )

    # ================================================================ tracking
    def _prediction(self, frame_id: int) -> Rigid | None:
        return self._motion.predict(frame_id)

    def _prior(self, frame_id: int) -> pnp.PosePrior | None:
        """The motion model's prior for ``frame_id`` at the scene's depth and the tracking noise."""
        depth = max(self._depths[-1] if self._depths else 1.0, 1e-9)
        noise = self.config.pixel_sigma_px / max(self._cam().fx, 1e-9)  # one pixel, radians
        return self._motion.prior(frame_id, depth, noise)

    def _solve(
        self,
        pixels: FloatArray,
        rows: IdArray,
        assoc: IdArray,
        frame_id: int,
        model: pnp.PosePrior | None,
    ) -> pnp.PoseProposal:
        return pnp.pnp_pose(
            self._landmarks.means[rows[assoc]],
            self._landmarks.covariances[rows[assoc]],
            pixels[assoc],
            self._cam(),
            frame_id,
            self.config,
            model,
        )

    def _track(self, frame: Frame, diag: dict[str, float], prior: Rigid | None = None) -> Snapshot:
        c = self.config
        pixels = self._live.points.astype(np.float64)
        rows = self._landmarks.rows(self._live.ids)
        assoc = np.flatnonzero(rows >= 0)
        diag["associations"] = float(assoc.size)
        # A relocalised frame's prior is the relocalisation, not the motion model; only a
        # frame tracked under the motion model measures that model's own one-step error.
        relocalized = prior is not None
        if prior is None:
            prior = self._prediction(frame.frame_id)
        model = self._prior(frame.frame_id)
        proposal = self._solve(pixels, rows, assoc, frame.frame_id, model)
        verdict = self._check_pose(proposal, prior, model, pixels[assoc], frame.frame_id, diag)
        if verdict is not None:
            self._lost += 1
            diag["lost_frames"] = float(self._lost)
            # A loss is only a lost *map*, not a lost camera: while the essential matrix on
            # the surviving tracks still measures a direction every frame, the pose is
            # observed and the coast continues in the same gauge.  Re-initialising here is
            # what started a new map with an unobservable scale at every loss.
            #
            # The coast is a measurement only while its own accumulated error stays inside
            # the map's relative depth precision.  Its direction is measured every frame, but
            # its step *length* is the last measured one carried forward: an extrapolation,
            # whose error is systematic and grows linearly with the gap - the same model the
            # motion prior uses for its width (``_prior``).  A random-walk sqrt(gap) bound was
            # used here before; at the one-pixel floor it allowed ~3,000 frames, so once the
            # essential-matrix fallback worked the coast never ended and a 2,000-frame loss
            # never re-initialised (unposed 0.27 -> 0.59 over a test recording).  Beyond
            # ``max_relative_sigma`` the coast says less than the map already knows, and the
            # loss re-initialises a segment instead of seeding structure from a prior.
            noise = c.pixel_sigma_px / max(self._cam().fx, 1e-9)
            coast_error = self._motion.coast_error(frame.frame_id, noise)
            coast_reliable = coast_error <= c.max_relative_sigma
            diag["coast_relative_error"] = float(coast_error)
            if self._lost >= c.reinit_after_lost and (
                (frame.frame_id - 1) not in self._motion.increments or not coast_reliable
            ):
                return self._initialize(frame, diag, bridge=True)
            # No measurement: the record is the motion model's bounded estimate, emitted by
            # ``step`` as a provisional pose (one source of truth for that policy).
            return self._snap(frame, Status.REJECTED, None, verdict, diag)
        snapshot = self._apply_pose(
            frame, proposal, prior, self._live.ids[assoc], pixels[assoc], diag
        )
        if model is not None and not relocalized and snapshot.pose is not None:
            # Record the motion model's own one-step error: this is what sets the prior's
            # width next frame (see _prior).  Only for tracked frames - a relocalisation
            # is a different regime and must not widen the model.
            missed = self._motion.missed(model.pose, snapshot.pose, proposal.median_depth)
            diag["prediction_shift_ratio"], diag["prediction_turn_deg"] = missed
        return snapshot

    def _apply_pose(
        self,
        frame: Frame,
        proposal: pnp.PoseProposal,
        prior: Rigid | None,
        assoc_ids: IdArray,
        pixels: FloatArray,
        diag: dict[str, float],
    ) -> Snapshot:
        """Accept a gated pose: prior/posterior record, landmark pruning, frame record.

        Shared by motion tracking and descriptor relocalisation so both update the map
        through exactly the same posterior checks.
        """
        c = self.config
        assert (
            proposal.pose is not None
            and proposal.inliers is not None
            and proposal.mahalanobis2 is not None
        )
        self._lost = 0
        self._ref = None
        self._motion.measured(frame.frame_id, proposal.pose.origin_in_target())
        self._depths.append(proposal.median_depth)
        diag["step_length"] = self._motion.step_length
        # The frame's pose update against the map as it stood before this frame:
        # every landmark through the prior (predicted) pose and through the posterior.
        means = self._landmarks.means[self._landmarks.rows(assoc_ids)]
        posterior_px, front = self._cam().project_safe(proposal.pose.apply(means))
        posterior_px[~front] = np.nan
        prior_px = np.full_like(posterior_px, np.nan)
        if prior is not None:
            prior_px, front = self._cam().project_safe(prior.apply(means))
            prior_px[~front] = np.nan
            innovation = np.linalg.norm(pixels - prior_px, axis=1)
            if np.isfinite(innovation).any():
                diag["prior_median_px"] = float(np.nanmedian(innovation))
        self._pose_update = (assoc_ids.copy(), prior_px, posterior_px)
        self._update_pixel_sigma(
            proposal.median_residual_px / RAYLEIGH_MEDIAN, int(proposal.inliers.sum())
        )
        diag["pixel_sigma_px"] = self.config.pixel_sigma_px
        # A gross outlier says this frame's 2-D *match* is wrong (a slipped track: under blur
        # 34 of 64 tracks slip at once), not that the 3-D point is.  So the track ends and
        # the landmark stays, as ORB-SLAM discards an outlier match but keeps the map point:
        # it can be re-acquired by projection, and it is judged where all its views are -
        # ``structure.refit``'s chi-square test on 2N - 3 degrees of freedom.  Deleting the landmark
        # on one frame's evidence fired on 2.5 % of associations per frame on a test recording
        # (25x the gate's nominal 0.1 %) and removed 56 % of every landmark ever created.
        rejected = assoc_ids[proposal.mahalanobis2 > c.chi2_2dof_reject]
        diag["rejected_landmarks"] = float(rejected.size)
        self._live.end(rejected)
        return self._accept(
            frame,
            proposal.pose,
            diag,
            inliers=assoc_ids[proposal.inliers],
        )

    def _reidentify(self, tracks_: IdArray, landmarks: IdArray) -> None:
        """Continue each matched track under the id of the landmark it observes.

        The track is a measurement of that physical point from now on; its pixel and
        velocity are kept, only its identity changes.  A landmark already tracked keeps its
        existing track (the matched duplicate ends).
        """
        if tracks_.size == 0:
            return
        index = np.searchsorted(self._live.ids, tracks_)
        pixels = self._live.points[index].copy()
        velocity = self._live.velocity[index].copy()
        fresh = ~np.isin(landmarks, self._live.ids)
        self._live.end(tracks_)
        if np.any(fresh):
            self._live.add(landmarks[fresh], pixels[fresh], velocity[fresh])

    def _check_pose(
        self,
        proposal: pnp.PoseProposal,
        prior: Rigid | None,
        model: pnp.PosePrior | None,
        pixels: FloatArray,
        frame_id: int,
        diag: dict[str, float],
    ) -> str | None:
        """Return a rejection reason, or None if the proposal is a valid measurement.

        A proposal rejected by the determinacy gate still carries its pose and inliers,
        so its measured statistics are recorded before the rejection: a loss must leave
        behind the numbers that caused it, or it cannot be diagnosed afterwards.
        """
        c = self.config
        if proposal.pose is not None and proposal.inliers is not None and np.any(proposal.inliers):
            coverage = tracks.coverage_fraction(pixels[proposal.inliers], self._cam(), c)
            diag.update(
                {
                    "pnp_inliers": float(np.count_nonzero(proposal.inliers)),
                    "pnp_inlier_ratio": float(np.mean(proposal.inliers)),
                    "pnp_coverage": coverage,
                    "pose_image_sigma_px": proposal.image_sigma_px,
                    "pnp_median_px": proposal.median_residual_px,
                    "pnp_median_mahalanobis": proposal.median_mahalanobis,
                    "median_depth": proposal.median_depth,
                }
            )
            if model is not None:
                diag["pose_prior_share"] = proposal.prior_share
            if np.isfinite(proposal.weakest_information):
                # Which direction the frame does not determine, and whether it is rotation
                # (1.0) or translation (0.0): the measured reason a loss begins.
                diag["pose_weakest_information"] = proposal.weakest_information
                diag["pose_weakest_rotation_share"] = proposal.weakest_rotation_share
        if not proposal.accepted:
            return f"pose: {proposal.reason}"
        assert proposal.pose is not None and proposal.inliers is not None
        if prior is not None:
            shift, turn = motion.relative_motion(prior, proposal.pose)
            diag["prediction_shift_ratio"] = shift / max(proposal.median_depth, 1e-300)
            diag["prediction_turn_deg"] = turn
        return None

    def _accept(
        self, frame: Frame, pose: Rigid, diag: dict[str, float], inliers: IdArray
    ) -> Snapshot:
        c = self.config
        cam = self._cam()
        last = self._trajectory.keyframes[-1]
        _, ia, ib = np.intersect1d(
            last.ids, self._live.ids, assume_unique=True, return_indices=True
        )
        total, translational = motion.flow_statistics(
            cam, last.pixels[ia], self._live.points[ib].astype(np.float64), pose.R @ last.pose.R.T
        )
        diagonal = float(np.hypot(cam.width, cam.height))
        mapped = self._landmarks.contains(self._live.ids)
        kf_landmarks = last.ids[self._landmarks.contains(last.ids)]
        support = np.intersect1d(kf_landmarks, self._live.ids[mapped]).size / max(
            kf_landmarks.size, 1
        )
        coverage = tracks.coverage_fraction(self._live.points[mapped], cam, c)
        diag.update(
            {
                "kf_flow_total": total / diagonal,
                "kf_flow_translational": translational / diagonal,
                "kf_support": support,
                "kf_coverage": coverage,
            }
        )
        # Each criterion is one bit of ``kf_trigger`` (see KEYFRAME_TRIGGERS), so the
        # per-frame record states why a keyframe was or was not inserted.
        criteria = (
            translational >= c.keyframe_translation_flow * diagonal,
            total >= c.keyframe_total_flow * diagonal,
            support < c.keyframe_min_support,
            coverage < c.keyframe_coverage_drop * last.coverage,
        )
        need_keyframe = any(criteria)
        diag["kf_trigger"] = float(sum(1 << bit for bit, met in enumerate(criteria) if met))
        # Structure can only come from well-conditioned image measurements.  When the
        # detector was asked for corners and finds almost none - a blurred frame measures
        # zero where normal frames measure 43-52 - the frame's track positions are smeared
        # too, and a keyframe here would triangulate from them whatever asked for it.  The
        # reference is what the frame *requested* (cells already full ask for nothing, so
        # a well-tracked frame is never vetoed for detecting little).  The next sharp frame
        # takes the keyframe; the record keeps the factor that asked.
        if (
            need_keyframe
            and diag.get("requested", 0.0) >= c.pnp_min_inliers
            and diag.get("detected", 0.0) < c.pnp_min_inliers
        ):
            need_keyframe = False
            diag["kf_vetoed"] = 1.0
        if need_keyframe:
            measured = pose
            pose = self._add_keyframe(frame, pose, diag)
            # How far the keyframe's own adjustment moved this frame: the frame log
            # records the adjusted pose, so a large shift would otherwise read as a
            # trajectory jump.  Surfaced per frame instead of being smoothed away.
            shift, turn = motion.relative_motion(measured, pose)
            diag["keyframe_ba_shift"] = shift
            diag["keyframe_ba_turn_deg"] = turn
            # The adjustment just moved the keyframes, so the previous accepted pose is
            # re-read from the map it now belongs to; otherwise the motion model's velocity
            # (and the coast's step length) is the BA correction itself - once a
            # 0.517 adjustment against a 0.011 median step became the coast step for 704
            # frames.
            earlier = self._motion.accepted[-1]
            self._motion.accept(
                frame.frame_id,
                pose,
                self._trajectory.current_pose(earlier.frame_id, earlier.pose),
            )
        else:
            self._record(frame.frame_id, pose)
            self._motion.accept(frame.frame_id, pose)
        reason = "keyframe accepted" if need_keyframe else "pose accepted"
        return self._snap(
            frame, Status.TRACKING, pose, reason, diag, keyframe=need_keyframe, inlier_ids=inliers
        )

    # =========================================================== keyframes
    def _add_keyframe(self, frame: Frame, pose: Rigid, diag: dict[str, float]) -> Rigid:
        """Append a keyframe, create landmarks, adjust, refit and publish a revision."""
        c = self.config
        if self._trajectory.keyframes and self._trajectory.keyframes[-1].segment == self._segment:
            self._trajectory.chain[frame.frame_id] = pose.compose(
                self._trajectory.keyframes[-1].pose.inverse()
            )
        pixels = self._live.points.astype(np.float64)
        ids = self._live.ids.copy()
        pairs = None
        extra_pairs: tuple[dense.PixelPairs, ...] = ()
        partners = self._dense_partners(pose, pixels, diag) if c.dense else []
        if partners:
            pairs = dense.dense_pairs(
                self._kf_images[partners[0].frame_id],
                frame.image,
                partners[0].frame_id,
                frame.frame_id,
                self._cam(),
                c,
                self._intensity_sigma,
            )
            extra_pairs = tuple(
                dense.dense_pairs(
                    self._kf_images[extra.frame_id],
                    frame.image,
                    extra.frame_id,
                    frame.frame_id,
                    self._cam(),
                    c,
                    self._intensity_sigma,
                )
                for extra in partners[1:]
            )
            diag["dense_pairs"] = float(pairs.count)
            diag["dense_partner_age"] = float(frame.frame_id - partners[0].frame_id)
            diag["dense_partner_count"] = float(len(partners))
        self._trajectory.keyframes.append(
            Keyframe(
                frame.frame_id,
                pose,
                self._segment,
                ids,
                pixels,
                self._greys(frame.image, pixels),
                pairs,
                extra_pairs=extra_pairs,
                features=loop.extract_features(frame.image, c),
            )
        )
        self._remember_image(frame.frame_id, frame.image)
        self._live.template_px = pixels.copy()
        self._record(frame.frame_id, pose)  # its observations enter this keyframe's own BA
        diag["new_landmarks"] = float(
            structure.triangulate_new(
                self._trajectory,
                self._landmarks,
                ids[~self._landmarks.contains(ids)],
                self._segment,
                self._cam(),
                c,
            )
        )
        mapped = self._landmarks.contains(ids)
        self._trajectory.keyframes[-1] = replace(
            self._trajectory.keyframes[-1],
            coverage=tracks.coverage_fraction(pixels[mapped], self._cam(), c),
        )
        structure.adjust_window(self._trajectory, self._landmarks, self._cam(), c, diag)
        self._revisit(diag)
        self._commit_revision(diag)
        return self._trajectory.keyframes[-1].pose

    def _revisit(self, diag: dict[str, float]) -> None:
        """Place the current segment and close loops as soon as verified links say how.

        A restarted segment moves into the map's frame once its links determine the similarity.
        Loops are closed when a newly measured link contradicts the map; a segment not yet placed
        takes part with its own links only.  The current keyframe's change of unit carries over
        to everything held in it; the previous accepted pose is re-read from the trajectory by
        the caller (:meth:`_accept`).
        """
        c, t, cam, cache = self.config, self._trajectory, self._cam(), self._keypoint_cache
        newest = t.keyframes[-1].frame_id
        before = t.units.get(newest, 1.0)
        moved = placed = False
        self._revisits.observe(t, cam, c)
        if self._placing:
            transform = self._revisits.placement(t, self._segment, self._placed, cache, cam, c)
            if transform is not None:
                closure.apply_similarities(t, self._landmarks, {self._segment: transform})
                self._placed |= {self._segment}
                self._placing, moved, placed = False, True, True
                diag["registered_scale"] = transform[1]
        if c.close_loops:
            label = [kf.segment for kf in t.keyframes]

            def usable(found: list[closure.Loop]) -> list[closure.Loop]:
                return [
                    item
                    for item in found
                    if label[item[0]] == label[item[1]]
                    or (label[item[0]] in self._placed and label[item[1]] in self._placed)
                ]

            fresh = usable(self._revisits.measure(t, cache, cam, c))
            if closure.contradicts(t, fresh, self._revisits.variance):
                closed = closure.close_loops(
                    t, self._landmarks, usable(self._revisits.loops(t)), self._depths, cam, c, diag
                )
                self._revisits.variance = diag.get("loop_graph_loop_variance", 1.0)
                moved |= closed
        if not moved:
            return
        factor = t.units.get(newest, 1.0) / before
        self._depths[self._unit_start :] = [d * factor for d in self._depths[self._unit_start :]]
        self._motion.step_length *= factor
        # A rebuild re-derives every committed batch (9 s at 190 keyframes, 45 s at 750), and
        # nothing in the estimator reads the surface.  It follows a placement at once - the one
        # correction of many viewing depths - and other closures when the keyframes have
        # doubled; the total stays a constant multiple of the last rebuild.  The global stage
        # derives it once more.
        self._surface_stale = True
        if c.live_surface and (placed or len(t.keyframes) >= 2 * self._surface_built):
            self._surface.rebuild(t.keyframes, self._landmarks, cam, c)
            self._surface_stale, self._surface_built = False, len(t.keyframes)

    def _dense_partners(
        self, pose: Rigid, pixels: FloatArray, diag: dict[str, float] | None = None
    ) -> list[Keyframe]:
        """Partner keyframes for one dense step, best first.

        With flow/pixel sigma ``sigma_px`` the relative range error of a two-view
        sample is ``(sigma_px / f) / sin(alpha)`` and ``sin(alpha) ~ b / d`` for
        baseline ``b`` at scene depth ``d``, so precision improves with the baseline.
        Among same-segment retained keyframes whose baseline is in
        ``[dense_baseline_ratio, dense_partner_max_ratio] * depth`` the *smallest*
        baseline ranks first: the lower bound already guarantees the precision the
        dense samples are gated on, and every step beyond it costs flow accuracy - the
        disparity f*b/d grows linearly with the baseline and DIS fails long before the
        upper bound (measured on a test recording: ranking the largest baseline first chose a
        partner at 0.18 x depth, ~180 px of disparity, and kept a p50 of 81 pairs per
        keyframe out of a 129,600-point grid; the 0.055 partner of the same keyframe gave
        3,774).  Without an admissible partner there is no dense measurement: a baseline
        below the precision bound cannot meet the gate and one above the overlap bound
        cannot be matched, so neither is used.
        """
        c = self.config
        rows = self._landmarks.rows(self._live.ids)
        mapped = rows >= 0
        if not np.any(mapped):
            return []
        depth = float(np.median((self._landmarks.means[rows[mapped]] @ pose.R.T + pose.t)[:, 2]))
        centre = pose.origin_in_target()
        candidates = [
            kf
            for kf in self._trajectory.keyframes[self._trajectory.segment_start :]
            if kf.frame_id in self._kf_images
        ]
        if not candidates or not np.isfinite(depth) or depth <= 0.0:
            return []
        offsets = np.array([kf.pose.origin_in_target() - centre for kf in candidates])
        baselines = np.linalg.norm(offsets, axis=1)
        admissible = (baselines >= c.dense_baseline_ratio * depth) & (
            baselines <= c.dense_partner_max_ratio * depth
        )
        order = np.flatnonzero(admissible)
        order = order[np.argsort(baselines[order])]
        chosen = [candidates[int(i)] for i in order[: c.dense_partners]]
        if diag is not None and chosen:
            baseline = float(baselines[int(order[0])])
            # The decision the dense step actually made, in its own units: the ratio the
            # admissible window is expressed in.  Recorded because the per-frame
            # ``median_depth`` is the PnP inlier depth, not the mapped-landmark depth this
            # uses, so the ratio cannot be reconstructed from the log afterwards.
            diag["dense_baseline_ratio_used"] = baseline / depth if depth > 0.0 else float("nan")
            diag["dense_baseline_admissible"] = float(
                c.dense_baseline_ratio * depth <= baseline <= c.dense_partner_max_ratio * depth
            )
        return chosen

    def _update_pixel_sigma(self, measured: float, samples: int) -> None:
        """Track the per-axis pixel error level from the innovation of each accepted frame.

        Every chi-square gate, the Huber scale and every conditional covariance use
        ``pixel_sigma_px``.  A guessed value that is too large admits outliers and
        inflates covariances; one too small rejects good tracks and lets
        low-parallax landmarks pass the relative-depth gate.  The measurement is
        the new frame's PnP residual: the median distance, over all associations,
        between each tracked pixel and its landmark projected through the *fitted*
        pose, divided by the Rayleigh median 1.1774 (6 pose parameters against
        hundreds of residuals make the fit correction negligible).  Unlike
        window-adjustment residuals it includes the landmarks' own error, i.e. the
        error the gates must tolerate - measured on a test recording it falls with the
        inlier count (Spearman -0.34) and is flat in the rotation rate (+0.03; rolling
        shutter is not what it measures).  It is smoothed over frames with an EMA
        (0.7 prior, 0.3 new) and bounded above by the bootstrap epipolar value.
        On a test recording the bound holds on 68 % of frames and the rest dip to 0.44 px;
        keyframes after such dips score no worse against COLMAP (5.7 % vs 7.9 % of
        landmarks > 25 % off, n = 74), so the EMA is kept as measured-harmless.

        The bound is not cosmetic: the innovation is measured on the tracks the
        gates admit, so an uncapped estimate is self-referential and unstable.
        Measured on a 4K test recording (first 130 frames), removing the bound let
        sigma escalate 1.0 -> 5.4 px, the PnP median residual grow 2.5 -> 6.4 px
        and the mean landmark depth inflate 22.6 -> 37.5 map units, admitting
        far, weakly conditioned landmarks.  The cap breaks that feedback loop,
        so the sigma may only shrink toward the bootstrap (tracking-only) noise
        floor, never grow past it.
        """
        if not np.isfinite(measured) or measured <= 0.0:
            return
        if samples < self.base_config.pixel_sigma_min_samples:
            return
        smoothed = 0.7 * self.config.pixel_sigma_px + 0.3 * measured
        sigma = min(smoothed, self._sigma_prior)
        self.config = replace(self.base_config, pixel_sigma_px=sigma)

    # ============================================================== revisions
    # ==================================================== offline global refinement
    def global_refine(self, diag: dict[str, float] | None = None) -> MapState:
        """The global stage: adjust every segment, register and close loops, rebuild the map.

        The online pipeline only optimises the newest ``ba_window`` keyframes and
        freezes older poses, so over a long path the residual error random-walks
        (measured on a 4K test recording: two configurations place their trajectories
        32 map units apart).  One adjustment per segment over all
        its keyframes (:func:`structure.adjust_segments`), the revisit links once more
        over the whole run, then every landmark refitted at the corrected poses, every
        committed keyframe's ray batch re-derived from its original pixels and pairs,
        and a new map revision.  Meant to be called once after the last frame; the
        online pipeline and its semantics are unchanged.

        Returns the refined map (the input map when nothing was refined).
        """
        d: dict[str, float] = {} if diag is None else diag
        c, cam, t = self.config, self._cam(), self._trajectory
        if len(self._trajectory.keyframes) < 3:
            return self._surface.state
        d["regauged_keyframes"] = float(closure.apply_regauges(t, self._landmarks))
        refined_any = structure.adjust_segments(t, self._landmarks, cam, c, d)
        links = closure.find_revisits(t, cam, c)
        d["loop_links_found"] = float(len(links))
        closure.audit_revisits(t, links, cam, c, d)
        segment_of = {kf.frame_id: kf.segment for kf in self._trajectory.keyframes}
        aligned = closure.align_segments(
            t,
            self._landmarks,
            [link for link in links if segment_of[link.a] != segment_of[link.b]],
            cam,
            c,
            d,
        )
        measured = closure.loop_measurements(t, links, cam, c, final=True) if c.close_loops else []
        closed = closure.close_loops(t, self._landmarks, measured, self._depths, cam, c, d)
        if closed:
            # The same links again, now against the corrected poses: the number that says
            # whether the loops actually closed, measured the same way they were found.
            closure.audit_revisits(t, links, cam, c, d, prefix="closed_")
        if (refined_any or aligned or closed or self._surface_stale) or not c.live_surface:
            d["global_refined"] = 1.0
            structure.refit(t, self._landmarks, cam, c, d)
            # Re-derive every committed keyframe's batch from its original pixels and
            # pairs at the corrected poses (exact, not the frozen endpoint sets).  A run
            # without a live surface has only this one.
            self._surface.rebuild(self._trajectory.keyframes, self._landmarks, self._cam(), c)
            self._commit_revision(d, surface=True)
        return self._surface.state

    def _commit_revision(self, diag: dict[str, float], surface: bool | None = None) -> None:
        """Refit the landmarks, then publish the revision built on them.

        With its surface when the surface is live (``Config.live_surface``) or asked for.
        """
        structure.refit(self._trajectory, self._landmarks, self._cam(), self.config, diag)
        self._surface.commit(
            self._trajectory.keyframes,
            self._landmarks,
            self._trajectory.segment_start,
            self._cam(),
            self.config,
            diag,
            self.config.live_surface if surface is None else surface,
        )

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Load an online dump (bench ``--dump``).

        Attributes added since the dump was written take their initial values; those the
        estimator no longer has are dropped.  That is enough for the offline stages, which
        read the trajectory, the landmarks and the surface; a dump of other code is not a
        state to continue tracking from.
        """
        fresh = Estimator(state["base_config"]).__dict__
        self.__dict__.update({**fresh, **{k: v for k, v in state.items() if k in fresh}})


__all__ = ["Estimator"]
