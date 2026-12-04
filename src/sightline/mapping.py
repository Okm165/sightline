"""The fused surface of a run: evidence grid, dense samples and published map revisions.

A keyframe's ray batch is a pure function of its original pixels (landmark endpoints and
dense pairs) and the current poses.  Batches of keyframes whose poses can no longer change
(older than the free BA window, or of an earlier segment) are fused once into the committed
grid; the rest are recomputed at every revision and added to a copy, so an adjustment moves
surfaces without duplicating them.  The range sigma of dense samples is calibrated against
independent views (keyframe pairs sharing no image) at every revision.

The estimator owns the keyframes and landmarks; this owns everything derived from them for
the surface, and reads them only.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from . import dense, occupancy
from .camera import Camera
from .frames import Config, MapState
from .keyframes import Keyframe
from .landmarks import LandmarkStore
from .rigid import Rigid

FloatArray = npt.NDArray[np.float64]


class SurfaceMap:
    """Committed evidence, the dense-sample cache, the range-sigma scale and the last revision."""

    def __init__(self) -> None:
        self._resolution: float | None = None
        self._committed: occupancy.EvidenceGrid | None = None
        self._committed_upto = 0
        # dense cross-view check: sample cache (by pose identity), frame id -> keyframe
        # index, this revision's normalised range differences and candidate/kept counts
        self._revision_fusion = 0  # samples dropped by multi-view fusion, this revision
        self._sample_cache: dict[int, tuple[tuple[Rigid, ...], Rigid, dense.SurfaceSamples]] = {}
        self._kf_index: dict[int, int] = {}
        self._revision_z: list[FloatArray] = []
        self._revision_dense: list[int] = [0, 0]
        self._range_sigma_scale = 1.0
        self._map = MapState.empty()

    @property
    def state(self) -> MapState:
        return self._map

    @property
    def resolution(self) -> float | None:
        return self._resolution

    def start(self, resolution: float, config: Config) -> None:
        """Fix the voxel edge (once, from the bootstrap depth) and open the grid."""
        if self._resolution is None:
            self._resolution = resolution
            self._committed = occupancy.EvidenceGrid(resolution)

    def rebuild(
        self, keyframes: Sequence[Keyframe], store: LandmarkStore, camera: Camera, config: Config
    ) -> None:
        """Re-derive every committed batch at the current poses (after a global correction)."""
        assert self._resolution is not None
        rebuilt = occupancy.EvidenceGrid(self._resolution)
        for index in range(self._committed_upto):
            rebuilt.add(self._batch(keyframes, store, index, camera, config))
        self._committed = rebuilt

    def commit(
        self,
        keyframes: Sequence[Keyframe],
        store: LandmarkStore,
        segment_start: int,
        camera: Camera,
        config: Config,
        diag: dict[str, float],
        surface: bool = True,
    ) -> MapState:
        """Fuse the keyframes whose poses are final, publish a new revision and return it.

        Without ``surface`` the revision carries the landmarks and the keyframe path only:
        each keyframe a surface revision would have fused or re-derived is still read once,
        in the same order, for what it adds to this revision's statistics
        (:meth:`_endpoints`), but no ray is cast and no grid is touched.  :meth:`rebuild`
        then derives the whole committed grid from the same evidence.
        """
        c = config
        assert self._committed is not None
        n = len(keyframes)
        # Poses older than the free BA window of the current segment never change again;
        # every keyframe of an earlier segment is final.
        final = max(segment_start, min(n, max(segment_start + 2, n - c.ba_window)))
        if surface:
            for index in range(self._committed_upto, final):
                self._committed.add(self._batch(keyframes, store, index, camera, config))
            self._committed_upto = max(self._committed_upto, final)
            window = [
                self._batch(keyframes, store, index, camera, config)
                for index in range(self._committed_upto, n)
            ]
            cells = [update.keys for update in window if update.keys.size]
            published = self._committed.copy(np.unique(np.concatenate(cells)) if cells else None)
            for update in window:
                published.add(update)
            fused = published.publish(c.occupancy_clamp, c.occupancy_batch_correlation)
        else:
            for index in range(self._committed_upto, n):
                self._endpoints(keyframes, store, index, camera, config)
            self._committed_upto = max(self._committed_upto, final)
            fused = self._map.occupancy
        self._map = MapState(
            revision=self._map.revision + 1,
            landmarks=store.table(),
            occupancy=fused,
            keyframe_ids=tuple(kf.frame_id for kf in keyframes),
            keyframe_poses=tuple(kf.pose for kf in keyframes),
            keyframe_segments=tuple(kf.segment for kf in keyframes),
            scale=1.0,
        )
        diag["revision"] = float(self._map.revision)
        diag["landmarks"] = float(self._map.landmarks.count)
        diag["observed_cells"] = float(self._map.occupancy.observed_count)
        diag["committed_keyframes"] = float(self._committed_upto)
        diag["voxel_size"] = float(self._resolution or 0.0)
        self._update_range_sigma_scale(config, diag)
        return self._map

    def _dense_samples(
        self, keyframes: Sequence[Keyframe], index: int, camera: Camera, config: Config
    ) -> dense.SurfaceSamples | None:
        """Dense surface samples of keyframe ``index`` at the current poses.

        Cached by the identity of the two poses: a ``Rigid`` is immutable and is
        replaced whenever an adjustment moves it, so a cache hit is exact.
        """
        kf = keyframes[index]
        if kf.pairs is None:
            return None
        if len(self._kf_index) != len(keyframes):  # keyframes are only appended
            self._kf_index = {k.frame_id: i for i, k in enumerate(keyframes)}
        frames = [kf.pairs.frame_a, *(extra.frame_a for extra in kf.extra_pairs)]
        indices = [self._kf_index.get(frame) for frame in frames]
        if None in indices:
            return None
        partners = [keyframes[i] for i in indices if i is not None]
        if any(p.segment != kf.segment for p in partners):
            return None
        poses = tuple(p.pose for p in partners)
        cached = self._sample_cache.get(index)
        # Poses are immutable and replaced on every adjustment, so identity is exact.
        if (
            cached is not None
            and cached[1] is kf.pose
            and len(cached[0]) == len(poses)
            and all(a is b for a, b in zip(cached[0], poses, strict=True))
        ):
            return cached[2]
        views = [
            dense.triangulate_pairs(pairs, partner.pose, kf.pose, camera, config)
            for pairs, partner in zip((kf.pairs, *kf.extra_pairs), partners, strict=True)
        ]
        samples = dense.fuse_views(views, config.chi2_1dof)
        self._sample_cache[index] = (poses, kf.pose, samples)
        # Counted once per revision: a cache hit returned the same samples already.
        self._revision_fusion += samples.contradicted
        return samples

    def _independent_samples(
        self, keyframes: Sequence[Keyframe], index: int, camera: Camera, config: Config
    ) -> list[dense.SurfaceSamples]:
        """Samples of nearby keyframes whose image pair shares no image with ``index``'s.

        Sharing an image means sharing its pixel noise and flow field (measured
        correlation ~0.97 between consecutive keyframes on a 4K test recording), so
        only disjoint pairs count as independent confirmation.  The neighbourhood
        is the adjustment window on either side.
        """
        kf = keyframes[index]
        assert kf.pairs is not None
        own = {kf.pairs.frame_a, kf.pairs.frame_b}
        span = config.ba_window
        out: list[dense.SurfaceSamples] = []
        for other in range(max(0, index - span), min(len(keyframes), index + span + 1)):
            pairs = keyframes[other].pairs
            if other == index or pairs is None or keyframes[other].segment != kf.segment:
                continue
            if pairs.frame_a in own or pairs.frame_b in own:
                continue
            samples = self._dense_samples(keyframes, other, camera, config)
            if samples is not None and samples.points.shape[0]:
                out.append(samples)
        return out

    def _update_range_sigma_scale(self, config: Config, diag: dict[str, float]) -> None:
        """Measure how much independent views disagree relative to the modelled sigma.

        ``triangulate_pairs`` models pixel noise only.  The normalised range
        differences between independent views collected during this revision have
        standard deviation ``median|z| / 0.6745`` (robust to occlusion outliers);
        1 would mean the model is complete.  The scale multiplies every dense range
        sigma and the confirmation gate.  It is smoothed like the pixel sigma and *not*
        bounded below: the pixel sigma describes the KLT tracks, while the dense flow is
        sub-pixel, and on a test recording the independent views measured 0.47 (p50; below 1 in
        98 % of revisions), as COLMAP does independently (0.4) - a floor at 1 overstated
        every dense sample's sigma 2-fold against the landmarks it is fused with.
        """
        z = np.concatenate(self._revision_z) if self._revision_z else np.empty(0)
        candidates, kept = self._revision_dense
        self._revision_z, self._revision_dense = [], [0, 0]
        diag["dense_fusion_contradicted"] = float(self._revision_fusion)
        self._revision_fusion = 0
        if candidates:
            diag["dense_candidates"] = float(candidates)
            diag["dense_unconfirmed"] = float(candidates - kept)
        if z.size >= config.pixel_sigma_min_samples:
            measured = float(np.median(np.abs(z))) / 0.6745
            self._range_sigma_scale = 0.7 * self._range_sigma_scale + 0.3 * measured
            diag["range_sigma_scale_measured"] = measured
        diag["range_sigma_scale"] = self._range_sigma_scale

    def _endpoints(
        self,
        keyframes: Sequence[Keyframe],
        store: LandmarkStore,
        index: int,
        camera: Camera,
        config: Config,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        """Ray origin and endpoint ranges/sigmas/greys of keyframe ``index`` at current poses."""
        c = config
        kf = keyframes[index]
        origin = kf.pose.origin_in_target()
        ends: list[FloatArray] = []
        sigmas: list[FloatArray] = []
        greys: list[FloatArray] = []
        rows = store.rows(kf.ids)
        seen = rows >= 0
        if np.any(seen):
            means = store.means[rows[seen]]
            direction = means - origin
            direction /= np.linalg.norm(direction, axis=1, keepdims=True)
            ends.append(means)
            sigmas.append(
                np.sqrt(
                    np.einsum(
                        "ni,nij,nj->n",
                        direction,
                        store.covariances[rows[seen]],
                        direction,
                    )
                )
            )
            greys.append(kf.greys[seen])
        samples = self._dense_samples(keyframes, index, camera, config)
        if samples is not None:
            # Independent views (keyframe pairs sharing no image) scale the range sigma
            # by their measured disagreement.  A sample is evidence when one of them
            # agrees with it (chi-square(1)): a flow vector no other view has seen again
            # is one measurement with nothing to tell it from a wrong one.
            scale = self._range_sigma_scale
            agreement = dense.cross_view_agreement(
                samples,
                kf.pose,
                self._independent_samples(keyframes, index, camera, config),
                camera,
                float(c.dense_stride_px),
                c.chi2_1dof * scale * scale,
            )
            keep = agreement.agreeing > 0
            self._revision_z.append(agreement.z)
            self._revision_dense[0] += int(keep.size)
            self._revision_dense[1] += int(np.count_nonzero(keep))
            ends.append(samples.points[keep])
            sigmas.append(scale * samples.range_sigma[keep])
            greys.append(samples.intensity[keep])
        if not ends:
            return (
                origin,
                np.empty((0, 3)),
                np.empty(0),
                np.empty(0),
            )
        return (
            origin,
            np.concatenate(ends).astype(np.float64),
            np.concatenate(sigmas).astype(np.float64),
            np.concatenate(greys).astype(np.float64),
        )

    def _batch(
        self,
        keyframes: Sequence[Keyframe],
        store: LandmarkStore,
        index: int,
        camera: Camera,
        config: Config,
    ) -> occupancy.CellUpdate:
        """Ray batch of keyframe ``index`` re-derived from original pixels at current poses."""
        c = config
        assert self._resolution is not None
        origin, ends, sigmas, greys = self._endpoints(keyframes, store, index, camera, config)
        if ends.shape[0] == 0:
            return occupancy.CellUpdate.empty()
        return occupancy.ray_update(
            origin,
            ends,
            sigmas,
            greys,
            resolution=self._resolution,
            trunc_sigmas=c.occupancy_trunc_sigmas,
            max_sigma_voxels=c.occupancy_max_sigma_voxels,
        )
