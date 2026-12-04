"""Truncated signed-distance surface fusion: a reusable kernel that knows only rays.

Inputs are a ray origin, endpoints and per-endpoint range sigma, all in L; the
kernel knows nothing about videos, tracks or calibration.

Sensor model (one batch = one keyframe's rays)
----------------------------------------------
An endpoint at range ``d`` along its ray with range sigma ``s`` says: the surface
crosses the ray at range ``d`` and the measurement error along the ray is
``N(0, s^2)``.  For a cell whose centre lies at range ``t`` on the ray:

* **surface evidence** (``|t - d| <= mu``, ``mu = trunc_sigmas * s``): the signed
  residual ``x = t - d`` (negative in front of the surface) with weight
  ``w = (h / s)^2 * dropoff(x)``, ``h`` the voxel edge, where ``dropoff`` is 1
  for ``x <= h`` and falls linearly to 0 at ``x = mu`` (behind-surface dropoff,
  Voxblox-style: cells well behind the surface must not corroborate it).
* **traversal evidence** (``t < d - mu``): the ray passed through the cell and
  placed the surface more than ``3 s`` behind it.  This is qualitative
  ("the surface is not here") and is stored as a per-cell count of the batches that
  saw through the cell.  It does not move the fused distance; it decides, by majority,
  whether the cell is a surface at all (see :meth:`EvidenceGrid.publish`).
* cells more than ``mu`` behind the surface, and never-sampled cells, stay
  unknown.  Rays with ``s > max_sigma_voxels * h`` carry no evidence.

Each ray is walked from the camera to ``d + mu`` (step ``h/2``) only to find the cells it
crosses.  A cell it crosses takes one sample from it, at the cell's centre - the point the
surface is later read at (the zero crossing is interpolated between centres) - whatever the
number of steps that fell inside the cell.

Within a batch each cell takes at most one update per channel: the exact
inverse-variance fusion of its surface samples (``x_bar = sum(w x)/sum(w)``,
``w_bar = sum(w)``) and a single traversal mark.

Across batches the grid keeps the running weighted mean
``W' = W + w_bar``, ``D' = (W D + w_bar x_bar) / W'``.  Up to float rounding this does
not depend on batch order, and a replay of the same batches in the same order is exact.
The fused posterior of the surface position along the ray is ``N(D, h/sqrt(W))`` in range units
(``W`` is dimensionless), i.e. ``N(D, 1/W)`` measured in voxels.

Published occupancy probability
-------------------------------
For a cell with surface evidence the published log odds are exactly
``logit P(surface centre inside the cell | fused measurements)``, integrating the
fused Gaussian over the cell's along-ray extent, approximated by the symmetric
interval ``[-h/2, h/2]`` around the cell centre (the exact extent depends on the
ray/normal angle, which a voxel grid does not store; at grazing angles the true
interval is wider, so the published probability is conservative there):

    p = Phi((h/2 - |D|)/sigma_D) - Phi((-h/2 - |D|)/sigma_D),  sigma_D = 1/sqrt(W).

A cell with only traversal evidence keeps ``D = 0, W = 0`` and log odds
``-clamp`` (P ~ 0.03: every ray through it put the surface behind; the exact
number of traversals is in ``free``).  ``p > 0.5`` is "occupied".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.special import ndtr

from .frames import VOXEL_AXIS_LIMIT, VoxelMap, pack_voxel_keys, unpack_voxel_keys

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
_SAMPLE_BUDGET = 4_000_000  # ray samples materialised per chunk


def _sorted_unique(keys: IntArray) -> IntArray:
    """Sorted distinct values.  ``np.unique`` without ``return_inverse`` takes a hash path that
    is ~40x slower than sorting for int64 keys (NumPy 2.5, measured on 3M keys)."""
    ordered = np.sort(keys)
    if ordered.size < 2:
        return ordered
    first = np.empty(ordered.size, bool)
    first[0] = True
    np.not_equal(ordered[1:], ordered[:-1], out=first[1:])
    return ordered[first]


def voxel_keys(points: npt.ArrayLike, resolution: float) -> tuple[IntArray, npt.NDArray[np.bool_]]:
    """Keys of ``floor(X / h)`` and an in-range mask; out-of-range points get key -1."""
    array = np.asarray(points, np.float64).reshape(-1, 3)
    with np.errstate(invalid="ignore"):
        # In-place floor on the freshly allocated quotient saves one (N, 3) pass.
        scaled = array / float(resolution)
        np.floor(scaled, out=scaled)
    # Reduction-free validity: NaN or +-inf in any coordinate makes x+y+z
    # non-finite, and the range test is a plain elementwise conjunction.
    # (Two row reductions per call measured 3x slower than this.)
    x, y, z = scaled[:, 0], scaled[:, 1], scaled[:, 2]
    inside = np.isfinite(x + y + z)
    inside &= (x >= -VOXEL_AXIS_LIMIT) & (x < VOXEL_AXIS_LIMIT)
    inside &= (y >= -VOXEL_AXIS_LIMIT) & (y < VOXEL_AXIS_LIMIT)
    inside &= (z >= -VOXEL_AXIS_LIMIT) & (z < VOXEL_AXIS_LIMIT)
    keys = np.full(array.shape[0], -1, np.int64)
    if np.any(inside):
        keys[inside] = pack_voxel_keys(scaled[inside].astype(np.int64))
    return keys, inside


def posterior_sigma_voxels(weight: npt.ArrayLike) -> FloatArray:
    """Posterior sigma of a cell's surface position, in voxel edges (inf without evidence).

    The fused range residual has sigma ``h/sqrt(W)`` (weights are dimensionless
    ``(h/sigma)^2``), so ``1/sqrt(W)`` in voxel edges.  Zero crossings interpolate the field
    between cell centres, so the surface is placed below one voxel: on a known oblique
    plane the vertex scatter is 0.05 voxel edges against a claimed 0.04.  The sigma is
    conditional on the estimated poses.
    """
    w = np.asarray(weight, np.float64)
    with np.errstate(divide="ignore"):
        return np.asarray(
            np.where(w > 0.0, 1.0 / np.sqrt(np.maximum(w, 1e-300)), np.inf), np.float64
        )


def surface_probability(
    distance: npt.ArrayLike, weight: npt.ArrayLike, resolution: float
) -> FloatArray:
    """P(surface centre inside the voxel | fused signed-distance Gaussian).

    Cells with ``weight == 0`` carry no surface evidence (traversal-only cells
    are published empty by :meth:`EvidenceGrid.publish`, not here).
    """
    h = float(resolution)
    d = np.abs(np.asarray(distance, np.float64))
    # Weights are dimensionless (h/sigma)^2, so the fused posterior sigma in
    # range units is h / sqrt(W); this keeps the probability scale-invariant.
    sigma_d = h / np.sqrt(np.maximum(np.asarray(weight, np.float64), 1e-300))
    upper = ndtr((0.5 * h - d) / sigma_d)
    lower = ndtr((-0.5 * h - d) / sigma_d)
    return np.asarray(np.clip(upper - lower, 0.0, 1.0), np.float64)


@dataclass(frozen=True, slots=True)
class CellUpdate:
    """One batch's per-cell fused measurement, keys sorted and unique."""

    keys: IntArray
    distance: FloatArray  # fused signed range residual; 0.0 with weight 0 when traversal-only
    weight: FloatArray  # summed inverse variance, 0 for traversal-only cells
    free: npt.NDArray[np.bool_]  # traversed with the surface more than 3 sigma behind
    hit: npt.NDArray[np.bool_]
    intensity: FloatArray  # mean grey of the batch's endpoint samples, NaN without hits

    @classmethod
    def empty(cls) -> CellUpdate:
        return cls(
            np.empty(0, np.int64),
            np.empty(0),
            np.empty(0),
            np.empty(0, bool),
            np.empty(0, bool),
            np.empty(0),
        )


def ray_update(
    origin: npt.ArrayLike,
    endpoints: npt.ArrayLike,
    sigma: npt.ArrayLike,
    intensity: npt.ArrayLike,
    *,
    resolution: float,
    trunc_sigmas: float,
    max_sigma_voxels: float,
) -> CellUpdate:
    """Surface and traversal evidence of one batch of rays sharing ``origin`` (L, map units)."""
    h = float(resolution)
    if not (np.isfinite(h) and h > 0.0):
        raise ValueError("resolution must be positive")
    if not (trunc_sigmas > 0.0 and max_sigma_voxels > 0.0):
        raise ValueError("trunc_sigmas and max_sigma_voxels must be positive")
    start = np.asarray(origin, np.float64).reshape(3)
    ends = np.asarray(endpoints, np.float64).reshape(-1, 3)
    sig = np.asarray(sigma, np.float64).reshape(-1)
    grey = np.asarray(intensity, np.float64).reshape(-1)
    if sig.shape[0] != ends.shape[0] or grey.shape[0] != ends.shape[0]:
        raise ValueError("sigma and intensity need one value per endpoint")
    if not np.all(np.isfinite(start)):
        raise ValueError("ray origin must be finite")
    delta = ends - start
    dist = np.linalg.norm(delta, axis=1)
    ok = np.all(np.isfinite(ends), axis=1) & np.isfinite(sig) & (sig > 0.0) & (dist > h)
    # An endpoint outside the index range has no cell; the range also bounds every ray's length.
    ok &= (sig <= max_sigma_voxels * h) & voxel_keys(ends, h)[1]
    ends, delta, dist, sig, grey = ends[ok], delta[ok], dist[ok], sig[ok], grey[ok]
    if dist.size == 0:
        return CellUpdate.empty()
    direction = delta / dist[:, None]
    # The band must span at least one cell on each side of the surface: a band narrower than
    # a voxel leaves only the endpoint cell with surface evidence, so the zero crossing exists
    # only where that one-cell layer happens to change sign (KinectFusion's truncation rule:
    # at least one untruncated voxel either side).  Measured on a test recording: 40 % of landmarks
    # have sigma < h/6, i.e. a 3-sigma band under half a cell.
    mu = np.maximum(trunc_sigmas * sig, 2.0 * h)

    # Endpoint cells carry the hit flag and the observed grey level.  Their surface sample,
    # like every cell's, is the signed distance from the cell *centre* to the measured
    # endpoint along the ray: the surface is read back by interpolating between centres, so
    # a value taken anywhere else in the cell - zero at the endpoint, or the residual at the
    # walking step that happened to fall inside - displaces the crossing by up to 0.87 h in a
    # pattern locked to the lattice (the clustering on voxel edges visible in the panels).
    hit_keys, _ = voxel_keys(ends, h)
    hit_n = hit_keys.size
    hit_centres = h * (unpack_voxel_keys(hit_keys) + 0.5)
    hit_t = np.einsum("ij,ij->i", hit_centres - start, direction)

    surface_keys: list[IntArray] = [hit_keys]
    surface_x: list[FloatArray] = [hit_t - dist]
    surface_w: list[FloatArray] = [(h / sig) ** 2]
    free_parts: list[IntArray] = []

    # Half-voxel steps: no cell a ray crosses near its middle is stepped over.
    step = 0.5 * h
    span = dist + mu - step
    count = np.floor(span / step).astype(np.int64) + 1
    width = int(count.max())
    t = step + step * np.arange(width)
    chunk = max(1, _SAMPLE_BUDGET // width)
    for s in range(0, dist.size, chunk):
        r = np.arange(s, min(s + chunk, dist.size))
        valid = np.arange(width) < count[r, None]
        samples = start + direction[r, None, :] * t[:, None]
        keys, inside = voxel_keys(samples.reshape(-1, 3), h)
        # A cell is convex: the steps a ray takes inside it are consecutive, so the
        # first of each run is the ray's one visit to the cell.
        visit = np.ones(valid.shape, bool)
        crossed = keys.reshape(valid.shape)
        visit[:, 1:] = crossed[:, 1:] != crossed[:, :-1]
        keep = valid.reshape(-1) & inside & visit.reshape(-1)
        if not np.any(keep):
            continue
        keys_k = keys[keep]
        ray_k = np.broadcast_to(r[:, None], valid.shape).reshape(-1)[keep]
        centres = h * (unpack_voxel_keys(keys_k) + 0.5)
        residual = np.einsum("ij,ij->i", centres - start, direction[ray_k]) - dist[ray_k]
        # The endpoint's own cell already has its sample (above).
        band = (np.abs(residual) <= mu[ray_k]) & (keys_k != hit_keys[ray_k])
        in_front = residual < -mu[ray_k]
        if np.any(band):
            x = residual[band]
            behind = x > h
            with np.errstate(divide="ignore", invalid="ignore"):
                drop = np.where(
                    behind,
                    np.clip(
                        (mu[ray_k[band]] - x) / np.maximum(mu[ray_k[band]] - h, 1e-300),
                        0.0,
                        1.0,
                    ),
                    1.0,
                )
            surface_keys.append(keys_k[band])
            surface_x.append(x)
            surface_w.append((h / sig[ray_k[band]]) ** 2 * drop)
        if np.any(in_front):
            free_parts.append(_sorted_unique(keys_k[in_front]))

    keys_all = np.concatenate(surface_keys)
    free_all = _sorted_unique(np.concatenate(free_parts)) if free_parts else np.empty(0, np.int64)
    if keys_all.size == 0 and free_all.size == 0:
        return CellUpdate.empty()
    if keys_all.size:
        values = np.concatenate(surface_x)
        weights = np.concatenate(surface_w)
        unique, inverse = np.unique(keys_all, return_inverse=True)
        w_sum = np.bincount(inverse, weights, minlength=unique.size)
        wx_sum = np.bincount(inverse, weights * values, minlength=unique.size)
        any_hit = np.zeros(unique.size, bool)
        np.logical_or.at(any_hit, inverse[:hit_n], True)
        grey_sum = np.bincount(inverse[:hit_n], np.nan_to_num(grey), minlength=unique.size)
        grey_n = np.bincount(inverse[:hit_n], np.ones(hit_n), minlength=unique.size)
        with np.errstate(divide="ignore", invalid="ignore"):
            fused = np.where(w_sum > 0.0, wx_sum / np.where(w_sum > 0.0, w_sum, 1.0), np.nan)
        surface_keys_out, distance_out, weight_out = unique, fused, w_sum
        hit_out, grey_mean_out = any_hit, grey_sum / np.maximum(grey_n, 1)
    else:
        surface_keys_out = np.empty(0, np.int64)
        distance_out = weight_out = np.empty(0)
        hit_out = np.empty(0, bool)
        grey_mean_out = np.empty(0)

    # Merge: surface channel wins over traversal marks of the same batch.
    if free_all.size and surface_keys_out.size:
        # Both arrays are already sorted; np.intersect1d/setdiff1d would sort them
        # again (measured: 1.6 s of a 1.9 s ray_update on 1.3M free keys).  Binary
        # search the smaller (surface) array instead.
        at = np.searchsorted(surface_keys_out, free_all)
        at_clipped = np.minimum(at, surface_keys_out.size - 1)
        shared_mask = surface_keys_out[at_clipped] == free_all
        free_only = free_all[~shared_mask]
        keys = np.concatenate([surface_keys_out, free_only])
        order = np.argsort(keys, kind="stable")
        keys = keys[order]
        distance = np.concatenate([distance_out, np.full(free_only.size, np.nan)])[order]
        weight = np.concatenate([weight_out, np.zeros(free_only.size)])[order]
        free = np.concatenate(
            [np.zeros(surface_keys_out.size, bool), np.ones(free_only.size, bool)]
        )[order]
        hit = np.concatenate([hit_out, np.zeros(free_only.size, bool)])[order]
        intensity = np.concatenate([grey_mean_out, np.full(free_only.size, np.nan)])[order]
    elif free_all.size:
        keys = free_all
        distance = np.full(keys.size, np.nan)  # normalised to 0.0 with weight 0 below
        weight = np.zeros(keys.size)
        free = np.ones(keys.size, bool)
        hit = np.zeros(keys.size, bool)
        intensity = np.full(keys.size, np.nan)
    else:
        keys = surface_keys_out
        distance, weight, free, hit, intensity = (
            distance_out,
            weight_out,
            np.zeros(keys.size, bool),
            hit_out,
            grey_mean_out,
        )
    finite = np.isfinite(distance)
    return CellUpdate(
        keys=keys,
        distance=np.where(finite, distance, 0.0),
        weight=weight,
        free=free,
        hit=hit,
        intensity=intensity,
    )


class EvidenceGrid:
    """Mutable sparse accumulator of the fused signed-distance field and counts."""

    def __init__(self, resolution: float) -> None:
        if not (np.isfinite(resolution) and resolution > 0.0):
            raise ValueError("resolution must be positive")
        self.resolution = float(resolution)
        self.keys: IntArray = np.empty(0, np.int64)
        self.distance: FloatArray = np.empty(0)
        self.weight: FloatArray = np.empty(0)
        self.seen: npt.NDArray[np.uint32] = np.empty(0, np.uint32)
        self.hits: npt.NDArray[np.uint32] = np.empty(0, np.uint32)
        self.free: npt.NDArray[np.uint32] = np.empty(0, np.uint32)
        self.intensity_sum: FloatArray = np.empty(0)

    def copy(self, reserve: IntArray | None = None) -> EvidenceGrid:
        """An independent copy, optionally with empty cells for the keys in ``reserve``.

        ``reserve`` is sorted and unique.  An empty cell (``seen == 0``: no batch has touched
        it) is filled by the first batch that touches it exactly as a new cell would be, so
        copying with the cells of several batches reserved and then adding those batches
        gives the arrays that adding them to a plain copy gives - with one insertion into
        each array instead of one per batch, and an insertion copies the whole array (on
        a test recording at 35 M cells: ten batches, 42 s of a 70 s map revision).
        """
        other = EvidenceGrid(self.resolution)
        at = np.empty(0, np.int64)
        if reserve is not None and reserve.size:
            pos = np.searchsorted(self.keys, reserve)
            inside = pos < self.keys.size
            held = np.zeros(reserve.size, bool)
            held[inside] = self.keys[pos[inside]] == reserve[inside]
            at, reserve = pos[~held], reserve[~held]
        if at.size == 0:
            other.keys = self.keys.copy()
            other.distance, other.weight = self.distance.copy(), self.weight.copy()
            other.seen = self.seen.copy()
            other.hits, other.free = self.hits.copy(), self.free.copy()
            other.intensity_sum = self.intensity_sum.copy()
            return other
        assert reserve is not None
        zero = np.uint32(0)
        other.keys = np.insert(self.keys, at, reserve)
        other.distance = np.insert(self.distance, at, 0.0)
        other.weight = np.insert(self.weight, at, 0.0)
        other.seen = np.insert(self.seen, at, zero)
        other.hits = np.insert(self.hits, at, zero)
        other.free = np.insert(self.free, at, zero)
        other.intensity_sum = np.insert(self.intensity_sum, at, 0.0)
        return other

    def add(self, update: CellUpdate) -> None:
        """Fuse one batch into the grid (searchsorted merge)."""
        if update.keys.size == 0:
            return
        if np.any(np.diff(update.keys) <= 0):
            raise ValueError("update keys must be sorted and unique")
        if np.any(update.weight < 0.0) or not np.all(np.isfinite(update.distance)):
            raise ValueError("update distances must be finite and weights non-negative")
        pos = np.searchsorted(self.keys, update.keys)
        found = np.zeros(update.keys.size, bool)
        inb = pos < self.keys.size
        found[inb] = self.keys[pos[inb]] == update.keys[inb]
        grey = np.where(update.hit, update.intensity, 0.0)
        idx = pos[found]
        has_surface = update.weight[found] > 0.0
        # Running inverse-variance fusion of the surface channel; traversal-only
        # updates leave D and W untouched (free evidence can never erase a surface).
        w_old = self.weight[idx]
        w_add = np.where(has_surface, update.weight[found], 0.0)
        w_sum = w_old + w_add
        with np.errstate(divide="ignore", invalid="ignore"):
            blended = np.where(
                has_surface & (w_sum > 0.0),
                (w_old * self.distance[idx] + w_add * update.distance[found])
                / np.where(w_sum > 0.0, w_sum, 1.0),
                self.distance[idx],
            )
        # A reserved cell's first surface sample is stored as it is, like a new cell's
        # (``(0 D + w x) / w`` equals ``x`` only up to rounding).
        blended = np.where(has_surface & (self.seen[idx] == 0), update.distance[found], blended)
        self.distance[idx] = np.where(np.isfinite(blended), blended, self.distance[idx])
        self.weight[idx] = w_sum
        self.seen[idx] += np.uint32(1)
        self.hits[idx] += update.hit[found].astype(np.uint32)
        self.free[idx] += update.free[found].astype(np.uint32)
        self.intensity_sum[idx] += np.nan_to_num(grey[found])
        new = np.flatnonzero(~found)
        if new.size:
            at = pos[new]
            self.keys = np.insert(self.keys, at, update.keys[new])
            self.distance = np.insert(self.distance, at, update.distance[new])
            self.weight = np.insert(self.weight, at, update.weight[new])
            self.seen = np.insert(self.seen, at, np.ones(new.size, np.uint32))
            self.hits = np.insert(self.hits, at, update.hit[new].astype(np.uint32))
            self.free = np.insert(self.free, at, update.free[new].astype(np.uint32))
            self.intensity_sum = np.insert(self.intensity_sum, at, np.nan_to_num(grey[new]))

    def publish(self, clamp: float, batch_correlation: float = 0.0) -> VoxelMap:
        """Derive the Bernoulli occupancy posterior from the fused field.

        Batches that share an image have correlated range errors, so ``n`` of them
        carry the information of fewer than ``n``: the variance of their weighted
        mean is larger by ``1 + (n - 1) * rho`` (equicorrelated generalised least
        squares).  The published weight is discounted once, here, so the
        probability, the log odds and every consumer of the archive see the same
        honest sigma.  ``rho = 0`` reproduces naive independent fusion.
        """
        with np.errstate(invalid="ignore", divide="ignore"):
            intensity = np.where(
                self.hits > 0, self.intensity_sum / np.maximum(self.hits, 1), np.nan
            )
        if batch_correlation > 0.0:
            n = np.maximum(self.seen.astype(np.float64), 1.0)
            effective = self.weight / (1.0 + (n - 1.0) * float(batch_correlation))
        else:
            effective = self.weight
        # A cell is a surface when at least as many batches saw one in it as saw through it
        # to something farther: two kinds of observation of equal standing, so the majority.
        # Patch flow gives the pixels beside a near object that object's depth, in every
        # view alike; the rays to what is behind pass through those cells, and are the only
        # evidence against them.  (Any single traversal as a veto removes half of the true
        # surface on a test recording.)
        effective = np.where(self.free > self.seen - self.free, 0.0, effective)
        # The posterior is evaluated where there is surface evidence only: most cells of a
        # map are traversal-only.
        surface = effective > 0.0
        probability = np.where(self.free > 0, 1.0 / (1.0 + np.exp(clamp)), 0.0)
        probability[surface] = surface_probability(
            self.distance[surface], effective[surface], self.resolution
        )
        with np.errstate(divide="ignore"):
            log_odds = np.log(probability / np.clip(1.0 - probability, 1e-12, 1.0))
        return VoxelMap(
            resolution=self.resolution,
            keys=self.keys,
            distance=np.where(surface, self.distance, 0.0).astype(np.float32),
            weight=effective.astype(np.float32),
            log_odds=np.clip(log_odds, -clamp, clamp).astype(np.float32),
            seen=self.seen,
            hits=self.hits,
            free=self.free,
            intensity=intensity.astype(np.float32),
        )


__all__ = [
    "CellUpdate",
    "EvidenceGrid",
    "posterior_sigma_voxels",
    "ray_update",
    "surface_probability",
    "voxel_keys",
]
