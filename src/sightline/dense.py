"""Dense two-view correspondences between keyframes and their surface samples.

Measurement
-----------
Keyframe B (the newer one) is sampled on a regular grid with stride ``s``.  DIS
optical flow (full-resolution patch inversion) proposes ``u_A = u_B + F_BA(u_B)``.
A sample is kept only where the correspondence is *observed*:

* forward/backward — ``|u_B - (u_A + F_AB(u_A))| <= dense_fb_max_px`` (rejects
  occlusions and most non-rigid motion);
* in-image endpoint;
* per-sample sigma — measured, not predicted: the epipolar noise of the pair's samples
  of the same texture, at least ``pixel_sigma_px``.  The texture of a sample is its
  predicted LK-style position sigma ``sigma_I / sqrt(lambda_min)`` over a ``2s+1``
  window, classed by octave; the noise of a class is the robust sigma of its samples'
  distances to the epipolar lines of the pair's own robust fit.  On a test recording it rises
  from 0.9 px (predicted under 0.05 px) through 1.1 (0.15-0.3) and 1.7 (0.6-1.2) to
  3.1 px beyond.  A gate on the predicted sigma (0.15 px) used to stand here; it kept a
  third of the samples and half of the surface's holes were its work.

The stored evidence is the pixel pair plus the grey level at ``u_B``.
``triangulate_pairs`` converts pairs to local points for the *current* poses, so
a pose correction re-derives every surface sample from the original pixels.
There, positive depth in both views, the chi-square(1) Sampson gate (an epipolar
test that rejects independently moving water) and the relative range
uncertainty are enforced.  The range sigma along B's ray is::

    sigma_r = sqrt(r_A^2 + r_B^2) * (sigma_px / f) / sin(alpha)

with ``alpha`` the angle between the two rays.  Each endpoint's independent pixel
error displaces the intersection by ``range * sigma_px / f`` across the ray, and
that transverse error projects onto the range direction by ``1 / sin(alpha)``.
Flow error and pose error are not included; the former is folded into
``sigma_px`` per sample, the latter is not published by the estimator.

Cross-view agreement
--------------------
A pair's epipolar residual only measures flow error *across* the epipolar line;
depth error comes from the component *along* it, which one pair cannot observe.
``cross_view_agreement`` measures it: the surface samples of other keyframe pairs
that share no image with this one (independent pixel noise and flow) are
projected into B, and where one falls in a B sample's grid cell the normalised
range difference ``z = (r_other - r_B) / sqrt(sigma_other^2 + sigma_B^2)`` is
formed.  On a 4K test recording independent views disagree with median |z| of
1.1-1.6 (0.674 if the sigmas were complete) and by 1.6-3 % of range
systematically, which the fused map shows as needles along the viewing rays
.  The estimator therefore scales the range sigma by the
measured ``median|z| / 0.6745`` and takes a sample as evidence when at least one
independent view agrees with it: one flow vector that no other view has seen again
cannot be told from a wrong one.  (With a fixed texture gate in front of it,
confirmation was once rejected: 92 % of the samples were then covered by no
independent view.  Without that gate four in ten are confirmed, and the surface
gained both ways.)
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np
import numpy.typing as npt
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from .camera import Camera
from .epipolar import epipolar_distances_px, sampson_distance_px
from .frames import Config
from .motion import HALF_NORMAL_MEDIAN
from .rigid import Rigid
from .tracks import structure_min_eigenvalue
from .triangulate import triangulate_linear

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class PixelPairs:
    """Observed dense correspondences between keyframes A (older) and B (newer)."""

    frame_a: int
    frame_b: int
    pixels_a: npt.NDArray[np.float32]
    pixels_b: npt.NDArray[np.float32]
    intensity_b: npt.NDArray[np.float32]  # grey at u_B, [0, 1]
    sigma_px: npt.NDArray[np.float32]  # per-sample position sigma: max(pixel_sigma_px, predicted)

    def __post_init__(self) -> None:
        a = np.array(self.pixels_a, dtype=np.float32, copy=True).reshape(-1, 2)
        b = np.array(self.pixels_b, dtype=np.float32, copy=True).reshape(-1, 2)
        g = np.array(self.intensity_b, dtype=np.float32, copy=True).reshape(-1)
        sig = np.array(self.sigma_px, dtype=np.float32, copy=True).reshape(-1)
        if a.shape != b.shape or g.shape != (a.shape[0],) or sig.shape != (a.shape[0],):
            raise ValueError("pixel pair arrays must match")
        for array in (a, b, g, sig):
            array.setflags(write=False)
        object.__setattr__(self, "pixels_a", a)
        object.__setattr__(self, "pixels_b", b)
        object.__setattr__(self, "intensity_b", g)
        object.__setattr__(self, "sigma_px", sig)

    @property
    def count(self) -> int:
        return int(self.pixels_a.shape[0])


@dataclass(frozen=True, slots=True, kw_only=True)
class SurfaceSamples:
    """Local surface points seen from B with range sigma (map units) and grey level.

    ``pixels`` are the B-grid pixels the points were triangulated from: two views of
    the same keyframe sample the same grid, so equal pixels are the same surface
    element and can be compared (see :func:`fuse_views`).
    """

    origin: FloatArray
    points: FloatArray
    range_sigma: FloatArray
    intensity: FloatArray
    pixels: FloatArray
    candidates: int
    rejected_geometry: int
    rejected_uncertainty: int
    contradicted: int = 0  # samples dropped because another view's range disagreed

    def __post_init__(self) -> None:
        n = np.asarray(self.points).shape[0]
        expected = {
            "range_sigma": (n,),
            "intensity": (n,),
            "pixels": (n, 2),
        }
        if np.asarray(self.origin).shape != (3,) or np.asarray(self.points).shape != (n, 3):
            raise ValueError("origin must be one point and points a Y-by-3 batch")
        for name, shape in expected.items():
            if np.asarray(getattr(self, name)).shape != shape:
                raise ValueError(f"{name} must have shape {shape}")
        if n and not np.all(np.isfinite(np.asarray(self.points))):
            raise ValueError("surface points must be finite")
        if n and not np.all(np.asarray(self.range_sigma) > 0.0):
            raise ValueError("range sigma must be positive")


def _flow(
    source: npt.NDArray[np.uint8], target: npt.NDArray[np.uint8], finest_scale: int
) -> npt.NDArray[np.float32]:
    dis = cv2.DISOpticalFlow.create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(int(finest_scale))
    # No variational refinement: it is a smoothness prior that propagates flow
    # across depth discontinuities, so ridge pixels next to sky inherit the sky's
    # near-zero parallax and triangulate too far ("flying pixels", the parallel
    # streaks behind skylines).  Every kept sample is texture- and
    # forward/backward-gated, i.e. observed by its own patch; the prior only
    # ever moved those samples toward their neighbours.
    dis.setVariationalRefinementIterations(0)
    flow = np.zeros((*source.shape[:2], 2), np.float32)
    return np.asarray(dis.calc(source, target, flow), np.float32)


def dense_pairs(
    image_a: npt.NDArray[np.uint8],
    image_b: npt.NDArray[np.uint8],
    frame_a: int,
    frame_b: int,
    camera: Camera,
    config: Config,
    intensity_sigma: float,
) -> PixelPairs:
    """Measure observed dense correspondences on B's stride grid (see module docstring).

    ``camera`` is used to measure this pair's own flow error from the epipolar
    residuals of its kept samples (LMedS essential fit); that measured sigma is a
    lower bound for every sample's position sigma, on top of the configured
    tracking sigma.  A pair whose flow is worse than the prior carries its own
    measured error instead of an assumed one.
    """
    if image_a.shape != image_b.shape or image_a.dtype != np.uint8 or image_b.dtype != np.uint8:
        raise ValueError("images must be uint8 with equal shape")
    height, width = image_b.shape
    s = int(config.dense_stride_px)
    ys, xs = np.mgrid[s // 2 : height : s, s // 2 : width : s]
    xs, ys = xs.ravel(), ys.ravel()
    lam = structure_min_eigenvalue(image_b, 2 * s + 1)[ys, xs]
    with np.errstate(divide="ignore"):
        precision = intensity_sigma / np.sqrt(lam)  # predicted position sigma [px]
    # The two fields are independent and OpenCV releases the GIL: computing them
    # concurrently is bit-identical to the sequential calls.
    with ThreadPoolExecutor(max_workers=2) as pool:
        future_ba = pool.submit(_flow, image_b, image_a, config.dense_finest_scale)
        future_ab = pool.submit(_flow, image_a, image_b, config.dense_finest_scale)
        flow_ba, flow_ab = future_ba.result(), future_ab.result()
    f = flow_ba[ys, xs]
    ax = xs + f[:, 0]
    ay = ys + f[:, 1]
    inside = (ax >= 0.0) & (ax <= width - 1.0) & (ay >= 0.0) & (ay <= height - 1.0)
    # Bilinear sample of the A->B field at the (fractional) correspondence positions.
    coords = np.vstack((np.clip(ay, 0, height - 1), np.clip(ax, 0, width - 1)))
    back = np.column_stack(
        [map_coordinates(flow_ab[:, :, k], coords, order=1, mode="nearest") for k in range(2)]
    )
    round_trip = np.hypot(ax + back[:, 0] - xs, ay + back[:, 1] - ys)
    keep = inside & (round_trip <= config.dense_fb_max_px)
    pixels_a = np.column_stack((ax[keep], ay[keep]))
    pixels_b = np.column_stack((xs[keep], ys[keep])).astype(np.float32)
    sigma = np.full(pixels_a.shape[0], config.pixel_sigma_px)
    distances = epipolar_distances_px(pixels_a, pixels_b, camera)
    if distances is not None:
        octave = np.floor(np.log2(precision[keep]))
        for value in np.unique(octave):
            members = octave == value
            if np.count_nonzero(members) < config.pixel_sigma_min_samples:
                sigma[members] = np.nan  # too few to measure a sigma from: no sample
                continue
            measured = float(np.median(distances[members]) / HALF_NORMAL_MEDIAN)
            sigma[members] = max(config.pixel_sigma_px, measured)
    known = np.isfinite(sigma)
    grey = image_b[ys[keep], xs[keep]].astype(np.float32) / 255.0
    return PixelPairs(
        frame_a=frame_a,
        frame_b=frame_b,
        pixels_a=pixels_a[known],
        pixels_b=pixels_b[known],
        intensity_b=grey[known],
        sigma_px=sigma[known].astype(np.float32),
    )


def triangulate_pairs(
    pairs: PixelPairs, pose_a: Rigid, pose_b: Rigid, camera: Camera, config: Config
) -> SurfaceSamples:
    """Surface samples for the current poses ``T_AL`` and ``T_BL``."""
    if pose_a.target != pairs.frame_a or pose_b.target != pairs.frame_b:
        raise ValueError("poses do not belong to the paired keyframes")
    origin = pose_b.origin_in_target()
    n = pairs.count
    if n == 0:
        return SurfaceSamples(
            origin=origin,
            points=np.empty((0, 3)),
            range_sigma=np.empty(0),
            intensity=np.empty(0),
            pixels=np.empty((0, 2)),
            candidates=0,
            rejected_geometry=0,
            rejected_uncertainty=0,
        )
    pa = pairs.pixels_a.astype(np.float64)
    pb = pairs.pixels_b.astype(np.float64)
    pixels = np.empty((2 * n, 2))
    pixels[0::2], pixels[1::2] = pa, pb
    owner = np.repeat(np.arange(n), 2)
    rot = np.tile(np.stack((pose_a.R, pose_b.R)), (n, 1, 1))
    trans = np.tile(np.stack((pose_a.t, pose_b.t)), (n, 1))
    means, finite = triangulate_linear(camera, pixels, rot, trans, owner, n)
    safe = np.where(finite[:, None], means, 0.0)
    cam_a = safe @ pose_a.R.T + pose_a.t
    cam_b = safe @ pose_b.R.T + pose_b.t
    _, front_a = camera.project_safe(cam_a)
    _, front_b = camera.project_safe(cam_b)
    # A two-view correspondence has one residual degree of freedom: the epipolar
    # (Sampson) distance, chi-square(1) after normalising by the sample's own sigma.
    sigma_px = pairs.sigma_px.astype(np.float64)
    pose_ab = np.broadcast_to(np.column_stack((pose_a.R, pose_a.t)), (n, 3, 4))
    pose_bb = np.broadcast_to(np.column_stack((pose_b.R, pose_b.t)), (n, 3, 4))
    sampson = sampson_distance_px(camera, pa, pb, pose_ab, pose_bb)
    geometric = (
        finite
        & front_a
        & front_b
        & np.isfinite(sampson)
        & (sampson**2 <= config.chi2_1dof * sigma_px**2)
    )
    ray_a = safe - pose_a.origin_in_target()
    ray_b = safe - origin
    range_a = np.linalg.norm(ray_a, axis=1)
    range_b = np.linalg.norm(ray_b, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos_alpha = np.sum(ray_a * ray_b, axis=1) / (range_a * range_b)
        sin_alpha = np.sqrt(np.maximum(1.0 - cos_alpha**2, 0.0))
        focal = 0.5 * (camera.fx + camera.fy)
        # Both endpoints carry independent pixel errors sigma_px; each displaces the
        # triangulated point by (range / focal) across the ray, and that transverse
        # error projects onto B's ray by 1 / sin(alpha) (the convergence angle).
        # Independent terms add in quadrature, hence sqrt(r_A^2 + r_B^2).
        sigma = np.sqrt(range_a**2 + range_b**2) * (sigma_px / focal) / sin_alpha
        relative = sigma / range_b
    certain = geometric & np.isfinite(relative) & (relative <= config.dense_max_relative_sigma)
    return SurfaceSamples(
        origin=origin,
        points=means[certain],
        range_sigma=sigma[certain],
        intensity=pairs.intensity_b[certain].astype(np.float64),
        pixels=pb[certain],
        candidates=n,
        rejected_geometry=int(np.count_nonzero(~geometric)),
        rejected_uncertainty=int(np.count_nonzero(geometric & ~certain)),
    )


def _pixel_keys(pixels: FloatArray) -> npt.NDArray[np.int64]:
    """Exact, collision-free key of a B-grid pixel.

    Image coordinates are non-negative and fit 32 bits; anything else is a caller
    error, not something to wrap silently (a wrapped key would fuse unrelated
    samples).
    """
    uv = np.rint(np.asarray(pixels, np.float64)).astype(np.int64)
    if uv.size and (uv.min() < 0 or uv.max() >= (1 << 32)):
        raise ValueError("pixel coordinates must be non-negative and below 2**32")
    return (uv[:, 0] << 32) | uv[:, 1]


def fuse_views(views: list[SurfaceSamples], chi2_1dof: float) -> SurfaceSamples:
    """Fuse the same keyframe's samples from several partners, rejecting contradictions.

    For a pixel seen by more than one partner the two range estimates are compared
    against their combined sigma (chi-square, one degree of freedom).  Agreeing
    samples are fused by inverse variance; the fused sigma is the *smaller* of the
    two, never the inverse-variance combination: both views share the anchor
    keyframe's pixel, so their errors are correlated and cannot be averaged away.
    A disagreement means one of the two views is wrong - typically flow along the
    epipolar line - and the sample is dropped rather than averaged.  Pixels seen
    by one partner only are kept unchanged.
    """
    if len(views) == 1:
        return views[0]
    fused = views[0]
    gate = float(np.sqrt(chi2_1dof))
    for other in views[1:]:
        if fused.points.shape[0] == 0 or other.points.shape[0] == 0:
            continue
        base = fused.origin
        range_a = np.linalg.norm(fused.points - base, axis=1)
        range_b = np.linalg.norm(other.points - base, axis=1)
        keys_a, keys_b = _pixel_keys(fused.pixels), _pixel_keys(other.pixels)
        order = np.argsort(keys_b)
        keys_b_sorted = keys_b[order]
        at = np.minimum(np.searchsorted(keys_b_sorted, keys_a), keys_b_sorted.size - 1)
        match = keys_b_sorted[at] == keys_a
        b = order[at]

        sigma_a = fused.range_sigma
        combined = np.sqrt(sigma_a**2 + other.range_sigma[b] ** 2)
        agree = np.abs(range_a - range_b[b]) <= gate * combined

        # Keep: primary samples without a counterpart, and agreeing pairs (fused).
        keep = ~match | agree
        contradicted = int(np.count_nonzero(match & ~agree))
        # A secondary-only pixel has no counterpart in the primary: append it.
        extra = np.ones(other.points.shape[0], bool)
        extra[b[match]] = False
        weight_a = 1.0 / np.maximum(sigma_a**2, 1e-300)
        weight_b = 1.0 / np.maximum(other.range_sigma[b] ** 2, 1e-300)
        with np.errstate(invalid="ignore"):
            merged_range = np.where(
                match,
                (weight_a * range_a + weight_b * range_b[b]) / (weight_a + weight_b),
                range_a,
            )
        direction = (fused.points - base) / np.maximum(range_a, 1e-300)[:, None]
        points = base + direction * merged_range[:, None]
        sigma = np.where(match, np.minimum(sigma_a, other.range_sigma[b]), sigma_a)
        fused = SurfaceSamples(
            origin=base,
            points=np.concatenate((points[keep], other.points[extra])),
            range_sigma=np.concatenate((sigma[keep], other.range_sigma[extra])),
            intensity=np.concatenate((fused.intensity[keep], other.intensity[extra])),
            pixels=np.concatenate((fused.pixels[keep], other.pixels[extra])),
            candidates=fused.candidates + other.candidates,
            rejected_geometry=fused.rejected_geometry + other.rejected_geometry,
            rejected_uncertainty=(
                fused.rejected_uncertainty + other.rejected_uncertainty + contradicted
            ),
            contradicted=fused.contradicted + contradicted,
        )
    return fused


@dataclass(frozen=True, slots=True)
class CrossViewAgreement:
    """Per-sample comparison of one keyframe's samples with independent views."""

    agreeing: npt.NDArray[np.int64]  # independent samples in each sample's cell within the gate
    z: FloatArray  # every normalised difference formed (for the sigma-scale estimate)


def cross_view_agreement(
    samples: SurfaceSamples,
    pose_b: Rigid,
    others: Sequence[SurfaceSamples],
    camera: Camera,
    cell_px: float,
    gate_z2: float,
) -> CrossViewAgreement:
    """Compare ``samples`` (seen from B, pose ``T_BL``) with independent samples.

    ``others`` must come from keyframe pairs sharing no image with B's pair.  Each
    of their points is projected into B and assigned to the B sample within
    ``cell_px / sqrt(2)`` pixels (the half diagonal of B's sampling cell), if any.
    Ranges are measured from B's centre; sigmas are each sample's own range sigma
    (the other view's is taken along its own ray, which the small angle between
    neighbouring keyframes makes equivalent to first order).
    """
    n = samples.points.shape[0]
    agreeing = np.zeros(n, np.int64)
    if n == 0 or not others:
        return CrossViewAgreement(agreeing, np.empty(0))
    pixels_b, front_b = camera.project_safe(samples.points @ pose_b.R.T + pose_b.t)
    index_b = np.flatnonzero(front_b)
    if index_b.size == 0:
        return CrossViewAgreement(agreeing, np.empty(0))
    tree = cKDTree(pixels_b[index_b])
    range_b = np.linalg.norm(samples.points - samples.origin, axis=1)
    radius = float(cell_px) / np.sqrt(2.0)
    all_z: list[FloatArray] = []
    for other in others:
        if other.points.shape[0] == 0:
            continue
        pixels_o, front_o = camera.project_safe(other.points @ pose_b.R.T + pose_b.t)
        rows_o = np.flatnonzero(front_o)
        if rows_o.size == 0:
            continue
        distance, nearest = tree.query(pixels_o[rows_o], distance_upper_bound=radius)
        hit = np.isfinite(distance)
        if not hit.any():
            continue
        target = index_b[nearest[hit]]
        source = rows_o[hit]
        range_o = np.linalg.norm(other.points[source] - samples.origin, axis=1)
        sigma = np.sqrt(other.range_sigma[source] ** 2 + samples.range_sigma[target] ** 2)
        z = (range_o - range_b[target]) / sigma
        agreeing += np.bincount(target[z * z <= gate_z2], minlength=n)
        all_z.append(z)
    return CrossViewAgreement(agreeing, np.concatenate(all_z) if all_z else np.empty(0))


__all__ = [
    "CrossViewAgreement",
    "PixelPairs",
    "SurfaceSamples",
    "cross_view_agreement",
    "dense_pairs",
    "triangulate_pairs",
]
