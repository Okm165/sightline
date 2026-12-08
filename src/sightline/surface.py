"""Dense surface reconstruction on a PyTorch device: plane-sweep stereo and sparse TSDF fusion.

Keyframes come in with their final poses (``add_keyframe``) and are kept on the device at
a working resolution (float16).  Once its neighbours are in (``commit``) a keyframe gets a
depth map by plane-sweep multi-view stereo against up to ``sources`` neighbouring keyframes
on both sides in time:

* fronto-parallel planes uniform in inverse depth; each source image is warped onto the
  reference by the plane-induced homography (``grid_sample``),
* cost 1 - ZNCC over a ``window``-sized box (box filters), aggregated over the sources as
  the mean of the best half (robust to occlusion and to views leaving the image),
* winner-take-all with parabolic sub-plane refinement; untextured pixels, a winner on the
  sweep's boundary, a high cost or a second local minimum almost as good are rejected,
* multi-view consistency: a depth is kept when at least ``min_consistent`` source views
  agree - geometrically with a committed view's own depth map where that is known (the
  depth reprojected into the view matches it), photometrically (its own cost at the
  winning plane) otherwise.

The sweep never holds a cost volume: planes are folded, a few at a time, into a streaming
winner-take-all state per pixel (best cost and plane, its neighbours' costs for the
parabola, the four lowest local minima for the ambiguity test, each source's cost at the
best plane), so its workspace is a few images whatever the number of planes.  On a GPU the
per-pixel kernels run compiled (``torch.compile``, built once per process in a background
thread; until then, and on the CPU, the same functions run eagerly).

The surviving depths are fused into a sparse truncated signed-distance field: voxels near
each depth (within +-truncation along its ray, a bounded number of rays at a time) are
visited, their centres projected into the keyframe and updated with the truncated
projective distance (running weighted mean, weight capped);
stored voxels the keyframe sees through (in front of its surface by more than twice the
truncation) are updated as free space, so a wrong surface later views see past fades.
Voxels are int64 keys packed from their indices, kept sorted on the device with float16
distance and weight and uint8 grey (13 bytes each), merged with ``searchsorted``; when
there are more than ``max_voxels`` the least observed ones are dropped.  The surface is the
field's zero crossings, read out by surface nets in bounded chunks.

Every step works in bounded pieces (no allocation grows with the plane count or beyond the
voxel store itself), and an out-of-memory error inside ``commit`` leaves the mapper
consistent: that keyframe is lost, the next one works.  One code path for CUDA, ROCm
(exposed through ``torch.cuda``) and the CPU; numpy at the boundary.  The map's unit is
arbitrary (monocular): the voxel edge is the first fused keyframe's median depth over
``voxels_per_depth`` unless ``voxel_size`` was set before.
"""

from __future__ import annotations

import math
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F

Tensor = torch.Tensor
F64 = npt.NDArray[np.float64]
INF = float("inf")

# Matching and filtering (costs are 1 - ZNCC, in [0, 2]; grey levels in [0, 1]).
MIN_TEXTURE = 2.0 / 255.0  # grey std over the reference window below this: no depth
MAX_COST = 0.4  # aggregated cost of the winning plane must be below this (ZNCC > 0.6)
MAX_AMBIGUITY = 0.8  # best cost over the next-best local minimum's must be below this
PHOTO_COST = 0.4  # a source view whose own cost at the winning plane is below this agrees
GEO_RELATIVE = 0.02  # relative depth agreement with a committed source view's depth map
MIN_SUPPORT = 0.3  # share of kept depths in the 5x5 neighbourhood (speckle removal)
MIN_PARALLAX = 0.005  # source baseline over scene depth below this: not a source
MAX_VIEW_ANGLE = 45.0  # degrees between optical axes beyond which a view is not a source
MAX_PENDING = 64  # uncommitted keyframes kept on the device; the oldest is committed beyond
MAX_DEFERRED = 48  # commits held back while the GPU kernels compile (then done eagerly)
CATCH_UP = 1  # held-back commits done, oldest first, per commit call once compiled
CHUNK_PLANES = 4  # planes folded per step (larger steps compile into slower kernels)
MINIMA = 4  # lowest local minima tracked (enough for the +-2 plane exclusion around the best)
# Fusion and surface extraction.
SAMPLE_SPACING = 0.8  # voxel edges between the samples along a ray in the truncation band
FUSE_PIXELS = 1 << 17  # depth pixels enumerated at once
CARVE_MARGIN = 2.0  # stored voxels further in front of a surface than this many bands are free
STORE_CHUNK = 1 << 22  # stored voxels visited at once (carving, merging, pruning, surface)
MAX_ADD = 1 << 27  # voxels one keyframe/sweep may add; beyond this the pose or depth is garbage
MAX_WEIGHT = 255.0  # observation count cap (the running means keep adapting)
SURFACE_MIN_WEIGHT = 2.0  # observations a voxel needs to contribute to the surface
MAX_JUMP = 1.0  # a normalised TSDF step larger than this across an edge is a discontinuity
COMPILE_MIN_PIXELS = 1 << 16  # smaller working images run eagerly (nothing to gain)

_BITS = 21  # per axis in a packed voxel key
_OFFSET = 1 << (_BITS - 1)
_MASK = (1 << _BITS) - 1
_STEP = (1 << (2 * _BITS), 1 << _BITS, 1)  # key increments of +1 voxel along x, y, z
_OTHERS = ((1, 2), (2, 0), (0, 1))  # the two other axes, right-handed with the edge's axis


@dataclass(frozen=True)
class SurfaceSettings:
    """Dense mapping settings."""

    max_size: int = 960  # MVS runs on keyframes downscaled so the long side <= this (0 = no cap)
    sources: int = 4  # neighbouring keyframes used as MVS source views (both sides in time)
    planes: int = 64  # inverse-depth hypotheses
    window: int = 7  # ZNCC window (odd); 0 = 7 px per 960 px of the working long side
    min_consistent: int = 2  # source views whose depth agrees for a pixel to be kept
    voxels_per_depth: float = 150  # voxel size = median scene depth / this (fixed at first fusion)
    trunc_voxels: float = 4.0  # TSDF truncation in voxels
    max_voxels: int = 30_000_000  # hard cap on stored voxels (prune lowest-weight when exceeded)


@dataclass
class _Keyframe:
    frame_id: int
    image: Tensor  # (H, W) float16 grey in [0, 1] at the working resolution
    pose: F64  # 4x4 world -> camera
    depth_range: tuple[float, float] | None
    committed: bool = False
    depth: Tensor | None = None  # (H, W) float16, 0 where unknown; set by commit


def _centre(pose: F64) -> F64:
    return np.asarray(-pose[:3, :3].T @ pose[:3, 3])


def _relative(ref: F64, src: F64) -> tuple[F64, F64]:
    """(R, t) with X_src = R X_ref + t."""
    r = src[:3, :3] @ ref[:3, :3].T
    return r, src[:3, 3] - r @ ref[:3, 3]


def _pack(ijk: Tensor) -> Tensor:
    """Voxel indices (3, N) int64 -> keys whose order is lexicographic in (i, j, k)."""
    u = ijk + _OFFSET
    return (u[0] << (2 * _BITS)) | (u[1] << _BITS) | u[2]


def _unpack(keys: Tensor) -> Tensor:
    """Keys -> voxel indices (3, N) int64."""
    return (
        torch.stack(((keys >> (2 * _BITS)) & _MASK, (keys >> _BITS) & _MASK, keys & _MASK))
        - _OFFSET
    )


def _valid_range(depth_range: tuple[float, float] | None) -> tuple[float, float] | None:
    if depth_range is None:
        return None
    near, far = float(depth_range[0]), float(depth_range[1])
    if not (math.isfinite(near) and math.isfinite(far) and 0.0 < near < far):
        return None
    return near, far


def _working_size(input_size: tuple[int, int], max_size: int) -> tuple[int, int]:
    """The working image size: the input capped so its long side is ``max_size`` (0 = the
    video's own resolution), never below 16 px."""
    width, height = input_size
    scale = 1.0 if max_size <= 0 else min(1.0, max_size / max(width, height))
    return max(16, round(width * scale)), max(16, round(height * scale))


def _auto_window(width: int, height: int) -> int:
    """The scale-invariant ZNCC window: 7 px per 960 px of the working long side."""
    return max(3, 2 * int(3.5 * max(width, height) / 960.0) + 1)


SURFACE_RESERVE_GB = 0.75  # headroom over the model: allocator fragmentation, source views
VOXEL_BYTES_PEAK = 52.0  # peak bytes per stored voxel (13 stored, plus meshing temporaries)


def memory_gb(settings: SurfaceSettings, width: int, height: int) -> float:
    """Estimated peak GPU memory (GiB) for a working size.

    Measured on one GPU: a 4K drone video at 1920x1080 peaked at 1.72 GB, at 3840x2160 at
    2.39 GB, and at 1920x1080 with ``voxels_per_depth=600`` / ``max_voxels=120M`` at 6.2 GB.
    The voxel store dominates and scales with the budget; the plane sweep adds ~0.1 GB per
    megapixel.  Deliberately a little high: it only presizes the working resolution.
    """
    megapixels = width * height / 1e6
    return 0.45 + 0.10 * megapixels + VOXEL_BYTES_PEAK * settings.max_voxels / 2**30


def warm_shapes(settings: SurfaceSettings, width: int, height: int) -> list[tuple[int, int]]:
    """The working resolution (``max_size``, ``window``) a mapper takes: the kernels to
    compile before the first keyframe."""
    return [(max(_working_size((width, height), settings.max_size)), settings.window)]


# ---------------------------------------------------------------------------------- kernels
# Pure tensor functions of fixed-shape images (or 1-D voxel runs): compiled on a GPU, eager
# otherwise.  Scalars that change between calls are 0-d tensors (no recompilation).


def _box(x: Tensor, size: int) -> Tensor:
    """Mean over a size x size window of (N, C, H, W), separable; zero-padded at the border
    (pixels closer than size // 2 to it are not matched)."""
    r = size // 2
    x = F.avg_pool2d(x, (1, size), stride=1, padding=(0, r))
    return F.avg_pool2d(x, (size, 1), stride=1, padding=(r, 0))


def _match(
    image: Tensor,
    hom: Tensor,
    rho: Tensor,
    ref: Tensor,
    mean_ref: Tensor,
    var_ref: Tensor,
    out: Tensor,
    window: int,
) -> None:
    """``out`` (n, H, W) = 1 - ZNCC of a source warped onto the reference at the planes of
    inverse depths ``rho`` (n,); 2 where the source does not see the pixel.

    ``hom`` (3, 4) maps reference pixel (x, y, 1) and rho to the source's grid_sample
    coordinates (homogeneous): the homography K (R + rho t e3^T) K^-1, normalised.  The
    compiled kernel is fastest one plane and one source per call (batching either is
    slower and multiplies the workspace); eagerly a few planes per call save launches.
    """
    h, w = ref.shape
    n = rho.shape[0]
    x = torch.arange(w, device=ref.device, dtype=torch.float32)[None, None, :]
    y = torch.arange(h, device=ref.device, dtype=torch.float32)[None, :, None]
    r = rho[:, None, None]
    # Behind the source camera z is clamped tiny, which throws the point off the image.
    z = (hom[2, 0] * x + hom[2, 1] * y + hom[2, 2] + r * hom[2, 3]).clamp_min(1e-6)
    gx = (hom[0, 0] * x + hom[0, 1] * y + hom[0, 2] + r * hom[0, 3]) / z
    gy = (hom[1, 0] * x + hom[1, 1] * y + hom[1, 2] + r * hom[1, 3]) / z
    warped = F.grid_sample(
        image[None, None].float().expand(n, 1, h, w),
        torch.stack((gx, gy), -1),
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )[:, 0]
    seen = (gx.abs() <= 1.0) & (gy.abs() <= 1.0)
    moments = _box(torch.stack((warped, warped * warped, warped * ref), 1), window)
    mean = moments[:, 0]
    var = (moments[:, 1] - mean * mean).clamp_min(0.0)
    cov = moments[:, 2] - mean_ref * mean
    zncc = (cov * torch.rsqrt((var * var_ref).clamp_min(1e-12))).clamp(-1.0, 1.0)
    out.copy_(torch.where(seen, 1.0 - zncc, 2.0))


def _best_half(costs: list[Tensor], keep: Tensor) -> Tensor:
    """Elementwise mean of the ``keep`` (0-d) lowest per-source costs (+inf: no source).

    A selection network of elementwise minima and maxima: bubble passes move the smallest
    remaining cost to the front, then the prefix mean of length ``keep`` is picked.
    """
    c = [cost.float() for cost in costs]
    most = (len(c) + 1) // 2
    for i in range(most):
        for j in range(len(c) - 1, i, -1):
            low = torch.minimum(c[j - 1], c[j])
            if i < most - 1:
                c[j] = torch.maximum(c[j - 1], c[j])
            c[j - 1] = low
    total = out = c[0]
    for k in range(1, most):
        total = total + c[k]
        out = torch.where(keep == k + 1, total / (k + 1), out)
    return out


def _insert(value: Tensor, place: Tensor, values: list[Tensor], places: list[Tensor]) -> None:
    """Insert (value, place) into the ascending lists of the lowest local minima."""
    for j in range(len(values)):
        swap = value < values[j]
        values[j], value = torch.where(swap, value, values[j]), torch.where(swap, values[j], value)
        places[j], place = torch.where(swap, place, places[j]), torch.where(swap, places[j], place)


def _sweep_step(
    costs: Tensor,
    first: Tensor,
    count: Tensor,
    keep: Tensor,
    state: list[Tensor],
    out: list[Tensor],
) -> None:
    """Fold planes first .. first + n - 1 (costs (n, sources, H, W)) into the streaming
    winner-take-all state, written to ``out``: best cost, the costs of the planes below and
    above it, the last two planes' costs, the best plane, the ``MINIMA`` lowest local minima
    (value, plane) and each source's own cost at the best plane.  Planes from ``count`` on
    are padding (+inf); the first of them closes the last real plane's local-minimum test,
    as an infinite cost beyond the sweep."""
    sources = costs.shape[1]
    best, below, above, prev, prev2 = state[:5]
    index = state[5].int()
    values = [v.float() for v in state[6 : 6 + MINIMA]]
    places = [p.int() for p in state[6 + MINIMA : 6 + 2 * MINIMA]]
    own = list(state[6 + 2 * MINIMA :])
    for n in range(costs.shape[0]):
        k = first + n
        c = _best_half([costs[n, s] for s in range(sources)], keep)
        c = torch.where(k < count, c, INF)
        above = torch.where(index == k - 1, c, above)
        # Plane k - 1 is a local minimum when below plane k - 2 and not above plane k.
        _insert(torch.where((prev < prev2) & (prev <= c), prev, INF), k - 1, values, places)
        better = c < best  # strict: ties keep the first plane
        best = torch.where(better, c, best)
        below = torch.where(better, prev, below)
        above = torch.where(better, INF, above)
        index = torch.where(better, k, index)
        own = [torch.where(better, costs[n, s], own[s]) for s in range(sources)]
        prev2, prev = prev, c
    fields = (best, below, above, prev, prev2, index, *values, *places, *own)
    for i, value in enumerate(fields):
        out[i].copy_(value)


def _sweep_result(
    state: list[Tensor],
    inverse0: Tensor,
    step: Tensor,
    planes: int,
    var_ref: Tensor,
    interior: Tensor,
) -> tuple[Tensor, Tensor]:
    """Parabolic refinement and the sweep's own tests: (ok, depth (0 where not ok))."""
    best, below, above = state[:3]
    index = state[5].int()
    curve = below - 2.0 * best + above
    usable = (curve > 1e-6) & torch.isfinite(curve)
    offset = torch.where(usable, 0.5 * (below - above) / curve.clamp_min(1e-6), 0.0)
    rho = inverse0 + (index.float() + offset.clamp(-0.5, 0.5)) * step
    # The next-best local minimum more than two planes from the best.
    second = torch.full_like(best, INF)
    for j in reversed(range(MINIMA)):
        far = (state[6 + MINIMA + j].int() - index).abs() > 2
        second = torch.where(far, state[6 + j].float(), second)
    ok = (
        interior
        & (var_ref >= MIN_TEXTURE**2)
        & (index > 0)
        & (index < planes - 1)
        & (best < MAX_COST)
        & (best < MAX_AMBIGUITY * second)
        & (rho > 0)
    )
    return ok, torch.where(ok, 1.0 / rho.clamp_min(1e-12), 0.0)


def _vote(
    depth: Tensor,
    camera: Tensor,
    rotation: Tensor,
    translation: Tensor,
    theirs: Tensor,
    photo: Tensor,
    step: Tensor,
) -> Tensor:
    """Whether a source view agrees with each depth: its own depth (``theirs``, 0 = unknown)
    at the reprojected pixel within max(2 %, half a plane step), else its own matching cost
    at the winning plane (``photo``)."""
    h, w = depth.shape
    fx, fy, cx, cy = camera[0], camera[1], camera[2], camera[3]
    x = torch.arange(w, device=depth.device, dtype=torch.float32)[None, :]
    y = torch.arange(h, device=depth.device, dtype=torch.float32)[:, None]
    px, py = (x - cx) / fx * depth, (y - cy) / fy * depth
    sx = rotation[0, 0] * px + rotation[0, 1] * py + rotation[0, 2] * depth + translation[0]
    sy = rotation[1, 0] * px + rotation[1, 1] * py + rotation[1, 2] * depth + translation[1]
    sz = rotation[2, 0] * px + rotation[2, 1] * py + rotation[2, 2] * depth + translation[2]
    front = sz > 1e-9
    zs = torch.where(front, sz, 1.0)
    u = torch.round(fx * sx / zs + cx)
    v = torch.round(fy * sy / zs + cy)
    inside = front & (u >= 0) & (u <= w - 1) & (v >= 0) & (v <= h - 1)
    # NaN survives a clamp and becomes an index far outside the image: an out-of-bounds
    # read on the GPU (the runtime aborts with a hardware exception).  Such a pixel is not
    # ``inside`` (NaN fails every comparison), so any index in range will do.
    u, v = torch.nan_to_num(u, nan=0.0), torch.nan_to_num(v, nan=0.0)
    pixel = (v.clamp(0, h - 1) * w + u.clamp(0, w - 1)).long()
    seen = theirs.reshape(-1)[pixel].float()
    tolerance = torch.clamp(0.5 * step.abs() * depth, min=GEO_RELATIVE)
    agree = (sz - seen).abs() <= tolerance * seen
    return torch.where(inside & (seen > 0), agree, photo < PHOTO_COST)


def _project(
    keys: Tensor, camera: Tensor, pose: Tensor, size: Tensor, depth: Tensor
) -> tuple[Tensor, Tensor]:
    """Projective signed distance of voxel centres to a depth map's surface (along the ray,
    positive in front), NaN where no depth is seen; and the pixel indices."""
    h, w = depth.shape
    fx, fy, cx, cy = camera[0], camera[1], camera[2], camera[3]
    i = ((keys >> (2 * _BITS)) & _MASK) - _OFFSET
    j = ((keys >> _BITS) & _MASK) - _OFFSET
    k = (keys & _MASK) - _OFFSET
    px, py, pz = (i.float() + 0.5) * size, (j.float() + 0.5) * size, (k.float() + 0.5) * size
    x = pose[0, 0] * px + pose[0, 1] * py + pose[0, 2] * pz + pose[0, 3]
    y = pose[1, 0] * px + pose[1, 1] * py + pose[1, 2] * pz + pose[1, 3]
    z = pose[2, 0] * px + pose[2, 1] * py + pose[2, 2] * pz + pose[2, 3]
    front = z > 1e-9
    zs = torch.where(front, z, 1.0)
    u = torch.round(fx * x / zs + cx)
    v = torch.round(fy * y / zs + cy)
    inside = front & (u >= 0) & (u <= w - 1) & (v >= 0) & (v <= h - 1)
    # NaN survives a clamp and becomes an index far outside the image: an out-of-bounds
    # read on the GPU (the runtime aborts with a hardware exception).  Such a pixel is not
    # ``inside`` (NaN fails every comparison), so any index in range will do.
    u, v = torch.nan_to_num(u, nan=0.0), torch.nan_to_num(v, nan=0.0)
    pixel = (v.clamp(0, h - 1) * w + u.clamp(0, w - 1)).long()
    observed = depth.reshape(-1)[pixel].float()
    norm = torch.sqrt(((u - cx) / fx) ** 2 + ((v - cy) / fy) ** 2 + 1.0)
    distance = (observed - z) * norm
    return torch.where(inside & (observed > 0), distance, float("nan")), pixel


def _carve(
    keys: Tensor,
    tsdf: Tensor,
    weight: Tensor,
    camera: Tensor,
    pose: Tensor,
    size: Tensor,
    depth: Tensor,
    limit: Tensor,
) -> None:
    """Free-space update, in place, of stored voxels further than ``limit`` in front of the
    depth map's surface."""
    distance, _ = _project(keys, camera, pose, size, depth)
    free = distance > limit  # false where NaN
    old = weight.float()
    tsdf.copy_(torch.where(free, (tsdf.float() * old + 1.0) / (old + 1.0), tsdf.float()))
    weight.copy_(torch.where(free, (old + 1.0).clamp_max(MAX_WEIGHT), old))


_KERNELS: dict[str, Callable[..., Any]] = {
    "match": _match,
    "sweep_step": _sweep_step,
    "sweep_result": _sweep_result,
    "vote": _vote,
    "carve": _carve,
}
_DYNAMIC = {"carve"}  # 1-D voxel runs of any length; the image kernels have fixed shapes


class _Compiler:
    """The process's compiled kernels, built once per working camera in a background thread.

    Compiling takes tens of seconds the first time on a machine (seconds from Inductor's
    disk cache afterwards); meanwhile mappers run the same kernels eagerly, so a commit is
    never held up.  Every mapper of the same shape shares the result.  A failure to compile
    leaves the eager kernels in use; an out-of-memory during the build is retried later.
    """

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.build_lock = threading.Lock()  # one build at a time
        self.functions: dict[str, Callable[..., Any]] = {}
        self.ready: set[tuple[Any, ...]] = set()
        self.building: set[tuple[Any, ...]] = set()
        self.failed: dict[tuple[Any, ...], str] = {}
        self.retry: dict[tuple[Any, ...], float] = {}

    def compiling(self, key: tuple[Any, ...]) -> bool:
        with self.lock:
            return key in self.building

    @staticmethod
    def enabled() -> bool:
        return os.environ.get("SIGHTLINE_SURFACE_COMPILE", "1") != "0"

    def compiled(self) -> dict[str, Callable[..., Any]]:
        with self.lock:
            if not self.functions:
                # The compiled kernels are cached on disk (seconds instead of a minute next
                # time); not in /tmp, often RAM-backed and cleared on reboot.  Inductor fixes
                # its cache directory when first imported.
                os.environ.setdefault(
                    "TORCHINDUCTOR_CACHE_DIR", str(Path.home() / ".cache" / "torchinductor")
                )
                from torch._inductor import config as inductor

                if "TORCHINDUCTOR_COMPILE_THREADS" not in os.environ:
                    # More threads spawn a worker pool that keeps ~1 GB of host RAM for the
                    # process's lifetime and compiles these few kernels no faster.
                    inductor.compile_threads = 1
                self.functions = {
                    name: torch.compile(fn, dynamic=name in _DYNAMIC)
                    for name, fn in _KERNELS.items()
                }
            return self.functions

    def request(self, key: tuple[Any, ...], warm: Callable[[], None]) -> None:
        with self.lock:
            if key in self.ready or key in self.building or key in self.failed:
                return
            if time.monotonic() < self.retry.get(key, 0.0):
                return
            self.building.add(key)
        # Not a daemon: exiting while it is inside the GPU runtime crashes the process, so
        # interpreter (and multiprocessing child) shutdown waits for it.
        threading.Thread(
            target=self._build, args=(key, warm), name="sightline-surface-compile", daemon=False
        ).start()

    def _build(self, key: tuple[Any, ...], warm: Callable[[], None]) -> None:
        try:
            with self.build_lock:
                self.compiled()
                warm()
            with self.lock:
                self.ready.add(key)
        except torch.OutOfMemoryError:
            with self.lock:
                self.retry[key] = time.monotonic() + 60.0
        except Exception as problem:  # no Triton, unsupported op, ...: stay eager
            with self.lock:
                self.failed[key] = repr(problem)
        finally:
            with self.lock:
                self.building.discard(key)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


_COMPILER = _Compiler()


class SurfaceMapper:
    """Incremental dense mapping: plane-sweep depth per committed keyframe, fused in a TSDF.

    Constructed with the keyframes' pinhole camera (images of ``width`` x ``height``); the
    attributes ``K``, ``width`` and ``height`` are the working (downscaled) camera the
    stereo runs at, ``voxel_size`` the field's voxel edge once the first keyframe is fused
    (it may be set before the first commit, e.g. for mappers whose voxels are merged).
    ``settings.max_size=0`` keeps the input's own resolution; :meth:`rescale` lowers the
    working side in place when the GPU cannot keep up (the field is resolution-independent).
    """

    def __init__(
        self,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        width: int,
        height: int,
        settings: SurfaceSettings,
        device: torch.device | str,
    ) -> None:
        if settings.window != 0 and (settings.window < 3 or settings.window % 2 == 0):
            raise ValueError("window must be 0 (automatic) or odd and at least 3")
        if settings.planes < 3 or settings.sources < 1 or settings.min_consistent < 1:
            raise ValueError("need at least 3 planes, 1 source and min_consistent >= 1")
        if settings.planes > 32000:
            raise ValueError("at most 32000 planes")
        self.settings = settings
        self._max_voxels = int(settings.max_voxels)
        self.device = torch.device(device)
        self.input_size = (int(width), int(height))
        self._camera_args = (float(fx), float(fy), float(cx), float(cy))
        w, h = _working_size(self.input_size, settings.max_size)
        self.width, self.height = w, h
        self.window = settings.window or _auto_window(w, h)
        sx, sy = w / width, h / height
        self.K = np.array(
            [
                [fx * sx, 0.0, (cx + 0.5) * sx - 0.5],
                [0.0, fy * sy, (cy + 0.5) * sy - 0.5],
                [0, 0, 1],
            ]
        )
        self._camera = self._tensor([self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]])
        self._cache: dict[str, Tensor] = {}
        self._ring: dict[int, _Keyframe] = {}
        self._due: list[int] = []  # requested commits not yet done (held back), in order
        self._done: list[dict[str, float]] = []  # commits not yet reported
        self._last_band: tuple[float, float] | None = None
        self.voxel_size: float | None = None
        self._clear_field()
        self._totals = {
            "committed": 0.0,
            "depth_ms": 0.0,
            "fuse_ms": 0.0,
            "pruned": 0.0,
        }
        self._force_compiled = False  # the compile warm-up's own mapper
        self._compile_key = (str(self.device), h, w, self.window, settings.planes)
        self._compile = (
            self.device.type == "cuda" and h * w >= COMPILE_MIN_PIXELS and _COMPILER.enabled()
        )
        if self._compile:
            _COMPILER.request(self._compile_key, self._warm_up)

    def release(self) -> None:
        """Free the device memory: keyframes, the field and cached tensors.

        The mapper is empty afterwards (the next fused keyframe fixes a new voxel size).
        Dropping the last reference to the mapper frees the same tensors; this also
        returns the allocator's cached blocks to the driver.
        """
        self._ring.clear()
        self._due.clear()
        self._done.clear()
        self._cache.clear()
        self._last_band = None
        self.voxel_size = None
        self._clear_field()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    # ----------------------------------------------------------------- keyframes

    def add_keyframe(
        self,
        frame_id: int,
        image: npt.NDArray[np.uint8],
        pose_cw: F64,
        depth_range: tuple[float, float] | None,
    ) -> None:
        """Keep a keyframe (uint8 grey at the input size, 4x4 world->camera pose) on the device.

        ``depth_range`` is the (near, far) scene depth seen by the keyframe (sparse
        landmarks), or None to derive the sweep's range from neighbouring keyframes.
        """
        if frame_id in self._ring:
            raise ValueError(f"keyframe {frame_id} was already added")
        grey = np.asarray(image)
        if grey.shape != (self.input_size[1], self.input_size[0]):
            raise ValueError(f"image is {grey.shape}, expected {self.input_size[::-1]} grey")
        frame = torch.from_numpy(np.ascontiguousarray(grey, np.uint8)).to(self.device)
        work = frame.float().div_(255.0)
        if (self.height, self.width) != work.shape:
            work = F.interpolate(
                work[None, None],
                size=(self.height, self.width),
                mode="bilinear",
                antialias=True,
                align_corners=False,
            )[0, 0]
        self._ring[int(frame_id)] = _Keyframe(
            int(frame_id),
            work.half().contiguous(),
            self._pose(pose_cw),
            _valid_range(depth_range),
        )
        self._evict()

    @property
    def max_voxels(self) -> int:
        return self._max_voxels

    def commit(self, frame_id: int) -> dict[str, Any]:
        """Depth for a keyframe whose pose is final, fused into the field.

        Commits are done in the order requested.  While the GPU kernels are still being
        compiled (see :meth:`wait_for_kernels`) a commit is held back - the keyframe stays
        in the ring - and the held-back ones are then done ``CATCH_UP`` extra per call, so
        a caller that must keep up with a stream never waits for slow eager kernels;
        :meth:`finish` does whatever is left.

        Returns ``commits``: one dict per keyframe committed by this call (see
        :meth:`finish`; also any the ring had to commit to stay bounded), and for
        compatibility ``committed``: their number (0 for an unknown, already committed or
        held-back keyframe), ``deferred``: commits held back, the last commit's ``frame``,
        ``depth_valid_share``, ``sweep_share``, ``consistent_share``, ``near``, ``far``,
        ``median_depth``, ``voxels`` and ``compiled``, and ``depth_ms`` / ``fuse_ms``
        summed over the call.  An exception (e.g. out of GPU memory) loses one keyframe
        only.
        """
        keyframe = self._ring.get(int(frame_id))
        if keyframe is not None and not keyframe.committed:
            if keyframe.frame_id not in self._due:
                self._due.append(keyframe.frame_id)
            compiling = self._compile and _COMPILER.compiling(self._compile_key)
            if not compiling or self._compiled() or len(self._due) > MAX_DEFERRED:
                count = 0
                while self._due and count < (1 if compiling else 1 + CATCH_UP):
                    due = self._ring.get(self._due.pop(0))
                    if due is not None and not due.committed:
                        self._commit(due)
                        count += 1
                self._evict()
        done, self._done = self._done, []
        stats: dict[str, Any] = {"committed": float(len(done)), "deferred": float(len(self._due))}
        if done:
            stats.update(done[-1])
            stats["committed"] = float(len(done))
            stats["depth_ms"] = sum(d["depth_ms"] for d in done)
            stats["fuse_ms"] = sum(d["fuse_ms"] for d in done)
        stats["commits"] = [self._summary(d) for d in done]
        return stats

    def finish(self) -> list[dict[str, float]]:
        """Commit every keyframe not yet committed, oldest first; one dict per keyframe
        committed since the last report (``frame``, ``valid_share``, ``sweep_share``,
        ``consistent_share``, ``near``, ``far``, ``depth_ms``, ``fuse_ms``, ``voxels``,
        ``compiled``)."""
        self._due.clear()
        for frame_id in sorted(self._ring):
            if not self._ring[frame_id].committed:
                self._commit(self._ring[frame_id])
        self._evict()
        done, self._done = self._done, []
        return [self._summary(d) for d in done]

    def wait_for_kernels(self, timeout: float | None = None) -> bool:
        """Block until the compiled GPU kernels for this working camera are ready - built,
        or loaded from Inductor's on-disk cache (seconds; about a minute the first time on
        a machine) - or ``timeout`` seconds pass; True when they are.  Meant for a worker's
        start, before keyframes arrive (every later mapper of the same shape shares them).
        False at once when they cannot be: on the CPU, compilation disabled
        (``SIGHTLINE_SURFACE_COMPILE=0``) or failed (``stats()["compile_failed"]``); the
        eager kernels are used then.
        """
        if self._force_compiled:
            return True
        if not self._compile:
            return False
        _COMPILER.request(self._compile_key, self._warm_up)
        deadline = None if timeout is None else time.monotonic() + timeout
        while not self._compiled():
            if not _COMPILER.compiling(self._compile_key):
                return self._compiled()
            if deadline is not None and time.monotonic() >= deadline:
                return False
            time.sleep(0.05)
        return True

    def depth_map(self, frame_id: int) -> npt.NDArray[np.float32] | None:
        """A committed keyframe's depth at the working resolution (0 = none) while in the ring."""
        keyframe = self._ring.get(int(frame_id))
        if keyframe is None or keyframe.depth is None:
            return None
        return np.asarray(keyframe.depth.float().cpu().numpy(), np.float32)

    # ------------------------------------------------------------------- outputs

    def points(self) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.uint8]]:
        """Surface points (N, 3) and grey (N,): one per surface-nets cell of the field."""
        vertices, _, grey = self._surface()
        return self._numpy_points(vertices, grey)

    def mesh(
        self,
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int32], npt.NDArray[np.uint8]]:
        """Surface-nets triangle mesh: vertices (N, 3), triangles (M, 3), grey (N,).

        Triangles are wound so their normals point to the observed (free) side.
        """
        vertices, triangles, grey = self._surface()
        points, grey_u8 = self._numpy_points(vertices, grey)
        return points, triangles.cpu().numpy().astype(np.int32), grey_u8

    def save_ply(
        self,
        path: str | Path,
        mesh: bool = True,
        transform: Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]] | None = None,
    ) -> int:
        """Binary little-endian PLY (grey as RGB); returns the triangle (mesh) or point count.

        ``transform`` maps the vertices (N, 3) into another frame before writing.
        """
        if mesh:
            vertices, triangles, grey = self.mesh()
        else:
            vertices, grey = self.points()
            triangles = np.zeros((0, 3), np.int32)
        if transform is not None and len(vertices):
            vertices = transform(np.asarray(vertices, np.float64)).astype(np.float32)
        vertices = np.asarray(vertices, np.float32)
        grey = np.asarray(grey)
        # A non-finite vertex is not a surface point: it is a corrupt record, and writing it
        # turns every viewer into a 1e38 / NaN smear (the same defect the landmark writer
        # had).  Drop it and the faces that used it, by index remap.
        if len(vertices):
            keep = np.all(np.isfinite(vertices), axis=1)
            if not keep.all():
                remap = np.full(keep.size, -1, np.int32)
                remap[keep] = np.arange(int(np.count_nonzero(keep)), dtype=np.int32)
                vertices = vertices[keep]
                grey = grey[keep]
                if triangles is not None and len(triangles):
                    safe = triangles[keep[triangles].all(axis=1)]
                    triangles = remap[safe]
        header = [
            "ply",
            "format binary_little_endian 1.0",
            "comment sightline dense surface",
            f"element vertex {len(vertices)}",
            "property float x",
            "property float y",
            "property float z",
            "property uchar red",
            "property uchar green",
            "property uchar blue",
        ]
        if mesh:
            header += [f"element face {len(triangles)}", "property list uchar int vertex_indices"]
        header.append("end_header")
        vertex_type = np.dtype([("p", "<f4", (3,)), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
        rows = np.empty(len(vertices), vertex_type)
        rows["p"] = vertices
        rows["red"] = rows["green"] = rows["blue"] = grey
        with Path(path).open("wb") as out:
            out.write(("\n".join(header) + "\n").encode("ascii"))
            out.write(rows.tobytes())
            if mesh:
                faces = np.empty(len(triangles), np.dtype([("n", "u1"), ("v", "<i4", (3,))]))
                faces["n"] = 3
                faces["v"] = triangles
                out.write(faces.tobytes())
        return len(triangles) if mesh else len(vertices)

    def stats(self) -> dict[str, float]:
        """Voxel count and edge, keyframes held, memory (MB) and running totals.

        ``held_mb`` is what the mapper keeps between calls (field, keyframe ring, cached
        images); ``vram_mb`` is the same on a GPU (0 on the CPU).  ``device_*_mb`` are the
        process-wide allocator figures of the GPU, whose peak includes a commit's transient
        workspace.  ``compiled`` is 1 once the GPU kernels run compiled.
        """

        def size(*tensors: Tensor | None) -> int:
            return sum(int(t.numel() * t.element_size()) for t in tensors if t is not None)

        store = size(self._keys, self._tsdf, self._weight, self._grey)
        ring = sum(size(k.image, k.depth) for k in self._ring.values())
        held = (store + ring + size(*self._cache.values())) / 2**20
        out = {
            "voxels": float(self._keys.numel()),
            "voxel_size": float("nan") if self.voxel_size is None else self.voxel_size,
            "working": float(max(self.width, self.height)),
            "window": float(self.window),
            "ring": float(len(self._ring)),
            "pending": float(sum(not k.committed for k in self._ring.values())),
            "store_mb": store / 2**20,
            "ring_mb": ring / 2**20,
            "held_mb": held,
            "vram_mb": held if self.device.type == "cuda" else 0.0,
            "compiled": float(self._compiled()),
            "compile_failed": float(self._compile_key in _COMPILER.failed),
            **self._totals,
        }
        if self.device.type == "cuda":
            out["device_allocated_mb"] = torch.cuda.memory_allocated(self.device) / 2**20
            out["device_reserved_mb"] = torch.cuda.memory_reserved(self.device) / 2**20
            out["device_peak_mb"] = torch.cuda.max_memory_allocated(self.device) / 2**20
        return out

    # ------------------------------------------------------------------ internals

    def _tensor(self, array: Any) -> Tensor:
        return torch.as_tensor(np.asarray(array, np.float32), device=self.device)

    def _clear_field(self) -> None:
        self._keys = torch.empty(0, dtype=torch.int64, device=self.device)
        self._tsdf = torch.empty(0, dtype=torch.float16, device=self.device)
        self._weight = torch.empty(0, dtype=torch.float16, device=self.device)
        self._grey = torch.empty(0, dtype=torch.uint8, device=self.device)

    def _cached(self, name: str, make: Callable[[], Tensor]) -> Tensor:
        if name not in self._cache:
            self._cache[name] = make()
        return self._cache[name]

    def _interior(self) -> Tensor:
        """Pixels whose matching window lies inside the image."""

        def make() -> Tensor:
            r, h, w = self.window // 2, self.height, self.width
            inside = torch.zeros((h, w), dtype=torch.bool, device=self.device)
            inside[r : h - r, r : w - r] = True
            return inside

        return self._cached("interior", make)

    def _compiled(self) -> bool:
        return self._force_compiled or (self._compile and self._compile_key in _COMPILER.ready)

    def _kernels(self) -> dict[str, Callable[..., Any]]:
        if self._compiled():
            return _COMPILER.compiled()
        if self._compile:
            _COMPILER.request(self._compile_key, self._warm_up)  # retried after an OOM
        return _KERNELS

    def _warm_up(self) -> None:
        """Compile every kernel for this working camera: a throwaway mapper of the same
        shape maps three synthetic keyframes through the compiled kernels."""
        # The bound method runs after a rescale too: the throwaway mapper must take the
        # mapper's *current* working shape, not ``settings.max_size``'s original one, or the
        # compiled kernels would stay specialised for the old resolution.
        shape = replace(self.settings, max_size=max(self.width, self.height), window=self.window)
        mapper = SurfaceMapper(*self._camera_args, *self.input_size, shape, self.device)
        mapper._force_compiled = True
        try:
            rng = np.random.default_rng(0)
            w, h = self.input_size
            coarse = rng.integers(0, 256, (h // 8 + 2, w // 8 + 2)).astype(np.float32)
            texture = np.kron(coarse, np.ones((8, 8), np.float32))[:h, : w + 64]
            shift = 8  # input pixels between neighbouring keyframes, a plane at 4 depth units
            focal = float(mapper.K[0, 0]) * w / mapper.width  # at the input resolution
            baseline = shift * 4.0 / focal
            for k in range(3):
                pose = np.eye(4)
                pose[0, 3] = -baseline * k
                image = texture[:, shift * k : shift * k + w].astype(np.uint8)
                mapper.add_keyframe(k, image, pose, (1.0, 10.0))
            mapper.commit(1)  # sources without depth
            mapper.commit(0)  # a source with depth, and carving
            # The carving kernel, also on a store larger than one chunk (its slices are then
            # views of a larger tensor: another compiled variant).
            mapper.voxel_size = mapper.voxel_size or 0.05
            keys = torch.arange(8, device=self.device, dtype=torch.int64)
            tsdf, weight = torch.zeros(8, dtype=torch.float16, device=self.device), keys.half()
            depth = torch.ones((self.height, self.width), device=self.device)
            identity, size = mapper._tensor(np.eye(4)[:3]), mapper._tensor(mapper.voxel_size)
            limit = mapper._tensor(1.0)  # distinct from size: aliased inputs compile apart
            for part in (slice(0, 8), slice(0, 4)):
                _COMPILER.compiled()["carve"](
                    keys[part],
                    tsdf[part],
                    weight[part],
                    mapper._camera,
                    identity,
                    size,
                    depth,
                    limit,
                )
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
        finally:
            mapper.release()

    @staticmethod
    def _pose(pose_cw: F64) -> F64:
        pose = np.array(pose_cw, np.float64)
        if pose.shape != (4, 4) or not np.all(np.isfinite(pose)):
            raise ValueError("pose_cw must be a finite 4x4 matrix")
        return pose

    def _clock(self) -> float:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return time.perf_counter()

    def _evict(self) -> None:
        """Bound the ring: commit the oldest pending keyframes beyond ``MAX_PENDING``; drop
        committed keyframes from the front once ``sources`` committed ones follow them."""
        pending = [f for f in sorted(self._ring) if not self._ring[f].committed]
        for frame_id in pending[: max(0, len(pending) - MAX_PENDING)]:
            self._commit(self._ring[frame_id])
        ids = sorted(self._ring)
        while ids and self._ring[ids[0]].committed:
            later = sum(self._ring[f].committed for f in ids[1:])
            if later < self.settings.sources:
                break
            del self._ring[ids.pop(0)]

    def _commit(self, keyframe: _Keyframe) -> dict[str, float]:
        start = self._clock()
        keyframe.committed = True  # an exception below loses this keyframe, nothing else
        self._totals["committed"] += 1.0
        compiled = self._compiled()
        sources = self._sources(keyframe)
        span = self._span(keyframe, sources)
        stats = {
            "committed": 1.0,
            "frame": float(keyframe.frame_id),
            "sources": float(len(sources)),
            "depth_valid_share": 0.0,
            "sweep_share": 0.0,
            "consistent_share": 0.0,
            "near": float("nan"),
            "far": float("nan"),
            "median_depth": float("nan"),
            "compiled": float(compiled),
        }
        fused = start
        if sources and span is not None:
            stats["near"], stats["far"] = span
            depth, sweep_share, consistent_share = self._depth(keyframe, sources, *span)
            depth = torch.where(torch.isfinite(depth), depth, torch.zeros_like(depth))
            stats["sweep_share"] = sweep_share
            stats["consistent_share"] = consistent_share
            valid = depth[depth > 0]
            stats["depth_valid_share"] = valid.numel() / depth.numel()
            keyframe.depth = depth.half()
            fused = self._clock()
            if valid.numel() >= 64:
                # Percentiles of a subsample on the host: the GPU sort they would need costs
                # the process ~300 MB of host RAM for its code objects alone.
                sample = valid[:: valid.numel() // (1 << 16) + 1].cpu().numpy()
                q = [float(v) for v in np.percentile(sample, [2.0, 50.0, 98.0])]
                self._last_band = (q[0], q[2])  # 2nd and 98th percentile
                stats["median_depth"] = q[1]
                if self.voxel_size is None:
                    candidate = q[1] / self.settings.voxels_per_depth
                    if math.isfinite(candidate) and candidate > 0.0:
                        self.voxel_size = candidate
                del valid
                # A depth map without a finite median cannot size the field: nothing of it
                # is fused (it was fused into a field with no voxel edge, and the assertion
                # cost the house video its whole surface).
                if self.voxel_size is not None and math.isfinite(q[1]):
                    self._fuse(keyframe, depth)
        end = self._clock()
        stats["depth_ms"] = 1e3 * (fused - start)
        stats["fuse_ms"] = 1e3 * (end - fused)
        stats["voxels"] = float(self._keys.numel())
        self._totals["depth_ms"] += stats["depth_ms"]
        self._totals["fuse_ms"] += stats["fuse_ms"]
        self._done.append(stats)
        return stats

    @staticmethod
    def _summary(stats: dict[str, float]) -> dict[str, float]:
        """A commit's per-keyframe record."""
        return {
            "frame": stats["frame"],
            "valid_share": stats["depth_valid_share"],
            "sweep_share": stats["sweep_share"],
            "consistent_share": stats["consistent_share"],
            "near": stats["near"],
            "far": stats["far"],
            "depth_ms": stats["depth_ms"],
            "fuse_ms": stats["fuse_ms"],
            "voxels": stats["voxels"],
            "compiled": stats["compiled"],
        }

    def _sources(self, keyframe: _Keyframe) -> list[_Keyframe]:
        """Nearest keyframes in time with parallax, alternating earlier and later ones."""
        ids = sorted(self._ring)
        i = ids.index(keyframe.frame_id)
        sides = [
            iter([self._ring[f] for f in reversed(ids[:i])]),
            iter([self._ring[f] for f in ids[i + 1 :]]),
        ]
        hint = self._scale_hint(keyframe)
        centre = _centre(keyframe.pose)
        axis = keyframe.pose[2, :3]
        min_cos = math.cos(math.radians(MAX_VIEW_ANGLE))

        def usable(other: _Keyframe) -> bool:
            baseline = float(np.linalg.norm(_centre(other.pose) - centre))
            parallax = baseline > (MIN_PARALLAX * hint if hint is not None else 1e-12)
            return parallax and float(other.pose[2, :3] @ axis) >= min_cos

        chosen: list[_Keyframe] = []
        while sides and len(chosen) < self.settings.sources:
            for side in list(sides):
                found = next((other for other in side if usable(other)), None)
                if found is None:
                    sides.remove(side)
                else:
                    chosen.append(found)
                if len(chosen) == self.settings.sources:
                    break
        return chosen

    def _scale_hint(self, keyframe: _Keyframe) -> float | None:
        if keyframe.depth_range is not None:
            return math.sqrt(keyframe.depth_range[0] * keyframe.depth_range[1])
        if self._last_band is not None:
            return math.sqrt(self._last_band[0] * self._last_band[1])
        return None

    def _span(self, keyframe: _Keyframe, sources: list[_Keyframe]) -> tuple[float, float] | None:
        """The sweep's depth range: the keyframe's (or the nearest keyframe's) sparse range
        widened x0.5 / x2, else the last committed depth band so widened, else what the
        widest baseline can resolve (1 to W/4 pixels of disparity)."""
        ranges = [keyframe.depth_range] + [
            self._ring[f].depth_range
            for f in sorted(self._ring, key=lambda f: abs(f - keyframe.frame_id))
        ]
        found = next((r for r in ranges if r is not None), None) or self._last_band
        if found is not None:
            return 0.5 * found[0], 2.0 * found[1]
        if not sources:
            return None
        centre = _centre(keyframe.pose)
        baseline = max(float(np.linalg.norm(_centre(s.pose) - centre)) for s in sources)
        focal = float(self.K[0, 0]) * baseline
        return focal / (0.25 * self.width), focal

    def _homography(self, keyframe: _Keyframe, source: _Keyframe) -> Tensor:
        """(3, 4): reference pixel (x, y, 1) and inverse depth rho to the source's
        homogeneous grid_sample coordinates, K (R + rho t e3^T) K^-1 normalised."""
        rotation, translation = _relative(keyframe.pose, source.pose)
        w, h = self.width, self.height
        normalise = np.array([[2.0 / (w - 1), 0, -1.0], [0, 2.0 / (h - 1), -1.0], [0, 0, 1]])
        project = normalise @ self.K
        fixed = project @ rotation @ np.linalg.inv(self.K)
        return self._tensor(np.column_stack((fixed, project @ translation)))

    def _reference(self, image: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """The reference image (float32) with its window means and variances, each (H, W)."""
        ref = image.float()
        moments = _box(torch.stack((ref, ref * ref))[None], self.window)[0]
        mean = moments[0]
        return ref, mean, (moments[1] - mean * mean).clamp_min(0.0)

    def _depth(
        self, keyframe: _Keyframe, sources: list[_Keyframe], near: float, far: float
    ) -> tuple[Tensor, float, float]:
        """Plane sweep, winner-take-all and consistency: (depth (H, W), shares)."""
        settings = self.settings
        h, w, planes, window = self.height, self.width, settings.planes, self.window
        kernels = self._kernels()
        match, fold = kernels["match"], kernels["sweep_step"]
        reference = self._reference(keyframe.image)
        homographies = [self._homography(keyframe, source) for source in sources]
        step = (1.0 / far - 1.0 / near) / (planes - 1)
        total = math.ceil((planes + 1) / CHUNK_PLANES) * CHUNK_PLANES  # >= one padding plane
        inverse = 1.0 / near + step * torch.arange(total, device=self.device)
        numbers = torch.tensor([planes, (len(sources) + 1) // 2], device=self.device)
        firsts = torch.arange(0, total, CHUNK_PLANES, device=self.device, dtype=torch.int32)
        step_t = self._tensor(step)
        # Per-source costs of a chunk of planes; a missing source's slot keeps the highest
        # cost, 2, never among the best half of the real ones.
        costs = torch.full(
            (CHUNK_PLANES, settings.sources, h, w), 2.0, dtype=torch.float16, device=self.device
        )
        state = self._fresh_state()
        spare = [torch.empty_like(t) for t in state]
        per_call = 1 if self._compiled() else CHUNK_PLANES
        for chunk, first in enumerate(range(0, total, CHUNK_PLANES)):
            for n in range(0, min(CHUNK_PLANES, planes - first), per_call):
                m = min(per_call, planes - first - n)
                for k, homography in enumerate(homographies):
                    match(
                        sources[k].image,
                        homography,
                        inverse[first + n : first + n + m],
                        *reference,
                        costs[n : n + m, k],
                        window,
                    )
            fold(costs, firsts[chunk], numbers[0], numbers[1], state, spare)
            state, spare = spare, state
        del costs, spare
        ok, depth = kernels["sweep_result"](
            state, inverse[0], step_t, planes, reference[2], self._interior()
        )
        # Consistency: votes from the source views that agree with each depth (each
        # source's own cost at the winning plane is its photo-consistency).
        own = state[6 + 2 * MINIMA :]
        del state, reference
        votes = torch.zeros((h, w), dtype=torch.uint8, device=self.device)
        unknown = self._cached(
            "no_depth", lambda: torch.zeros((h, w), dtype=torch.float16, device=self.device)
        )
        for k, source in enumerate(sources):
            rotation, translation = _relative(keyframe.pose, source.pose)
            votes += kernels["vote"](
                depth,
                self._camera,
                self._tensor(rotation),
                self._tensor(translation),
                unknown if source.depth is None else source.depth,
                own[k],
                step_t,
            )
        kept = ok & (votes >= settings.min_consistent)
        kept &= _box(kept[None, None].float(), 5)[0, 0] >= MIN_SUPPORT
        n_ok = int(ok.sum())
        n_kept = int(kept.sum())
        return (
            torch.where(kept, depth, 0.0),
            n_ok / (h * w),
            n_kept / n_ok if n_ok else 0.0,
        )

    def _fresh_state(self) -> list[Tensor]:
        """The streaming winner-take-all state before the first plane."""
        shape, device = (self.height, self.width), self.device
        floats = [torch.full(shape, INF, device=device) for _ in range(5)]
        index = torch.zeros(shape, dtype=torch.int16, device=device)
        values = [torch.full(shape, INF, dtype=torch.float16, device=device) for _ in range(MINIMA)]
        places = [torch.full(shape, -100, dtype=torch.int16, device=device) for _ in range(MINIMA)]
        own = [
            torch.full(shape, 2.0, dtype=torch.float16, device=device)
            for _ in range(self.settings.sources)
        ]
        return [*floats, index, *values, *places, *own]

    def _fuse(self, keyframe: _Keyframe, depth: Tensor) -> None:
        """Carve free space, then update the voxels within the truncation band around each
        depth (enumerated along every depth's ray, ``FUSE_PIXELS`` rays at a time)."""
        assert self.voxel_size is not None
        size = self.voxel_size
        band = self.settings.trunc_voxels * size
        self._carve_store(keyframe, depth)
        fx, fy, cx, cy = (float(v) for v in self._camera.tolist())
        columns = self.width
        flat = depth.reshape(-1)
        valid = torch.nonzero(flat > 0).squeeze(1)
        steps = math.ceil(2.0 * self.settings.trunc_voxels / SAMPLE_SPACING) + 1
        offsets = torch.linspace(-band, band, steps, device=self.device)[:, None]
        to_world = self._tensor(keyframe.pose[:3, :3].T)
        centre = self._tensor(_centre(keyframe.pose))[:, None]
        parts: list[Tensor] = []
        for first in range(0, valid.numel(), FUSE_PIXELS):
            index = valid[first : first + FUSE_PIXELS]
            u = (index % columns).float()
            v = torch.div(index, columns, rounding_mode="floor").float()
            rx, ry = (u - cx) / fx, (v - cy) / fy
            # Samples at +-band along each ray (offsets are distances; depth = distance / |ray|).
            z = flat[index][None] + offsets / torch.sqrt(rx * rx + ry * ry + 1.0)[None]
            cam = torch.stack((rx[None] * z, ry[None] * z, z)).reshape(3, -1)
            scaled = (to_world @ cam + centre) / size
            # A non-finite coordinate floors to the most negative integer, whose absolute
            # value overflows back to negative and passed the range test: corrupted keys and
            # no surface at all (apartment video, an unlinked segment at a guessed scale).
            finite = torch.isfinite(scaled).all(0) & (scaled.abs() < _OFFSET - 2).all(0)
            voxel = torch.floor(torch.where(finite, scaled, 0.0)).long()
            inside = (z.reshape(-1) > 0) & finite
            parts.append(torch.unique(_pack(voxel[:, inside])))
            del z, cam, voxel, inside
        if not parts:
            return
        keys = torch.unique(torch.cat(parts))
        del parts
        if keys.numel() > MAX_ADD:
            # A degenerate keyframe (a bad pose or depth range) can project its whole
            # truncation band into an absurd number of voxels.  Skip it rather than let
            # the store blow up and wedge every later commit.
            raise ValueError(f"{keys.numel()} voxels from one keyframe is degenerate")
        distance, pixel = _project(
            keys, self._camera, self._tensor(keyframe.pose[:3]), self._tensor(size), depth
        )
        use = distance >= -band  # false where NaN (not observed)
        self._merge(
            keys[use],
            (distance[use] / band).clamp_max(1.0),
            keyframe.image.reshape(-1)[pixel[use]].float() * 255.0,
        )

    def _carve_store(self, keyframe: _Keyframe, depth: Tensor) -> None:
        assert self.voxel_size is not None
        carve = self._kernels()["carve"]
        pose = self._tensor(keyframe.pose[:3])
        size = self._tensor(self.voxel_size)
        limit = self._tensor(CARVE_MARGIN * self.settings.trunc_voxels * self.voxel_size)
        for first in range(0, self._keys.numel(), STORE_CHUNK):
            part = slice(first, first + STORE_CHUNK)
            carve(
                self._keys[part],
                self._tsdf[part],
                self._weight[part],
                self._camera,
                pose,
                size,
                depth,
                limit,
            )

    def _merge(
        self, keys: Tensor, tsdf: Tensor, grey: Tensor, weight: Tensor | None = None
    ) -> None:
        """Weighted-mean update of existing voxels, sorted insertion of new ones (keys sorted,
        unique; one observation each unless ``weight`` is given).  The store is replaced
        only once complete, so an exception leaves it consistent."""
        n = self._keys.numel()
        if weight is None:
            weight = torch.ones_like(tsdf)
        if n:
            pos = torch.searchsorted(self._keys, keys)
            at = pos.clamp_max(n - 1)
            found = self._keys[at] == keys
            hit = at[found]
            old = self._weight[hit].float()
            add = weight[found]
            total = old + add
            tsdf_hit = (self._tsdf[hit].float() * old + tsdf[found] * add) / total
            grey_hit = (self._grey[hit].float() * old + grey[found] * add) / total
            self._tsdf[hit] = tsdf_hit.half()
            self._grey[hit] = grey_hit.round().clamp(0, 255).to(torch.uint8)
            self._weight[hit] = total.clamp_max(MAX_WEIGHT).half()
            new = ~found
            keys, tsdf, grey, weight, pos = keys[new], tsdf[new], grey[new], weight[new], pos[new]
        else:
            pos = torch.zeros_like(keys)
        m = keys.numel()
        if m > MAX_ADD:
            # Normal growth is allowed to exceed the cap and is pruned just below; only a
            # single keyframe adding an absurd number is the degenerate case.
            raise ValueError(f"{m} voxels from one keyframe is degenerate")
        if m:
            # Old voxel j moves up by the new keys inserted before it (pos <= j); new key i
            # lands after its pos[i] smaller old keys and the i smaller new keys.
            fields = (
                (self._keys, keys),
                (self._tsdf, tsdf.half()),
                (self._weight, weight.clamp_max(MAX_WEIGHT).half()),
                (self._grey, grey.round().clamp(0, 255).to(torch.uint8)),
            )
            merged = [torch.empty(n + m, dtype=old.dtype, device=self.device) for old, _ in fields]
            placed = pos + torch.arange(m, device=self.device)
            for out, (_, add) in zip(merged, fields, strict=True):
                out[placed] = add
            for first in range(0, n, STORE_CHUNK):
                old_index = torch.arange(first, min(n, first + STORE_CHUNK), device=self.device)
                moved = old_index + torch.searchsorted(pos, old_index, right=True)
                for out, (old, _) in zip(merged, fields, strict=True):
                    out[moved] = old[first : first + STORE_CHUNK]
            self._keys, self._tsdf, self._weight, self._grey = merged
        if self._keys.numel() > self._max_voxels:
            self._prune(int(0.9 * self._max_voxels))

    def _prune(self, target: int) -> None:
        """Keep the ``target`` most observed voxels (ties at the threshold weight split by a
        hash of the key, so no region is favoured), without sorting the store."""
        n = self._keys.numel()
        counts = torch.zeros(256, dtype=torch.float64, device=self.device)
        for first in range(0, n, STORE_CHUNK):
            levels = self._weight[first : first + STORE_CHUNK].float().clamp(0, 255)
            counts += torch.histc(levels, bins=256, min=-0.5, max=255.5).double()
        above = torch.flip(torch.cumsum(torch.flip(counts, (0,)), 0), (0,))  # weight >= level
        level = int(torch.nonzero(above <= target).min()) - 1 if above[-1] <= target else 255
        level = max(level, 0)
        strictly = int(above[level + 1]) if level < 255 else 0
        tied = int(counts[level])
        share = (target - strictly) / max(tied, 1)
        kept_parts: list[list[Tensor]] = [[], [], [], []]
        self._totals["prunes"] = self._totals.get("prunes", 0.0) + 1.0
        salt = int(self._totals["prunes"]) * 2246822519
        for first in range(0, n, STORE_CHUNK):
            part = slice(first, first + STORE_CHUNK)
            keys, weight = self._keys[part], self._weight[part].float()
            # A spatial hash of all three indices (the key's low bits are only z, and a
            # wall is one z-slab), drawn afresh at every prune: the survivors of the last
            # draw would otherwise all pass the next one.
            ijk = _unpack(keys)
            mixed = (ijk[0] * 73856093) ^ (ijk[1] * 19349663) ^ (ijk[2] * 83492791) ^ salt
            lottery = (((mixed * 2654435761) >> 16) & 0xFFFF).float() / 65536.0
            keep = (weight > level) | ((weight == level) & (lottery < share))
            for parts, field in zip(
                kept_parts, (self._keys, self._tsdf, self._weight, self._grey), strict=True
            ):
                parts.append(field[part][keep])
        merged = [torch.cat(parts) for parts in kept_parts]
        self._totals["pruned"] += float(n - merged[0].numel())
        self._keys, self._tsdf, self._weight, self._grey = merged

    def _surface(self, min_weight: float = SURFACE_MIN_WEIGHT) -> tuple[Tensor, Tensor, Tensor]:
        """Surface nets over the sparse field: (vertices (V, 3), triangles (T, 3), grey (V,)).

        Every sign change between 6-neighbouring voxels (both observed ``min_weight``
        times, no discontinuity) is a linear zero crossing; each dual cell (the cube of
        eight voxel centres) holding two or more crossings emits their mean as a vertex,
        and every crossing whose four dual cells all emit one gives a quad (two triangles).
        The store is visited in chunks; only crossings and cells are held.
        """
        empty = (
            torch.zeros((0, 3), device=self.device),
            torch.zeros((0, 3), dtype=torch.int64, device=self.device),
            torch.zeros(0, device=self.device),
        )
        n = self._keys.numel()
        if self.voxel_size is None or n < 2:
            return empty
        size = self.voxel_size
        cell_keys: list[Tensor] = []  # per chunk: unique cells, crossing sums, grey sums, counts
        cell_sums: list[Tensor] = []
        cell_grey: list[Tensor] = []
        cell_count: list[Tensor] = []
        quads: list[Tensor] = []  # per chunk: the four cells around each crossing, cyclic
        flips: list[Tensor] = []
        for first in range(0, n, STORE_CHUNK):
            low_keys = self._keys[first : first + STORE_CHUNK]
            low_tsdf = self._tsdf[first : first + STORE_CHUNK].float()
            low_grey = self._grey[first : first + STORE_CHUNK].float()
            observed = self._weight[first : first + STORE_CHUNK] >= min_weight
            points, greys, cells, flipped = [], [], [], []
            for axis, step in enumerate(_STEP):
                pos = torch.searchsorted(self._keys, low_keys + step).clamp_max(n - 1)
                hit = (self._keys[pos] == low_keys + step) & observed
                hit &= self._weight[pos] >= min_weight
                a = torch.nonzero(hit).squeeze(1)
                b = pos[a]
                ta, tb = low_tsdf[a], self._tsdf[b].float()
                cross = ((ta > 0) != (tb > 0)) & ((ta - tb).abs() <= MAX_JUMP)
                a, b, ta, tb = a[cross], b[cross], ta[cross], tb[cross]
                t = ta / (ta - tb)
                point = (_unpack(low_keys[a]).double() + 0.5) * size
                point[axis] += t.double() * size
                points.append(point.T)
                greys.append(low_grey[a] + t * (self._grey[b].float() - low_grey[a]))
                o1, o2 = _OTHERS[axis]
                low = low_keys[a]
                # Dual cells around the edge, cyclic: shifts (0,0), (0,1), (1,1), (1,0) on (o1, o2).
                cells.append(
                    torch.stack(
                        (low, low - _STEP[o2], low - _STEP[o1] - _STEP[o2], low - _STEP[o1]), 1
                    )
                )
                # That winding's normal is -axis: right when free space is below.
                flipped.append(ta < 0)
            around = torch.cat(cells)
            if around.shape[0] == 0:
                continue
            unique, which = torch.unique(around.reshape(-1), return_inverse=True)
            owner = torch.arange(around.shape[0], device=self.device).repeat_interleave(4)
            sums = torch.zeros((unique.numel(), 3), dtype=torch.float64, device=self.device)
            sums.index_add_(0, which, torch.cat(points)[owner])
            shade = torch.zeros(unique.numel(), device=self.device)
            shade.index_add_(0, which, torch.cat(greys)[owner])
            cell_keys.append(unique)
            cell_sums.append(sums)
            cell_grey.append(shade)
            cell_count.append(torch.bincount(which, minlength=unique.numel()))
            quads.append(around)
            flips.append(torch.cat(flipped))
        if not cell_keys:
            return empty
        # A cell's crossings can come from two chunks (its voxels straddle a chunk border).
        cell, which = torch.unique(torch.cat(cell_keys), return_inverse=True)
        total = torch.zeros((cell.numel(), 3), dtype=torch.float64, device=self.device)
        total.index_add_(0, which, torch.cat(cell_sums))
        shade = torch.zeros(cell.numel(), device=self.device).index_add_(
            0, which, torch.cat(cell_grey)
        )
        count = torch.zeros(cell.numel(), dtype=torch.int64, device=self.device).index_add_(
            0, which, torch.cat(cell_count)
        )
        del cell_keys, cell_sums, cell_grey, cell_count, which
        emits = count >= 2
        vertex = torch.cumsum(emits, 0) - 1
        triangles: list[Tensor] = []
        for around, flip in zip(quads, flips, strict=True):
            corner = torch.searchsorted(cell, around)
            complete = emits[corner].all(1)
            quad = vertex[corner[complete]]
            quad = torch.where(flip[complete][:, None], quad.flip(1), quad)
            triangles.append(torch.cat((quad[:, [0, 1, 2]], quad[:, [0, 2, 3]])))
        counted = count[emits].to(torch.float64)
        return (
            (total[emits] / counted[:, None]).float(),
            torch.cat(triangles),
            (shade[emits] / counted.float()),
        )

    @staticmethod
    def _numpy_points(
        vertices: Tensor, grey: Tensor
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.uint8]]:
        shade = torch.round(grey.clamp(0.0, 255.0)).to(torch.uint8)
        return vertices.cpu().numpy().astype(np.float32), shade.cpu().numpy()


__all__ = ["SurfaceMapper", "SurfaceSettings", "warm_shapes"]
