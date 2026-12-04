"""Corner selection by predicted tracking precision, and pyramidal LK association.

Measurement model
-----------------
For a window ``W`` the Lucas-Kanade normal matrix is the summed structure tensor
``M = sum_W grad I grad I^T`` (intensity ``I`` in [0, 1], gradients in
intensity per pixel).  With i.i.d. intensity noise ``sigma_I`` the displacement
estimate has covariance ``sigma_I^2 M^-1`` (Shi & Tomasi 1994), so the
worst-axis position sigma of a corner is::

    sigma_pos = sigma_I / sqrt(lambda_min(M))      [pixels]

Corners are selected where ``sigma_pos <= feature_max_sigma_px``.  The gate is
resolution- and contrast-normalised: ``M`` is summed over the same window LK
uses, and ``sigma_I`` is the photometric residual LK itself measures on the
previous association (``sqrt(pi/2)`` times the median per-window mean absolute
difference, the Gaussian relation E|e| = sigma sqrt(2/pi)).  That residual is the
noise of a *difference* of two images (sqrt(2) sigma of one frame) plus
appearance change, which is the quantity that limits LK precision.  A pixel-noise
estimator such as Immerkær's is *not* used: compressed video has flattened
noise in smooth regions, so it collapses to the quantisation floor and admits
untrackable texture.  Flat sky, smooth sand and single edges fail by construction.

Association uses forward LK (optionally seeded with a motion prediction), an
unseeded backward LK, and a forward/backward round-trip gate.  Every rejection
is counted by reason.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
import numpy.typing as npt
from scipy.spatial import cKDTree

from .camera import Camera
from .frames import Config

PointArray = npt.NDArray[np.float32]
IdArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]
Float32Image = npt.NDArray[np.float32]
_DIFFERENCE_QUANTISATION = float(np.sqrt(2.0 / 12.0) / 255.0)


@dataclass(slots=True)
class LiveTracks:
    """The tracks alive in the current frame: parallel arrays, sorted by track ID.

    ``points`` are their pixels in the newest image, ``velocity`` their last image
    displacement (the seed of the next search), and ``template_px`` each track's pixel in the
    last keyframe's image, NaN until a keyframe has held it - the patch it is re-measured
    against, so that its drift is one template change per keyframe.  A track that becomes a
    landmark keeps its ID: the ID is the landmark's.
    """

    ids: IdArray = field(default_factory=lambda: np.empty(0, np.int64))
    points: PointArray = field(default_factory=lambda: np.empty((0, 2), np.float32))
    velocity: PointArray = field(default_factory=lambda: np.empty((0, 2), np.float32))
    template_px: npt.NDArray[np.float64] = field(default_factory=lambda: np.empty((0, 2)))
    next_id: int = 0

    def __len__(self) -> int:
        return int(self.ids.size)

    def new_ids(self, count: int) -> IdArray:
        """``count`` IDs no track has had."""
        ids = np.arange(self.next_id, self.next_id + count, dtype=np.int64)
        self.next_id += count
        return ids

    def add(self, ids: IdArray, points: npt.ArrayLike, velocity: npt.ArrayLike) -> None:
        """Insert tracks, keeping the order by ID; they have no keyframe template yet."""
        order = np.argsort(np.concatenate((self.ids, ids)), kind="stable")
        self.ids = np.concatenate((self.ids, ids))[order]
        self.points = np.concatenate((self.points, np.asarray(points, np.float32)))[order]
        self.velocity = np.concatenate((self.velocity, np.asarray(velocity, np.float32)))[order]
        self.template_px = np.concatenate((self.template_px, np.full((ids.size, 2), np.nan)))[order]

    def keep(self, mask: BoolArray) -> None:
        """Drop the tracks outside ``mask``."""
        self.ids, self.points = self.ids[mask], self.points[mask]
        self.velocity, self.template_px = self.velocity[mask], self.template_px[mask]

    def end(self, ids: IdArray) -> None:
        """Drop the tracks with these IDs."""
        self.keep(~np.isin(self.ids, ids))

    def moved(self, measured: npt.NDArray[np.float32], valid: BoolArray) -> None:
        """The tracks were measured in a new image: the valid ones move there, the rest end."""
        self.velocity = (measured - self.points)[valid].astype(np.float32)
        self.points = measured[valid].astype(np.float32)
        self.ids, self.template_px = self.ids[valid], self.template_px[valid]


@dataclass(frozen=True, slots=True)
class TrackResult:
    """Pixel associations from one image to the next, with explicit validity."""

    points: PointArray
    valid: BoolArray
    rejected_status: int
    rejected_round_trip: int
    rejected_outside: int
    rejected_duplicate: int
    photometric_sigma: float  # sigma_I estimated from LK residuals of valid tracks, NaN if none


def structure_min_eigenvalue(image: npt.NDArray[np.uint8], window: int) -> Float32Image:
    """lambda_min of ``M = sum_W grad I grad I^T`` over a ``window`` x ``window`` box.

    Units: intensity in [0, 1], gradients in intensity per pixel, so lambda_min is
    in (intensity/px)^2 summed over the window.  OpenCV's ``cornerMinEigenVal``
    computes the same eigenvalue with Sobel derivatives scaled by
    ``1 / (2^(ksize-1) * block * 255)``; for ``ksize=3`` that is ``4 / block^2`` times
    ours, so ``lambda_ours = lambda_cv * block^2 / 4`` (verified to 4e-7 relative).
    """
    if image.dtype != np.uint8 or image.ndim != 2:
        raise ValueError("image must be a two-dimensional uint8 array")
    # cornerMinEigenVal is the per-frame bottleneck on CPU (40 ms at 1080p) and has
    # an OpenCL implementation; the upload/download pair measures 8.7x cheaper
    # (4.6 ms) and the result agrees with the CPU kernel to 3e-8.
    source = cv2.UMat(image) if cv2.ocl.haveOpenCL() else image
    lam = cv2.cornerMinEigenVal(source, int(window), ksize=3)
    return np.asarray(
        np.maximum(lam.get() if isinstance(lam, cv2.UMat) else lam, 0.0)
        * (float(window) ** 2 / 4.0),
        np.float32,
    )


def cell_index(
    points: npt.ArrayLike, width: int, height: int, cols: int, rows: int
) -> npt.NDArray[np.int64]:
    """Flat image-grid cell of each point; -1 for points outside the image."""
    array = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    inside = (
        np.all(np.isfinite(array), axis=1)
        & (array[:, 0] >= 0.0)
        & (array[:, 0] < width)
        & (array[:, 1] >= 0.0)
        & (array[:, 1] < height)
    )
    safe = np.where(inside[:, None], array, 0.0)
    x = np.minimum((safe[:, 0] * cols / width).astype(np.int64), cols - 1)
    y = np.minimum((safe[:, 1] * rows / height).astype(np.int64), rows - 1)
    return np.where(inside, y * cols + x, -1)


def coverage_fraction(points: npt.ArrayLike, camera: Camera, config: Config) -> float:
    """Share of image-grid cells containing at least one point."""
    cells = cell_index(points, camera.width, camera.height, config.grid_cols, config.grid_rows)
    cells = cells[cells >= 0]
    return float(np.unique(cells).size) / float(config.grid_cells)


def requested_per_cell(
    existing: npt.ArrayLike | None, camera: Camera, config: Config
) -> npt.NDArray[np.int64]:
    """Corners each grid cell still wants: its share of ``max_features`` minus those held.

    The detector fills exactly these, so the count is also what a frame *asked* for - the
    reference that says whether finding few corners means "the cells are full" or "the
    image has no well-conditioned corners" (blur, smear).
    """
    held = (
        np.empty((0, 2), np.float32)
        if existing is None
        else np.asarray(existing, np.float32).reshape(-1, 2)
    )
    cols, rows, cells = config.grid_cols, config.grid_rows, config.grid_cells
    per_cell = int(np.ceil(config.max_features / cells))
    held_cells = cell_index(held, camera.width, camera.height, cols, rows)
    counts = np.bincount(held_cells[held_cells >= 0], minlength=cells)
    return np.maximum(per_cell - counts, 0).astype(np.int64)


def detect(
    image: npt.NDArray[np.uint8],
    camera: Camera,
    config: Config,
    noise_sigma: float,
    existing: npt.ArrayLike | None = None,
) -> PointArray:
    """Select new corners in under-populated grid cells.

    ``noise_sigma`` is the intensity noise (units of [0, 1]).  A pixel qualifies when it is a local
    maximum of ``lambda_min`` within ``feature_min_distance_px``, meets the
    predicted-precision gate, and is farther than ``feature_min_distance_px``
    from every existing point.  Each grid cell is filled up to
    ``ceil(max_features / cells)`` points, strongest first.
    """
    if image.shape != camera.image_shape:
        raise ValueError("image shape does not match the calibration")
    held = (
        np.empty((0, 2), np.float32)
        if existing is None
        else np.asarray(existing, np.float32).reshape(-1, 2)
    )
    cols, rows = config.grid_cols, config.grid_rows
    need = requested_per_cell(held, camera, config)
    budget = config.max_features - held.shape[0]
    if not np.isfinite(noise_sigma) or noise_sigma <= 0.0:
        raise ValueError("noise_sigma must be finite and positive")
    if budget <= 0 or not np.any(need):
        return np.empty((0, 2), np.float32)
    lam = structure_min_eigenvalue(image, config.lk_window_px)
    # sigma_pos <= gate  <=>  lambda_min >= (sigma_I / gate)^2
    floor = np.float32((noise_sigma / config.feature_max_sigma_px) ** 2)
    radius = max(1, round(config.feature_min_distance_px))
    # Non-maximum suppression keeps a candidate only where it is the strongest response
    # in its own 3x3 neighbourhood.  Suppressing over the spacing radius instead would
    # conflate two different constraints and keep one candidate per 25x25 block even
    # where the accepted points are nowhere near it: on a test recording the spacing-sized
    # window leaves 411 candidates at the precision floor where 3x3 leaves 7,154, which
    # is why replenishment averaged 7 tracks per frame against a pool of ~120 and the
    # fixed precision and spacing constraints were never the limit.  Spacing is enforced
    # below, against every held point, which is exactly the constraint tracking needs.
    peaks = (lam >= cv2.dilate(lam, np.ones((3, 3), np.uint8))) & (lam >= floor)
    # Keep corners away from the border so the LK window stays inside the image.
    margin = config.lk_window_px // 2 + 1
    peaks[:margin, :] = False
    peaks[-margin:, :] = False
    peaks[:, :margin] = False
    peaks[:, -margin:] = False
    if held.shape[0]:
        blocked = np.zeros(image.shape, np.uint8)
        for x, y in np.rint(held[np.all(np.isfinite(held), axis=1)]).astype(np.int64):
            cv2.circle(blocked, (int(x), int(y)), radius, 1, -1)
        peaks &= blocked == 0
    ys, xs = np.nonzero(peaks)
    if xs.size == 0:
        return np.empty((0, 2), np.float32)
    strength = lam[ys, xs]
    candidate = np.column_stack((xs, ys)).astype(np.float32)
    cell = cell_index(candidate, camera.width, camera.height, cols, rows)
    order = np.lexsort((-strength, cell))  # by cell, strongest first
    cell_sorted = cell[order]
    first = np.searchsorted(cell_sorted, cell_sorted, side="left")
    rank = np.arange(cell_sorted.size) - first
    selected = rank < need[cell_sorted]
    take, take_rank = order[selected], rank[selected]
    if take.size > budget:  # keep per-cell fairness: round-robin by rank, then strength
        take = take[np.lexsort((-strength[take], take_rank))[:budget]]
    # Plateaus pass the dilation-equality test together; enforce the minimum distance
    # greedily in strength order.
    take = take[np.argsort(-strength[take], kind="stable")]
    if take.size > 1:
        pairs = cKDTree(candidate[take]).query_pairs(
            config.feature_min_distance_px, output_type="ndarray"
        )
        dropped = np.zeros(take.size, bool)
        for i, j in pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]:
            if not dropped[i]:
                dropped[j] = True
        take = take[~dropped]
    return np.ascontiguousarray(candidate[take])


def _lk(
    source: npt.NDArray[np.uint8],
    target: npt.NDArray[np.uint8],
    points: PointArray,
    initial: PointArray | None,
    config: Config,
) -> tuple[PointArray, BoolArray, npt.NDArray[np.float32]]:
    """One LK pass; returns positions, success and per-window mean |residual| (0-255)."""
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, config.lk_max_iterations, 0.01)
    window = (config.lk_window_px, config.lk_window_px)
    if initial is None:
        moved, status, error = cv2.calcOpticalFlowPyrLK(
            source,
            target,
            points,
            None,
            winSize=window,
            maxLevel=config.lk_levels,
            criteria=criteria,
        )
    else:
        moved, status, error = cv2.calcOpticalFlowPyrLK(
            source,
            target,
            points,
            initial.copy(),
            winSize=window,
            maxLevel=config.lk_levels,
            criteria=criteria,
            flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
        )
    n = points.shape[0]
    if moved is None or status is None:
        return np.full_like(points, np.nan), np.zeros(n, bool), np.full(n, np.nan, np.float32)
    moved = np.asarray(moved, np.float32).reshape(-1, 2)
    ok = (np.asarray(status).reshape(-1) == 1) & np.all(np.isfinite(moved), axis=1)
    residual = (
        np.asarray(error, np.float32).reshape(-1) if error is not None else np.full(n, np.nan)
    )
    return moved, ok, np.asarray(residual, np.float32)


def track(
    previous_image: npt.NDArray[np.uint8],
    image: npt.NDArray[np.uint8],
    points: npt.ArrayLike,
    camera: Camera,
    config: Config,
    predicted: npt.ArrayLike | None = None,
) -> TrackResult:
    """Associate ``points`` of ``previous_image`` with ``image``.

    ``predicted`` seeds forward LK (e.g. a motion-model warp).  The backward pass
    is unseeded, so the round-trip check is independent of the prediction.
    Among tracks that converge within ``feature_min_distance_px / 2`` of each
    other only the one with the smallest round-trip error survives.
    """
    previous = np.ascontiguousarray(np.asarray(points, np.float32).reshape(-1, 2))
    n = previous.shape[0]
    if n == 0:
        empty = np.empty((0, 2), np.float32)
        return TrackResult(empty, np.empty(0, bool), 0, 0, 0, 0, float("nan"))
    if previous_image.shape != camera.image_shape or image.shape != camera.image_shape:
        raise ValueError("image shapes do not match the calibration")
    seed = None if predicted is None else np.asarray(predicted, np.float32).reshape(-1, 2)
    if seed is not None and seed.shape != previous.shape:
        raise ValueError("predicted points must match points")
    forward, ok_forward, residual = _lk(previous_image, image, previous, seed, config)
    backward, ok_backward, _ = _lk(image, previous_image, np.nan_to_num(forward), None, config)
    round_trip = np.linalg.norm(backward - previous, axis=1).astype(np.float32)
    round_trip[~(ok_forward & ok_backward)] = np.inf
    status_ok = ok_forward & ok_backward
    trip_ok = status_ok & (round_trip <= config.flow_gate_px)
    inside = (
        (forward[:, 0] >= 0.0)
        & (forward[:, 0] <= camera.width - 1.0)
        & (forward[:, 1] >= 0.0)
        & (forward[:, 1] <= camera.height - 1.0)
    )
    # OpenCV sets status 0 for exactly two reasons: the window's minimum eigenvalue is
    # below minEigThreshold, or the iterate's window leaves the image.  Corners are
    # admitted far above that threshold (failing tracks on a test recording: 4e-3 - 1e-2 against
    # 1e-4), and every status failure measured there had its iterate within half a
    # window of the border.  Those are exits from the view, and are counted as such.
    half = 0.5 * config.lk_window_px
    with np.errstate(invalid="ignore"):
        interior = (
            (forward[:, 0] >= half)
            & (forward[:, 0] <= camera.width - 1.0 - half)
            & (forward[:, 1] >= half)
            & (forward[:, 1] <= camera.height - 1.0 - half)
        )
    exited = ~status_ok & ~interior
    valid = trip_ok & inside
    duplicates = 0
    index = np.flatnonzero(valid)
    if index.size > 1:
        pairs = cKDTree(forward[index]).query_pairs(
            0.5 * config.feature_min_distance_px, output_type="ndarray"
        )
        if pairs.size:
            # Greedy: visit pairs by the better partner's error; drop the worse partner.
            a, b = index[pairs[:, 0]], index[pairs[:, 1]]
            worse = np.where(round_trip[a] <= round_trip[b], b, a)
            better = np.where(round_trip[a] <= round_trip[b], a, b)
            order = np.argsort(round_trip[better], kind="stable")
            dropped = np.zeros(n, bool)
            for k in order:
                if not dropped[better[k]]:
                    dropped[worse[k]] = True
            duplicates = int(np.count_nonzero(dropped & valid))
            valid &= ~dropped
    # Needs enough tracks to be a population statistic; floored at uint8 quantisation of
    # a difference image (identical frames give exactly zero residual).
    photometric = (
        max(
            float(np.sqrt(np.pi / 2.0) * np.median(residual[valid]) / 255.0),
            _DIFFERENCE_QUANTISATION,
        )
        if np.count_nonzero(valid) >= config.pixel_sigma_min_samples
        else float("nan")
    )
    return TrackResult(
        points=forward,
        valid=valid,
        rejected_status=int(np.count_nonzero(~status_ok & ~exited)),
        rejected_round_trip=int(np.count_nonzero(status_ok & ~trip_ok)),
        rejected_outside=int(np.count_nonzero(exited | (trip_ok & ~inside))),
        rejected_duplicate=duplicates,
        photometric_sigma=photometric,
    )


def align_to_reference(
    reference_image: npt.NDArray[np.uint8],
    image: npt.NDArray[np.uint8],
    reference_points: npt.ArrayLike,
    initial: npt.ArrayLike,
    camera: Camera,
    config: Config,
) -> tuple[PointArray, BoolArray]:
    """Re-measure tracks against their keyframe template instead of the previous frame.

    Frame-to-frame LK re-templates every frame, so localisation error accumulates
    as a random walk (and slips along edges).  Aligning the keyframe patch
    directly, seeded with the chained estimate ``initial``, bounds the drift to one
    template change per keyframe.  The result must pass the same unseeded
    forward/backward round-trip test as ordinary association.
    """
    ref = np.ascontiguousarray(np.asarray(reference_points, np.float32).reshape(-1, 2))
    seed = np.ascontiguousarray(np.asarray(initial, np.float32).reshape(-1, 2))
    if ref.shape != seed.shape:
        raise ValueError("reference and initial points must match")
    if ref.shape[0] == 0:
        return np.empty((0, 2), np.float32), np.empty(0, bool)
    forward, ok_forward, _ = _lk(reference_image, image, ref, seed, config)
    backward, ok_backward, _ = _lk(image, reference_image, np.nan_to_num(forward), None, config)
    round_trip = np.linalg.norm(backward - ref, axis=1)
    inside = (
        (forward[:, 0] >= 0.0)
        & (forward[:, 0] <= camera.width - 1.0)
        & (forward[:, 1] >= 0.0)
        & (forward[:, 1] <= camera.height - 1.0)
    )
    valid = ok_forward & ok_backward & inside & (round_trip <= config.flow_gate_px)
    return forward, valid


__all__ = [
    "LiveTracks",
    "TrackResult",
    "align_to_reference",
    "cell_index",
    "coverage_fraction",
    "detect",
    "structure_min_eigenvalue",
    "track",
]
