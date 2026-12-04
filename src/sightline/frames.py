"""Public records shared by the estimator and its callers.

The estimator owns one synchronous state transition, so these records are the
boundary: a ``Frame`` enters and an immutable ``Snapshot`` leaves.  Large map
arrays are shared per revision and exposed read-only; the estimator never hands
out an alias to a mutable working array.

Normalisation
-------------
Every threshold in :class:`Config` is expressed in one of three normalised
units, so the same configuration works at any image resolution and any scale
gauge:

* **pixel noise units** — residual gates are chi-square quantiles of the pixel
  noise model ``u_obs = pi(X) + e``, ``e ~ N(0, pixel_sigma_px^2 I_2)``;
* **image fractions** — flow and coverage criteria are fractions of the image
  diagonal or of a fixed image grid;
* **scene-relative lengths** — length criteria are ratios to the observed scene
  depth (baseline / depth, sigma_depth / depth, voxel size / bootstrap depth).

No threshold is in metres or in absolute map units.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from enum import StrEnum
from statistics import NormalDist
from typing import Any

import numpy as np
import numpy.typing as npt

from .camera import Camera
from .rigid import Rigid

FloatArray = npt.NDArray[np.float64]
Float32Array = npt.NDArray[np.float32]
UInt32Array = npt.NDArray[np.uint32]
Int64Array = npt.NDArray[np.int64]

# Sparse voxel addresses pack floor(X / h) per axis into 21 bits with this offset.
VOXEL_AXIS_BITS = 21
VOXEL_AXIS_OFFSET = 1 << (VOXEL_AXIS_BITS - 1)
VOXEL_AXIS_LIMIT = VOXEL_AXIS_OFFSET  # valid index range is [-limit, limit)


class Status(StrEnum):
    """Explicit outcome of one estimator transition."""

    INITIALIZING = "initializing"
    TRACKING = "tracking"
    REJECTED = "rejected"
    NO_FEATURES = "no_features"


def _readonly_copy(array: npt.ArrayLike, dtype: npt.DTypeLike) -> npt.NDArray[np.generic]:
    copied = np.array(array, dtype=dtype, copy=True)
    copied.setflags(write=False)
    return copied


def _as_type_of(name: str, current: Any, value: Any) -> Any:
    """``value`` as the type of a field's ``current`` value (bool, int or float)."""
    kind = type(current)
    if isinstance(value, str):
        text = value.strip()
        if kind is bool:
            truth = {"true": True, "false": False}.get(text.lower())
            if truth is None:
                raise ValueError(f"{name} is true or false, not {value!r}")
            return truth
        try:
            return kind(text)
        except ValueError:
            raise ValueError(f"{name} is a {kind.__name__}, not {value!r}") from None
    if kind is bool:
        if not isinstance(value, bool):
            raise ValueError(f"{name} is true or false, not {value!r}")
        return value
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} is a {kind.__name__}, not {value!r}")
    if kind is int and not float(value).is_integer():
        raise ValueError(f"{name} is an int, not {value!r}")
    return kind(value)


def _check_positive(name: str, value: float) -> None:
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and positive, got {value!r}")


def _check_fraction(name: str, value: float) -> None:
    if not np.isfinite(value) or not 0.0 < value < 1.0:
        raise ValueError(f"{name} must lie in (0, 1), got {value!r}")


# Confidence of every inlier gate: the chi-square quantiles below and the dense sweep's tests.
GATE_CONFIDENCE = 0.99


def _chi2_2dof(confidence: float) -> float:
    """Chi-square quantile for 2 degrees of freedom: closed form -2 ln(1 - q)."""
    return -2.0 * math.log1p(-confidence)


def _chi2_1dof(confidence: float) -> float:
    """Chi-square quantile for 1 degree of freedom: the squared two-sided normal quantile."""
    return NormalDist().inv_cdf(0.5 + 0.5 * confidence) ** 2


@dataclass(frozen=True, slots=True)
class Config:
    """Bounded estimator configuration in normalised units (see module docstring)."""

    # -- Measurement model -------------------------------------------------
    # Standard deviation of one tracked pixel coordinate in the processed image.
    # The prior upper bound: the effective sigma is measured from PnP innovations and
    # two-view epipolar residuals, updated by an EMA, and capped here to break the
    # feedback loop between an inflated sigma and the gates that produce the innovation.
    pixel_sigma_px: float = 1.0
    # Offline global bundle adjustment over all keyframes (adapters call
    # Estimator.global_refine once after the last frame).
    global_refinement: bool = True
    # Publish the fused surface at every keyframe.  The live review draws it; nothing in the
    # estimator reads it.  A run whose surface is wanted only at the end (an A/B arm) sets
    # this False: every keyframe still collects the statistics a surface revision collects
    # (the dense range-sigma scale), and the global stage builds the surface once, from the
    # same evidence - the final map is identical, the keyframe step several times cheaper
    # (re-casting the window's rays was 0.9 of its 2.8 s early in a test recording, more later).
    # Without the global stage such a run has no surface.
    live_surface: bool = True
    # Minimum number of residuals before an innovation sample updates the sigma
    # estimate (few residuals have a heavy-tailed median).
    pixel_sigma_min_samples: int = 24
    # The pose is accepted when its own image sigma (the pose covariance propagated over
    # the image) is at most this multiple of the measured pixel sigma: the threshold is
    # in units of the measured noise, like every other gate here.  2.0 is the value every
    # measured run used; the default is the measured configuration.
    pose_sigma_factor: float = 2.0
    # Chi-square quantiles of every residual gate, computed from their confidence levels
    # (the numbers are the statistics, not tuned values): 99 % for inliers and recorded
    # observations; 99.9 % for removal, which runs on every accepted frame, so the compound
    # false-removal rate of a valid landmark stays small over its lifetime.
    chi2_1dof: float = _chi2_1dof(GATE_CONFIDENCE)  # epipolar (Sampson) distance
    chi2_2dof: float = _chi2_2dof(GATE_CONFIDENCE)  # one reprojected pixel: inlier / recorded
    chi2_2dof_reject: float = _chi2_2dof(0.999)

    # -- Front end (pixels refer to the processed image) ---------------------
    max_features: int = 3000
    grid_cols: int = 16
    grid_rows: int = 9
    feature_min_distance_px: float = 12.0
    # A corner is accepted when the LK window's predicted worst-axis position
    # sigma, sigma_I / sqrt(lambda_min(sum_W grad grad^T)), is below this.
    feature_max_sigma_px: float = 0.05
    # sigma_I before the first association measures it (grey levels / 255).
    initial_intensity_sigma: float = 1.5 / 255.0
    lk_window_px: int = 31
    lk_levels: int = 5
    lk_max_iterations: int = 30

    # -- Bootstrap ---------------------------------------------------------
    bootstrap_min_tracks: int = 150
    bootstrap_min_inliers: int = 100
    bootstrap_min_parallax_deg: float = 1.0  # median rotation-compensated ray angle
    # Withhold translation when a homography explains this share of essential inliers.
    bootstrap_max_homography_ratio: float = 0.85

    # -- Revisit-based segment alignment (end of run) -------------------------
    loop_features: int = 2000  # ORB features kept per keyframe
    # RANSAC inliers a verified link needs: essential-matrix inliers for an image link,
    # two-way reprojection inliers for a landmark similarity (ORB-SLAM's loop test: 20).
    loop_min_inliers: int = 20
    loop_min_parallax_px: float = 20.0  # rotation-compensated displacement
    loop_candidates: int = 5  # bag-of-words seeds per keyframe
    loop_vocabulary_words: int = 4096  # binary words learnt from the run's keyframes
    # Registration of a segment from its links.  The tolerances are consensus widths, set
    # above the residuals genuine links leave after registration on a test recording (rotation
    # p50 0.4-1.6 deg, direction p50 1.2-5.3 deg per segment pair) and far below chance
    # agreement; the scale must be fixed to this standard deviation of log s to be used.
    loop_rotation_tol_deg: float = 5.0
    loop_direction_tol_deg: float = 10.0
    loop_min_links: int = 5
    loop_max_scale_sigma: float = 0.1
    # The map's global shape is not observable from reprojection: a trajectory that bends
    # smoothly takes the landmarks it triangulated with it, so a bent map reprojects onto
    # its own images.  A *revisit* - two keyframes seeing one place at different times - is
    # the independent measurement, and the Sim(3) pose graph (Estimator._close_loops)
    # closes every verified one.  Its chain edges are the odometry's drift per keyframe, as
    # random walks; measured against COLMAP on a test recording the heading drifts <= 4.5 deg over
    # segments of 300-700 keyframes (0.17-0.26 deg per sqrt keyframe) and the long segment's
    # scale by 0.31 in log over ~300 keyframes (0.018 per sqrt keyframe).
    close_loops: bool = True
    graph_rotation_sigma_deg: float = 0.2
    graph_scale_sigma: float = 0.02

    # -- Relocalisation after a loss -------------------------------------------
    relocalize_keyframes: int = 3  # newest keyframes a lost frame is verified against
    relocalize_candidates: int = 2  # older keyframes shortlisted by thumbnail similarity

    # -- Established tracking -------------------------------------------------
    # The algebraic floor only: a pose has 6 parameters, so 6 points leave 6 redundant
    # equations for the chi-square inlier test.  Whether a pose is determined is decided
    # by its own covariance (pnp.pose_image_sigma), not by a count or a coverage.
    pnp_min_inliers: int = 6
    # After this many consecutive rejected frames the estimator re-initialises a new map
    # segment from two-view geometry and joins it to L through the motion model (a bridge).
    reinit_after_lost: int = 6

    # -- Structure -----------------------------------------------------------
    # A track becomes a landmark when its worst-axis conditional sigma / mean depth is
    # below this; otherwise it stays a track and is tried again at the next keyframe.
    # (A looser gate for tracking alone was measured and rejected.)
    max_relative_sigma: float = 0.05
    # Keyframe views a new landmark needs.  Two, as ORB-SLAM triangulates keyframe pairs: with
    # keyframe-only observations three views starved the map before losses (unposed 0.46 vs
    # 0.22 over 1,200 frames); the refit and BA re-test it as views accumulate.
    min_landmark_views: int = 2

    # -- Keyframes (DSO-style flow criteria, fractions of the image diagonal) --
    keyframe_translation_flow: float = 0.025  # RMS rotation-compensated flow since last KF
    keyframe_total_flow: float = 0.06  # RMS total flow since last KF
    keyframe_min_support: float = 0.5  # tracked share of the last keyframe's landmarks
    keyframe_coverage_drop: float = 0.6  # landmark coverage below this share of the last keyframe's
    reacquire_keyframes: int = 8  # recent keyframe images kept as re-acquisition templates
    ba_window: int = 10  # newest keyframes optimised by local BA
    observation_window: int = (
        30  # keyframes whose observations are retained (BA fixes the older ones)
    )
    ba_max_nfev: int = 30  # Levenberg-Marquardt iterations per local adjustment

    # -- Occupancy (scene-relative) -------------------------------------------
    voxel_size_ratio: float = 0.02  # voxel edge / bootstrap median depth; ~sigma_z / 2
    # Truncated signed-distance fusion: per-cell measurements (cell range minus
    # surface range along the ray) are kept within +/- trunc_sigmas * sigma_range
    # and fused by inverse variance; the published occupancy probability is the
    # posterior mass of the surface inside the cell.
    occupancy_trunc_sigmas: float = 3.0
    # Correlation between the depth errors of keyframe batches that share images.
    # Measured 0.97 between consecutive keyframes; with n batches
    # the fused weight overstates information by 1 + (n - 1) * rho, so the published
    # sigma is inflated by sqrt of that factor.  0 restores naive independence.
    occupancy_batch_correlation: float = 0.97
    occupancy_clamp: float = 3.5
    occupancy_max_sigma_voxels: float = 8.0  # rays with sigma above this carry no evidence

    # -- Dense surface evidence --------------------------------------------
    dense: bool = True  # every measured run fused dense samples; the default says so
    dense_stride_px: int = 4
    dense_finest_scale: int = 0  # DIS patch inversion at full resolution
    dense_fb_max_px: float = 0.5
    dense_max_relative_sigma: float = 0.04
    dense_baseline_ratio: float = 0.06  # wanted partner baseline / median scene depth
    # Upper bound on that baseline: larger baselines improve depth precision but lose
    # image overlap and push the DIS disparity beyond its reliable range.
    dense_partner_max_ratio: float = 0.25
    # Keyframe pairs whose depths are fused per pixel.  One partner gives an
    # independent second view only for pixels it can see; two let a pixel be
    # confirmed or rejected by a view the first cannot supply (e.g. lateral
    # offset when the camera moves along its optical axis).
    dense_partners: int = 2

    # -- Reproducibility -----------------------------------------------------
    # Added to the seed of this package's own samplers: the track-rotation RANSAC of every
    # frame (seeded by frame id) and the registration and vocabulary draws of the global
    # stage.  OpenCV's RANSAC does not take a seed (see the pipeline module note).  0
    # reproduces a run exactly; any other value draws another sample of the same estimator,
    # which is how the run-to-run spread of a metric is measured: on a test recording a 4e-5 change
    # of a gate moved "landmarks > 25 % off" from 8.5 % to 11.7 %, so one run is one sample.
    seed: int = 0

    def __reduce__(self) -> tuple[Any, tuple[dict[str, Any]]]:
        """Pickle by field name, not position.

        A slots dataclass pickles its values in field order, so a dump written before a
        field was added or removed unpickled with every later value shifted by one (a float
        in an int field) and no error.  By name, an unknown field is dropped, a missing one
        takes its default, and the values pass the same checks as construction.
        """
        return (
            _config_from_fields,
            ({name: getattr(self, name) for name in self.__dataclass_fields__},),
        )

    def __post_init__(self) -> None:
        # Every field has the type of its default, checked at run time: annotations are not
        # enforced, and a value from a command line arrives as a string - "false" for a bool
        # field is truthy and silently meant the opposite (it disabled nothing in an A/B arm).
        # bool is a subclass of int, so it is excluded from int and float explicitly; an int
        # is a valid float.
        for name, value in ((n, getattr(self, n)) for n in self.__dataclass_fields__):
            expected: type = type(Config.__dataclass_fields__[name].default)
            if expected is bool:
                valid = isinstance(value, bool)
            elif expected is int:
                valid = isinstance(value, int) and not isinstance(value, bool)
            else:
                valid = isinstance(value, int | float) and not isinstance(value, bool)
            if not valid:
                raise TypeError(f"{name} must be a {expected.__name__}, got {value!r}")
        if self.bootstrap_min_inliers < 8 or self.ba_max_nfev < 1:
            raise ValueError("bootstrap_min_inliers >= 8 and ba_max_nfev >= 1 required")
        if self.chi2_2dof_reject < self.chi2_2dof:
            raise ValueError("the removal quantile must not be below the inlier quantile")
        if self.keyframe_translation_flow > self.keyframe_total_flow:
            raise ValueError("keyframe_translation_flow must not exceed keyframe_total_flow")
        for name in (
            "pixel_sigma_px",
            "chi2_1dof",
            "chi2_2dof",
            "chi2_2dof_reject",
            "feature_min_distance_px",
            "feature_max_sigma_px",
            "initial_intensity_sigma",
            "bootstrap_min_parallax_deg",
            "max_relative_sigma",
            "keyframe_translation_flow",
            "keyframe_total_flow",
            "pose_sigma_factor",
            "voxel_size_ratio",
            "occupancy_trunc_sigmas",
            "occupancy_clamp",
            "occupancy_max_sigma_voxels",
            "dense_fb_max_px",
            "dense_max_relative_sigma",
            "dense_baseline_ratio",
            "dense_partner_max_ratio",
        ):
            _check_positive(name, float(getattr(self, name)))
        for name in (
            "bootstrap_max_homography_ratio",
            "keyframe_min_support",
            "keyframe_coverage_drop",
        ):
            _check_fraction(name, float(getattr(self, name)))
        if not 0.0 <= self.occupancy_batch_correlation < 1.0:
            raise ValueError("occupancy_batch_correlation must lie in [0, 1)")
        if self.max_features < 8 or self.grid_cols <= 0 or self.grid_rows <= 0:
            raise ValueError("feature budget and grid must be positive")
        if self.lk_window_px < 5 or self.lk_window_px % 2 == 0:
            raise ValueError("lk_window_px must be an odd integer >= 5")
        if self.lk_levels < 0 or self.lk_max_iterations < 1:
            raise ValueError("lk_levels must be >= 0 and lk_max_iterations >= 1")
        if self.bootstrap_min_inliers > self.bootstrap_min_tracks:
            raise ValueError("bootstrap_min_inliers must not exceed bootstrap_min_tracks")
        if self.loop_min_inliers < 3 or self.loop_features < 8 or self.loop_candidates < 1:
            raise ValueError("loop_min_inliers >= 3, loop_features >= 8, loop_candidates >= 1")
        if self.loop_vocabulary_words < 2 or self.relocalize_candidates < 0:
            raise ValueError("loop_vocabulary_words >= 2, relocalize_candidates >= 0")
        if self.pnp_min_inliers < 6:
            raise ValueError("pnp_min_inliers must be at least 6")
        if self.min_landmark_views < 2:
            raise ValueError("min_landmark_views must be at least 2")
        if self.ba_window < 3:
            raise ValueError("ba_window must be at least three (two poses are fixed as gauge)")
        if self.observation_window < self.ba_window + 2:
            raise ValueError("observation_window must exceed ba_window by at least two (gauge)")
        if self.dense_partners < 1:
            raise ValueError("dense_partners must be at least 1")
        if self.dense_stride_px < 1:
            raise ValueError("dense_stride_px must be >= 1")
        if (
            self.reacquire_keyframes < 1
            or self.reinit_after_lost < 1
            or self.relocalize_keyframes < 1
        ):
            raise ValueError(
                "reacquire_keyframes, reinit_after_lost and relocalize_keyframes must be >= 1"
            )
        if self.dense_finest_scale < 0:
            raise ValueError("dense_finest_scale must be >= 0")

    # Derived gates (pixels of the processed image).
    @property
    def reprojection_gate_px(self) -> float:
        """Largest accepted 2D reprojection error: sqrt(chi2_2) * sigma."""
        return float(np.sqrt(self.chi2_2dof) * self.pixel_sigma_px)

    @property
    def epipolar_gate_px(self) -> float:
        """Largest accepted epipolar (Sampson) distance: sqrt(chi2_1) * sigma."""
        return float(np.sqrt(self.chi2_1dof) * self.pixel_sigma_px)

    @property
    def flow_gate_px(self) -> float:
        """Largest accepted forward/backward round trip: ``sqrt(2 * chi2_2dof) * pixel_sigma_px``.

        The round trip is a failure detector (Kalal et al. 2010), not a noise
        measurement: converged LK tracks return to within its stopping tolerance
        (~0.004 px median on test recordings) and the error has no second mode to
        threshold.  This gate admits a track whose slip stays within the observation
        sigma every later stage assumes (the 99 % quantile of a 2-D difference of two
        such errors).  Fixed tighter gates (0.5 px, as in VINS-Fusion) were measured on
        three sections of test recordings and were not better.
        """
        return float(np.sqrt(2.0 * self.chi2_2dof) * self.pixel_sigma_px)

    @property
    def grid_cells(self) -> int:
        return int(self.grid_cols * self.grid_rows)

    def updated(self, values: dict[str, Any]) -> Config:
        """A copy with ``values`` in place of fields, each validated as construction does.

        A value may be given as text (from a command line): it is read as the field's
        type.  Names that are not fields are an error that lists the fields.
        """
        unknown = sorted(set(values) - set(self.__dataclass_fields__))
        if unknown:
            raise ValueError(
                f"unknown setting {', '.join(unknown)}; the settings are "
                + ", ".join(self.__dataclass_fields__)
            )
        return replace(
            self,
            **{
                name: _as_type_of(name, getattr(self, name), value)
                for name, value in values.items()
            },
        )


@dataclass(frozen=True, slots=True)
class Frame:
    """One acquisition with a presentation timestamp and its calibrated image."""

    frame_id: int
    timestamp_s: float
    image: npt.NDArray[np.uint8]
    camera: Camera

    def __post_init__(self) -> None:
        frame_id = int(self.frame_id)
        if frame_id < 0:
            raise ValueError("frame_id must be non-negative")
        timestamp = float(self.timestamp_s)
        if not np.isfinite(timestamp):
            raise ValueError("timestamp_s must be finite")
        source = np.asarray(self.image)
        if source.dtype != np.uint8:
            raise ValueError(f"image must be uint8 grayscale, got {source.dtype}")
        if source.ndim != 2:
            raise ValueError("image must be a two-dimensional grayscale array")
        expected = (self.camera.height, self.camera.width)
        if source.shape != expected:
            raise ValueError(f"image shape {source.shape} does not match calibration {expected}")
        image = np.array(source, dtype=np.uint8, copy=True, order="C")
        image.setflags(write=False)
        object.__setattr__(self, "frame_id", frame_id)
        object.__setattr__(self, "timestamp_s", timestamp)
        object.__setattr__(self, "image", image)

    @property
    def calibration_id(self) -> str:
        return self.camera.calibration_id


@dataclass(frozen=True, slots=True)
class LandmarkTable:
    """Conditional landmark densities N(mean, covariance) in L at one map revision.

    ``covariance`` is the fixed-pose conditional covariance
    ``sigma_px^2 (sum_i J_i^T J_i)^-1`` in map units squared; it ignores pose
    uncertainty and pose/point cross-correlation, so it is optimistic.
    ``support`` counts the keyframe observations that produced the estimate.
    """

    ids: Int64Array
    means: FloatArray
    covariances: FloatArray
    support: Int64Array

    def __post_init__(self) -> None:
        ids = _readonly_copy(self.ids, np.int64)
        means = _readonly_copy(self.means, np.float64)
        covariances = _readonly_copy(self.covariances, np.float64)
        support = _readonly_copy(self.support, np.int64)
        if ids.ndim != 1:
            raise ValueError("landmark ids must be one-dimensional")
        if means.shape != (ids.size, 3):
            raise ValueError("landmark means must have shape (N, 3)")
        if covariances.shape != (ids.size, 3, 3):
            raise ValueError("landmark covariances must have shape (N, 3, 3)")
        if support.shape != (ids.size,):
            raise ValueError("landmark support must have shape (N,)")
        if np.any(np.diff(ids) <= 0):
            raise ValueError("landmark ids must be unique and sorted")
        if not np.all(np.isfinite(means)) or not np.all(np.isfinite(covariances)):
            raise ValueError("landmark arrays must be finite")
        object.__setattr__(self, "ids", ids)
        object.__setattr__(self, "means", means)
        object.__setattr__(self, "covariances", covariances)
        object.__setattr__(self, "support", support)

    @property
    def count(self) -> int:
        return int(self.ids.size)

    @classmethod
    def empty(cls) -> LandmarkTable:
        return cls(
            ids=np.empty(0, dtype=np.int64),
            means=np.empty((0, 3), dtype=np.float64),
            covariances=np.empty((0, 3, 3), dtype=np.float64),
            support=np.empty(0, dtype=np.int64),
        )


def pack_voxel_keys(indices: npt.ArrayLike) -> Int64Array:
    """Pack integer voxel indices (N, 3) into sortable int64 keys.  Indices must be in range."""
    ijk = np.asarray(indices, dtype=np.int64).reshape(-1, 3)
    if np.any(ijk < -VOXEL_AXIS_LIMIT) or np.any(ijk >= VOXEL_AXIS_LIMIT):
        raise ValueError("voxel index outside the addressable range")
    biased = ijk + VOXEL_AXIS_OFFSET
    keys = (
        (biased[:, 0] << (2 * VOXEL_AXIS_BITS)) | (biased[:, 1] << VOXEL_AXIS_BITS) | biased[:, 2]
    )
    return np.asarray(keys, dtype=np.int64)


def unpack_voxel_keys(keys: npt.ArrayLike) -> Int64Array:
    """Inverse of :func:`pack_voxel_keys`: int64 keys (N,) -> integer indices (N, 3)."""
    packed = np.asarray(keys, dtype=np.int64).reshape(-1)
    mask = np.int64((1 << VOXEL_AXIS_BITS) - 1)
    i = (packed >> (2 * VOXEL_AXIS_BITS)) & mask
    j = (packed >> VOXEL_AXIS_BITS) & mask
    k = packed & mask
    return np.column_stack((i, j, k)).astype(np.int64) - VOXEL_AXIS_OFFSET


@dataclass(frozen=True, slots=True)
class VoxelMap:
    """Sparse probabilistic surface map in L at one map revision.

    Only cells touched by evidence are stored; every absent cell is *unknown*.
    Cell ``v`` with integer index ``ijk`` covers ``[h * ijk, h * (ijk + 1))`` in
    L, i.e. ``ijk = floor(X_L / h)`` with the grid anchored at the local origin.

    The accumulated state is a truncated signed-distance field: ``distance`` is
    the inverse-variance-weighted mean signed range residual
    (cell range minus measured surface range, along the observing ray, negative
    in front of the surface) and ``weight`` the summed inverse variance of the
    fused measurements, so the posterior surface location along a ray is
    ``N(distance, 1/weight)``.  ``log_odds`` is exactly
    ``logit P(surface centre inside this voxel | fused measurements)``, derived
    from that Gaussian (see :mod:`sightline.occupancy`); "occupied" means
    P > 0.5.  ``seen`` counts keyframe batches that touched the cell; ``hits``
    counts batches whose surface sample fell in it and ``intensity`` is the mean
    observed grey level (in [0, 1]) of those samples, NaN without hits.
    """

    resolution: float
    keys: Int64Array
    distance: Float32Array
    weight: Float32Array
    log_odds: Float32Array
    seen: UInt32Array
    hits: UInt32Array
    free: UInt32Array
    intensity: Float32Array

    def __post_init__(self) -> None:
        resolution = float(self.resolution)
        _check_positive("resolution", resolution)
        keys = _readonly_copy(self.keys, np.int64)
        distance = _readonly_copy(self.distance, np.float32)
        weight = _readonly_copy(self.weight, np.float32)
        log_odds = _readonly_copy(self.log_odds, np.float32)
        seen = _readonly_copy(self.seen, np.uint32)
        hits = _readonly_copy(self.hits, np.uint32)
        free = _readonly_copy(self.free, np.uint32)
        intensity = _readonly_copy(self.intensity, np.float32)
        n = keys.size
        if keys.ndim != 1:
            raise ValueError("voxel keys must be one-dimensional")
        for name, array in (
            ("distance", distance),
            ("weight", weight),
            ("log_odds", log_odds),
            ("seen", seen),
            ("hits", hits),
            ("free", free),
        ):
            if array.shape != (n,):
                raise ValueError(f"{name} must have shape ({n},)")
        if intensity.shape != (n,):
            raise ValueError(f"intensity must have shape ({n},)")
        if n and np.any(np.diff(keys) <= 0):
            raise ValueError("voxel keys must be unique and sorted")
        for name, array in (("distance", distance), ("log_odds", log_odds)):
            if not np.all(np.isfinite(array)):
                raise ValueError(f"{name} must be finite")
        if np.any(np.less(weight, 0.0)):
            raise ValueError("weight must be non-negative")
        if np.any(np.greater(hits, seen)):
            raise ValueError("hits cannot exceed seen")
        object.__setattr__(self, "resolution", resolution)
        object.__setattr__(self, "keys", keys)
        object.__setattr__(self, "log_odds", log_odds)
        object.__setattr__(self, "seen", seen)
        object.__setattr__(self, "hits", hits)
        object.__setattr__(self, "intensity", intensity)

    @classmethod
    def empty(cls, resolution: float = 1.0) -> VoxelMap:
        return cls(
            resolution=resolution,
            keys=np.empty(0, np.int64),
            distance=np.empty(0, np.float32),
            weight=np.empty(0, np.float32),
            log_odds=np.empty(0, np.float32),
            seen=np.empty(0, np.uint32),
            hits=np.empty(0, np.uint32),
            free=np.empty(0, np.uint32),
            intensity=np.empty(0, np.float32),
        )

    @property
    def observed_count(self) -> int:
        return int(self.keys.size)

    def probabilities(self) -> Float32Array:
        return np.asarray(1.0 / (1.0 + np.exp(-self.log_odds.astype(np.float64))), np.float32)

    def indices(self) -> Int64Array:
        return unpack_voxel_keys(self.keys)

    def centres(self) -> FloatArray:
        """Cell centres h * (ijk + 1/2) in L (map units)."""
        return self.resolution * (self.indices().astype(np.float64) + 0.5)


@dataclass(frozen=True, slots=True)
class MapState:
    """Final-map inspection state for one revision (not resumable estimator state).

    ``keyframe_poses`` holds the corrected ``T_CL`` of every keyframe in order;
    their centres form the keyframe path.  ``keyframe_segments`` labels each
    keyframe with its *gauge*: the frame and unit its pose was measured in.  Segment 0
    starts at the bootstrap; a re-initialisation after a tracking loss opens a new one,
    joined to L through the constant-velocity prediction (a bridge, not a measurement);
    a relocalisation against a keyframe of an earlier segment returns to that segment,
    so labels can recur along the path.
    """

    revision: int
    landmarks: LandmarkTable
    occupancy: VoxelMap
    keyframe_ids: tuple[int, ...]
    keyframe_poses: tuple[Rigid, ...]
    keyframe_segments: tuple[int, ...] = ()
    scale: float = 1.0

    def __post_init__(self) -> None:
        revision = int(self.revision)
        if revision < 0:
            raise ValueError("revision must be non-negative")
        ids = tuple(int(v) for v in self.keyframe_ids)
        poses = tuple(self.keyframe_poses)
        segments = tuple(int(v) for v in self.keyframe_segments) or tuple(0 for _ in ids)
        if len(ids) != len(poses) or len(segments) != len(ids):
            raise ValueError("keyframe ids, poses and segments must have equal length")
        if any(v < 0 for v in segments):
            raise ValueError("keyframe segments must be non-negative")
        for frame_id, pose in zip(ids, poses, strict=True):
            if pose.target != frame_id:
                raise ValueError("keyframe pose target must equal its keyframe id")
        scale = float(self.scale)
        _check_positive("scale", scale)
        object.__setattr__(self, "revision", revision)
        object.__setattr__(self, "keyframe_ids", ids)
        object.__setattr__(self, "keyframe_poses", poses)
        object.__setattr__(self, "keyframe_segments", segments)
        object.__setattr__(self, "scale", scale)

    @property
    def keyframe_centres(self) -> FloatArray:
        if not self.keyframe_poses:
            return np.empty((0, 3), np.float64)
        return np.array([pose.origin_in_target() for pose in self.keyframe_poses], np.float64)

    @classmethod
    def shell(cls, revision: int) -> MapState:
        """A map state that carries only its revision, for per-frame history rows.

        ``StepHistory`` needs the revision number and nothing else from the map, so a run
        that keeps one full ``MapState`` per frame keeps one full occupancy grid per
        revision: 30 GB on a 7,690-frame run.  This shell has no arrays at all.
        """
        return replace(cls.empty(), revision=int(revision))

    @classmethod
    def empty(cls) -> MapState:
        return cls(
            revision=0,
            landmarks=LandmarkTable.empty(),
            occupancy=VoxelMap.empty(),
            keyframe_ids=(),
            keyframe_poses=(),
            keyframe_segments=(),
            scale=1.0,
        )


@dataclass(frozen=True, slots=True)
class TrackView:
    """Read-only copy of the frame's associations, for diagnostics and review.

    ``pixels`` are positions in the processed image; ``mapped`` marks tracks that
    are landmarks; ``inlier`` marks associations accepted by the pose estimate
    (all False when the frame was not accepted).

    The frame's pose update is carried per landmark track: ``predicted`` is the
    landmark projected through the *prior* pose (the motion-model prediction made
    before this image was used) and ``reprojected`` its projection through the
    *posterior* pose accepted for the frame, both against the map as it was before
    the frame.  ``pixels - predicted`` is the innovation, ``pixels - reprojected``
    the residual the pose could not explain.  Rows without a value are NaN.
    """

    ids: Int64Array
    pixels: Float32Array
    mapped: npt.NDArray[np.bool_]
    inlier: npt.NDArray[np.bool_]
    predicted: Float32Array | None = None
    reprojected: Float32Array | None = None

    def __post_init__(self) -> None:
        for name in ("predicted", "reprojected"):
            given = getattr(self, name)
            shape = (np.asarray(self.ids).size, 2)
            value = (
                np.full(shape, np.nan, np.float32)
                if given is None
                else _readonly_copy(given, np.float32)
            )
            if value.shape != shape:
                raise ValueError(f"{name} must hold one pixel per track")
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        ids = _readonly_copy(self.ids, np.int64)
        pixels = _readonly_copy(self.pixels, np.float32)
        mapped = _readonly_copy(self.mapped, np.bool_)
        inlier = _readonly_copy(self.inlier, np.bool_)
        n = ids.size
        if pixels.shape != (n, 2) or mapped.shape != (n,) or inlier.shape != (n,):
            raise ValueError("track view arrays must share one length")
        object.__setattr__(self, "ids", ids)
        object.__setattr__(self, "pixels", pixels)
        object.__setattr__(self, "mapped", mapped)
        object.__setattr__(self, "inlier", inlier)


@dataclass(frozen=True, slots=True)
class Snapshot:
    """Immutable per-frame result.

    ``pose`` is present when the frame produced an accepted measurement, or when a
    rejected frame carries a *provisional* pose: the motion prior's mean, recorded so the
    trajectory stays continuous through a loss.  A provisional pose commits no landmark,
    no keyframe and no map revision, and ``provisional`` is the flag that separates it
    from a measurement.
    """

    frame_id: int
    timestamp_s: float
    status: Status
    pose: Rigid | None
    map: MapState
    keyframe: bool = False
    diagnostics: tuple[tuple[str, float], ...] = field(default_factory=tuple)
    reason: str = ""
    tracks: TrackView | None = None
    provisional: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.status, Status):
            raise TypeError("status must be a Status")
        if not np.isfinite(self.timestamp_s):
            raise ValueError("timestamp_s must be finite")
        if self.pose is not None and self.pose.target != self.frame_id:
            raise ValueError("snapshot pose target must match frame_id")
        if self.status is not Status.TRACKING and self.pose is not None and not self.provisional:
            raise ValueError("only an accepted or provisional frame carries a pose")
        if self.provisional and self.status is not Status.REJECTED:
            raise ValueError("only a rejected frame can carry a provisional pose")
        if self.keyframe and self.status is not Status.TRACKING:
            raise ValueError("only an accepted frame can be a keyframe")
        if self.provisional and self.keyframe:
            raise ValueError("a provisional pose cannot be a keyframe")

    @property
    def accepted(self) -> bool:
        return self.status is Status.TRACKING


# Bit ``i`` of the ``kf_trigger`` diagnostic is set when criterion ``i`` asked for a keyframe.
KEYFRAME_TRIGGERS: tuple[str, ...] = (
    "translational flow",
    "total flow",
    "landmark support lost",
    "coverage drop",
)


def _config_from_fields(values: dict[str, Any]) -> Config:
    """A Config from pickled field values (see ``Config.__reduce__``)."""
    return Config(**{name: v for name, v in values.items() if name in Config.__dataclass_fields__})


__all__ = [
    "GATE_CONFIDENCE",
    "KEYFRAME_TRIGGERS",
    "VOXEL_AXIS_LIMIT",
    "Config",
    "Frame",
    "LandmarkTable",
    "MapState",
    "Snapshot",
    "Status",
    "TrackView",
    "VoxelMap",
    "pack_voxel_keys",
    "unpack_voxel_keys",
]
