"""Score a run against an independent SfM reference: drift of scale and heading, not self-agreement.

Every internal metric of a monocular map is blind to a smooth global error: a map that shrinks
or turns as the camera moves still reprojects onto its own images.  The reference is a COLMAP
reconstruction of the same video (``--reference``, an NPZ: ``frame_ids``, ``model``,
``centres`` and world->camera ``rotations`` per registered frame; each model has its own
arbitrary scale), built by global bundle adjustment from SIFT matches and therefore
independent of every estimator choice here.

Per reference model the run's *tracked* camera centres are aligned by Sim(3) (Umeyama):

* globally - the residual left after one similarity is the run's global shape error;
* in sliding windows of ``--window`` reference frames - each window's fitted scale and
  rotation, relative to the first window, are the run's scale and heading **drift**, and the
  window residual is its local shape error;
* keyframe-pair rotation magnitudes against the reference measure a systematic rotation
  scale (a wrong focal length over-rotates every turn by f_true / f_used).

Those figures compare only the frames of one run segment within a model: they measure a
segment's own shape.  Units: residuals as a share of the aligned extent, scale as natural log,
angles in degrees.

**Layout** is the other half: where segments and passes sit relative to each other.  COLMAP's
models span revisits (on a test recording two of them each hold two passes thousands of frames
apart), so a model is ground truth for the relative placement of every run
segment that has frames in it.  One similarity is fitted to *all* the run's tracked frames in the
model, whatever their segment - the final map claims one frame - and the residual is reported in
viewing depths (the reference's median keypoint depth over the model): 0.25 means a camera, and
what it reconstructed, sits a quarter of the scene depth from where the rest of the map implies.
Per-segment shape cannot see this; a run whose segments were each right scored well while one
of them sat 3 viewing depths from its place.

One similarity over a model mixes two things: the shape of what a few hundred frames built, and the
scale carried across every pan between them.  **Layout by window** separates them the way odometry
benchmarks do (relative error at several path lengths: KITTI's subsequences, the TUM relative pose
error): for each length in ``SPANS``, every window of that many frames inside a model, stepping half
a window, is aligned by its own similarity, and the residuals of all windows are pooled, in viewing
depths of the window.  On a test recording a run whose residual in one model is 0.155 over 2,500
frames is at 0.003 over 100 frames and 0.009 over 400: the pieces are right and their relative scale
is not, and that scale is where the reference is weakest too - a model without a revisit holds its
scale by the same chain through the same pans, and at that recording's geometry 1 % of focal length
moves that chain's scale by 12 % .

``--against RUN`` puts another run's path in the reference's place (in the reference's units,
model by model), so the same layout figures measure how far two runs of one video are from each
other: repeatability, which needs no truth.  Two runs of one code on a test recording that differ
only in their sampler seed are 0.003 apart over 100 frames and 0.11-0.14 over a whole model:
most of what the layout figures show against the reference is the run's own spread.

**Distances** (``--depth-reference``, an NPZ: per registered frame, COLMAP keypoints
with a 3-D point and their depth).  At every keyframe COLMAP also registered, the run's
landmarks and fused-surface vertices are projected with the run's own pose and K, and each
keypoint with a track of >= 3 views takes the *front-most* projection within 2 px.  The depth
ratio is divided by its median over the keyframe - the local scale; scale drift is the
trajectory's measure - so what remains is each point's relative depth error against its
neighbours.  The two signs mean different things:

* **in front** (nearer than the reference by > 25 %): the point floats in space the camera
  sees through - a real error whatever else the map holds;
* **behind**: front-most is a z-buffer only where the map has a point on the near surface at
  that pixel.  Where it has none, a point legitimately hidden behind it - another part of the
  scene, often another segment - is compared instead.  On three runs, 72-79 % of "behind" came from
  another segment, 2.25x too far, and 86-88 % had a landmark at the reference depth within
  8 px: mostly sparsity, not error.

**Placed surface** asks the question the two scores above cannot.  Dividing by the keyframe's
median removes exactly the error a map is most likely to have - a region at the wrong distance -
and only reference frames that happen to be keyframes are sampled.  Here the fused field is
carried into each reference model by the layout similarity (one per model, fitted to camera
centres) and every keypoint of *every* registered reference camera the run tracked is a ray:
from that camera's centre, marched through the field (the cells the drawn surface uses, posterior
sigma at most two voxels) in half-voxel steps to its first crossing from in front of a surface
to behind it.  COLMAP saw the keypoint along that ray, so the crossing is

* **at the point** (within 25 % of the reference depth);
* **before** it: a surface that is not there - the ray passes through it in reality;
* **beyond** it, or **none** within four times its depth: a hole where the point's surface
  should be.

Shares are of all keypoints, so an empty map scores zero.  Keypoints sit where the image has
texture, which is also where a map has surface: they say nothing about the rest of what the
camera saw.  So beside them **image coverage** is reported, which needs no truth: rays through a
regular grid of the same reference images (every ``IMAGE_GRID_PX`` pixels, every
``IMAGE_EVERY``-th frame - a sampling density), followed to four times the frame's median
reference depth; the share that meets a surface.  On a test recording a map with surface at 76 % of
the keypoints had one along 30 % of the image rays.

The judge this replaces looked for
surface *vertices* near the keypoint's pixel: covered if any lay within one voxel's footprint,
depth from the front-most within 2 px.  A voxel's footprint is 15 px at the median, so 2 px
judged 29 % of the keypoints and saw through the lattice at many of those: of its "behind"
verdicts (10 % on one run) 90 % had a vertex at the right depth inside the footprint, while
"covered" (93 %) counted keypoints whose ray meets no surface (20 %).

**Observed landmarks** have no such confound: only landmarks the keyframe itself tracked (visible
by definition), at the pixel it observed them, against the COLMAP keypoint within 2 px; read from
the run's ``online.pkl``.  It measures each keyframe's own structure; errors in where *other*
parts of the map sit show as "in front".
"""

from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt
from scipy.spatial import cKDTree

from ..frames import pack_voxel_keys
from ..rigid import rotation_angle_deg
from .archive import ResultArchive, load_result
from .score import _similarity
from .view import surface_zero_crossings

FloatArray = npt.NDArray[np.float64]
MATCH_PX = 2.0  # a projection within two pixels observes the keypoint's surface
SURFACE_SIGMA_VOXELS = 2.0  # cells of the drawn surface: posterior sigma at most this
RAY_REACH = 4.0  # a ray is followed to this multiple of its keypoint's depth
SPANS = (100, 200, 400, 800, 1600)  # window lengths of the layout by window, frames (doubling)
IMAGE_GRID_PX, IMAGE_EVERY = 32, 4  # image-coverage rays: grid spacing, every n-th frame


@dataclass(frozen=True, slots=True)
class Similarity:
    """``y ~ scale * R @ x + t``, fitted by Umeyama (the one implementation, bench.score)."""

    scale: float
    rotation: FloatArray
    translation: FloatArray

    @classmethod
    def fit(cls, source: FloatArray, target: FloatArray) -> Similarity:
        scale, rotation, translation = _similarity(source, target)
        return cls(scale, rotation, translation)

    def apply(self, points: FloatArray) -> FloatArray:
        return self.scale * points @ self.rotation.T + self.translation


def _extent(points: FloatArray) -> float:
    return float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))


def score(
    run: ResultArchive, reference: dict[str, npt.NDArray[np.generic]], window: int, min_images: int
) -> dict[str, object]:
    history = run.history
    tracked = {
        int(f): (c, s)
        for f, c, s, status in zip(
            history.frame_ids,
            history.centres,
            history.column("segment"),
            history.statuses,
            strict=True,
        )
        if status == "tracking" and np.all(np.isfinite(c))
    }
    keyframes = {
        int(f): (np.asarray(r, np.float64), int(s))
        for f, r, s in zip(
            run.keyframe_ids, run.keyframe_rotations, run.keyframe_segments, strict=True
        )
    }
    frames = np.asarray(reference["frame_ids"], np.int64)
    models = np.asarray(reference["model"], np.int64)
    centres = np.asarray(reference["centres"], np.float64)
    rotations = np.asarray(reference["rotations"], np.float64)
    report: dict[str, object] = {}
    ratios: list[float] = []
    for model in np.unique(models):
        rows = np.flatnonzero(models == model)
        if rows.size < min_images:
            continue
        shared = [i for i in rows if int(frames[i]) in tracked]
        if len(shared) < window:
            continue
        # Compare within the run segment that covers most of this model.
        segments = np.array([tracked[int(frames[i])][1] for i in shared])
        values, counts = np.unique(segments, return_counts=True)
        keep = [i for i, s in zip(shared, segments, strict=True) if s == values[np.argmax(counts)]]
        if len(keep) < window:
            continue
        ours = np.array([tracked[int(frames[i])][0] for i in keep])
        theirs = centres[keep]
        overall = Similarity.fit(ours, theirs)
        residual = np.linalg.norm(overall.apply(ours) - theirs, axis=1) / max(
            _extent(theirs), 1e-12
        )
        # Drift of each window is measured against the model's overall alignment, not its
        # first window: referenced to the first window, one locally wrong window at the
        # start (seed3_full: residual 4.5 % after a re-initialisation) made a segment whose
        # windows otherwise agree to 0.1 % read as 106 deg of heading drift.
        drift: list[dict[str, float]] = []
        first = overall
        for start in range(0, len(keep) - window + 1, max(window // 2, 1)):
            a, b = ours[start : start + window], theirs[start : start + window]
            spread = np.linalg.svd(a - a.mean(axis=0), compute_uv=False)
            if spread[1] < 1e-3 * spread[0]:  # a straight segment does not fix a rotation
                continue
            local = Similarity.fit(a, b)
            drift.append(
                {
                    "frame": float(frames[keep[start]]),
                    "residual": float(
                        np.median(np.linalg.norm(local.apply(a) - b, axis=1))
                        / max(_extent(b), 1e-12)
                    ),
                    "log_scale": float(np.log(local.scale / first.scale)),
                    "heading_deg": rotation_angle_deg(first.rotation.T @ local.rotation),
                }
            )
        # Consecutive keyframes that both have a reference pose, at most 40 frames apart.
        turns = [i for i in rows if int(frames[i]) in keyframes]
        for i, j in itertools.pairwise(turns):
            fi, fj = int(frames[i]), int(frames[j])
            if fj - fi > 40 or keyframes[fi][1] != keyframes[fj][1]:
                continue
            theirs_turn = rotation_angle_deg(rotations[j] @ rotations[i].T)
            if theirs_turn > 2.0:  # small turns are dominated by noise in either estimate
                ours_turn = rotation_angle_deg(keyframes[fj][0] @ keyframes[fi][0].T)
                ratios.append(ours_turn / theirs_turn)
        log_scales = np.array([d["log_scale"] for d in drift]) if drift else np.zeros(1)
        headings = np.array([d["heading_deg"] for d in drift]) if drift else np.zeros(1)
        report[f"model_{int(model)}"] = {
            "frames": [int(frames[keep[0]]), int(frames[keep[-1]])],
            "shared": len(keep),
            "global_residual_p50": float(np.median(residual)),
            "global_residual_p90": float(np.percentile(residual, 90)),
            "local_residual_p50": float(np.median([d["residual"] for d in drift]))
            if drift
            else float("nan"),
            "local_residual_max": float(np.max([d["residual"] for d in drift]))
            if drift
            else float("nan"),
            "scale_drift_log_max": float(np.max(np.abs(log_scales))),
            "heading_drift_deg_max": float(np.max(headings)),
            "windows": drift,
        }
    report["rotation_ratio_p50"] = float(np.median(ratios)) if ratios else float("nan")
    report["rotation_pairs"] = len(ratios)
    return report


def layout(
    run: ResultArchive,
    reference: dict[str, npt.NDArray[np.generic]],
    depth_reference: dict[str, npt.NDArray[np.generic]],
    min_frames: int,
) -> dict[str, dict[str, float | int]]:
    """Per reference model: one similarity over every tracked frame; residual in viewing depths."""
    history = run.history
    tracked = _tracked(run)
    segment = dict(zip((int(f) for f in history.frame_ids), history.column("segment"), strict=True))
    frames = np.asarray(reference["frame_ids"], np.int64)
    models = np.asarray(reference["model"], np.int64)
    centres = np.asarray(reference["centres"], np.float64)
    offsets = np.asarray(depth_reference["offsets"], np.int64)
    depth_of = {
        int(f): float(np.median(np.asarray(depth_reference["depth"][offsets[j] : offsets[j + 1]])))
        for j, f in enumerate(np.asarray(depth_reference["frame_ids"], np.int64))
        if offsets[j + 1] > offsets[j]
    }
    report: dict[str, dict[str, float | int]] = {}
    for model in np.unique(models):
        rows = [i for i in np.flatnonzero(models == model) if int(frames[i]) in tracked]
        depths = [depth_of[int(frames[i])] for i in rows if int(frames[i]) in depth_of]
        if len(rows) < min_frames or not depths:
            continue
        ours = np.array([tracked[int(frames[i])] for i in rows])
        fit = Similarity.fit(ours, centres[rows])
        residual = np.linalg.norm(fit.apply(ours) - centres[rows], axis=1) / float(
            np.median(depths)
        )
        report[f"model_{int(model)}"] = {
            "frames": len(rows),
            "segments": len({int(segment[int(frames[i])]) for i in rows}),
            "residual_p50": float(np.median(residual)),
            "residual_p90": float(np.percentile(residual, 90)),
            "residual_max": float(residual.max()),
        }
    return report


def _tracked(run: ResultArchive) -> dict[int, FloatArray]:
    """Final camera centre of every frame the run tracked."""
    history = run.history
    return {
        int(f): np.asarray(c, np.float64)
        for f, c, status in zip(history.frame_ids, history.centres, history.statuses, strict=True)
        if status == "tracking" and np.all(np.isfinite(c))
    }


def layout_by_window(
    run: ResultArchive,
    reference: dict[str, npt.NDArray[np.generic]],
    depth_reference: dict[str, npt.NDArray[np.generic]],
    min_frames: int,
) -> dict[str, dict[str, float | int]]:
    """Per window length in ``SPANS``: residuals after one similarity per window, pooled.

    A window is ``span`` frames of one model with at least nine tenths of its reference
    frames registered and tracked; windows step by half their length.  Residuals are in
    viewing depths of the window (the median reference depth of its frames).
    """
    tracked = _tracked(run)
    frames = np.asarray(reference["frame_ids"], np.int64)
    models = np.asarray(reference["model"], np.int64)
    centres = np.asarray(reference["centres"], np.float64)
    spacing = int(np.min(np.diff(np.unique(frames))))
    offsets = np.asarray(depth_reference["offsets"], np.int64)
    depth_of = {
        int(f): float(np.median(np.asarray(depth_reference["depth"][offsets[j] : offsets[j + 1]])))
        for j, f in enumerate(np.asarray(depth_reference["frame_ids"], np.int64))
        if offsets[j + 1] > offsets[j]
    }
    report: dict[str, dict[str, float | int]] = {}
    for span in SPANS:
        full = span // spacing + 1
        pooled: list[FloatArray] = []
        for model in np.unique(models):
            rows = np.flatnonzero(models == model)
            if rows.size < min_frames:
                continue
            rows = rows[np.argsort(frames[rows])]
            model_frames = frames[rows]
            for first in range(int(model_frames[0]), int(model_frames[-1]) - span + 1, span // 2):
                inside = rows[(model_frames >= first) & (model_frames <= first + span)]
                use = [
                    i for i in inside if int(frames[i]) in tracked and int(frames[i]) in depth_of
                ]
                if len(use) < 0.9 * full:
                    continue
                ours = np.array([tracked[int(frames[i])] for i in use])
                fit = Similarity.fit(ours, centres[use])
                depth = float(np.median([depth_of[int(frames[i])] for i in use]))
                pooled.append(np.linalg.norm(fit.apply(ours) - centres[use], axis=1) / depth)
        if pooled:
            residual = np.concatenate(pooled)
            report[str(span)] = {
                "windows": len(pooled),
                "residual_p50": float(np.median(residual)),
                "residual_p90": float(np.percentile(residual, 90)),
            }
    return report


def reference_from_run(
    other: ResultArchive, reference: dict[str, npt.NDArray[np.generic]], min_frames: int
) -> dict[str, npt.NDArray[np.generic]]:
    """``reference`` with another run's path in place of its camera centres.

    Model by model the other run's tracked centres are carried into the model's frame by one
    similarity, so depths and units stay the reference's; frames the other run did not track
    and models with fewer than ``min_frames`` such frames are left out.
    """
    tracked = _tracked(other)
    frames = np.asarray(reference["frame_ids"], np.int64)
    models = np.asarray(reference["model"], np.int64)
    centres = np.asarray(reference["centres"], np.float64)
    keep: list[int] = []
    placed: list[FloatArray] = []
    for model in np.unique(models):
        rows = [int(i) for i in np.flatnonzero(models == model) if int(frames[i]) in tracked]
        if len(rows) < min_frames:
            continue
        theirs = np.array([tracked[int(frames[i])] for i in rows])
        keep.extend(rows)
        placed.append(Similarity.fit(theirs, centres[rows]).apply(theirs))
    out = {key: np.asarray(value)[keep] for key, value in reference.items() if key != "note"}
    out["centres"] = np.concatenate(placed) if placed else np.empty((0, 3))
    return out


def first_crossing(
    keys: npt.NDArray[np.int64],
    values: FloatArray,
    resolution: float,
    origin: FloatArray,
    rays: FloatArray,
    reach: FloatArray,
) -> FloatArray:
    """Depth along each ray of its first crossing from in front of a surface to behind it.

    ``keys`` (sorted) and ``values`` are the field's cells: the signed range residual at the
    cell centre, negative in front of the surface.  A ray is ``origin + depth * rays[i]``; it
    is sampled every half voxel, each sample taking its cell's value, and the first pair of
    consecutive samples that goes from negative to positive is interpolated.  NaN where there
    is none up to ``reach[i]``.
    """
    step = 0.5 * resolution / np.linalg.norm(rays, axis=1)
    count = np.ceil(reach / step).astype(np.int64)
    out = np.full(rays.shape[0], np.nan)
    order = np.argsort(count)
    for chunk in np.array_split(order, max(1, order.size // 256)):
        depth = step[chunk, None] * np.arange(1, int(count[chunk].max()) + 1)[None, :]
        points = origin + depth[..., None] * rays[chunk, None, :]
        wanted = pack_voxel_keys(np.floor(points.reshape(-1, 3) / resolution).astype(np.int64))
        at = np.minimum(np.searchsorted(keys, wanted), keys.size - 1)
        field = np.where(keys[at] == wanted, values[at], np.nan).reshape(depth.shape)
        field[depth > reach[chunk, None]] = np.nan
        crossing = (field[:, :-1] < 0.0) & (field[:, 1:] > 0.0)
        rows = np.flatnonzero(crossing.any(axis=1))
        first = crossing.argmax(axis=1)[rows]
        before, after = field[rows, first], field[rows, first + 1]
        out[chunk[rows]] = depth[rows, first] + step[chunk[rows]] * before / (before - after)
    return out


def placed_surface(
    run: ResultArchive,
    reference: dict[str, npt.NDArray[np.generic]],
    depth_reference: dict[str, npt.NDArray[np.generic]],
    min_frames: int,
) -> dict[str, float | int]:
    """The fused field in each reference model's frame, along every reference keypoint's ray."""
    k = np.asarray(run.metadata["K"], np.float64)
    distortion = np.asarray(run.metadata["distortion"], np.float64)
    drawn = np.asarray(run.voxel_weight, np.float64) >= 1.0 / SURFACE_SIGMA_VOXELS**2
    keys = pack_voxel_keys(run.voxel_indices[drawn])
    order = np.argsort(keys)
    keys, values = keys[order], np.asarray(run.voxel_distance, np.float64)[drawn][order]
    history = run.history
    tracked = {
        int(f): c
        for f, c, status in zip(history.frame_ids, history.centres, history.statuses, strict=True)
        if status == "tracking" and np.all(np.isfinite(c))
    }
    frames = np.asarray(reference["frame_ids"], np.int64)
    models = np.asarray(reference["model"], np.int64)
    centres = np.asarray(reference["centres"], np.float64)
    rotations = np.asarray(reference["rotations"], np.float64)
    pose_of = {(int(m), int(f)): i for i, (m, f) in enumerate(zip(models, frames, strict=True))}
    depth_frames = np.asarray(depth_reference["frame_ids"], np.int64)
    depth_models = np.asarray(depth_reference["model"], np.int64)
    offsets = np.asarray(depth_reference["offsets"], np.int64)
    logs: list[FloatArray] = []
    width, height = (int(v) for v in run.metadata["processed_size"])
    grid = np.stack(
        np.meshgrid(
            np.arange(IMAGE_GRID_PX // 2, width, IMAGE_GRID_PX, dtype=np.float64),
            np.arange(IMAGE_GRID_PX // 2, height, IMAGE_GRID_PX, dtype=np.float64),
        ),
        axis=-1,
    ).reshape(-1, 2)
    grid_rays = np.column_stack(
        ((grid[:, 0] - k[0, 2]) / k[0, 0], (grid[:, 1] - k[1, 2]) / k[1, 1], np.ones(len(grid)))
    )
    image_met: list[float] = []
    for model in np.unique(models):
        rows = [i for i in np.flatnonzero(models == model) if int(frames[i]) in tracked]
        if len(rows) < min_frames or keys.size == 0:
            continue
        fit = Similarity.fit(np.array([tracked[int(frames[i])] for i in rows]), centres[rows])
        for nth, j in enumerate(np.flatnonzero(depth_models == model)):
            i = pose_of.get((int(model), int(depth_frames[j])))
            if i is None or int(depth_frames[j]) not in tracked:
                continue  # the run has no map of a place it did not track
            span = slice(offsets[j], offsets[j + 1])
            keep = np.asarray(depth_reference["track_length"][span]) >= 3
            keypoints = np.asarray(depth_reference["xy"][span], np.float64)[keep]
            depth = np.asarray(depth_reference["depth"][span], np.float64)[keep] / fit.scale
            if keypoints.shape[0] == 0:
                continue
            if np.any(np.abs(distortion) > 1e-12):  # the run processed undistorted frames
                keypoints = cv2.undistortPoints(keypoints.reshape(-1, 1, 2), k, distortion, P=k)[
                    :, 0
                ]
            # Camera rays (z = 1) into the reference frame and on into the run's.
            rays = np.column_stack(
                (
                    (keypoints[:, 0] - k[0, 2]) / k[0, 0],
                    (keypoints[:, 1] - k[1, 2]) / k[1, 1],
                    np.ones(keypoints.shape[0]),
                )
            )
            rays = rays @ rotations[i] @ fit.rotation
            origin = (centres[i] - fit.translation) @ fit.rotation / fit.scale
            met = first_crossing(keys, values, run.voxel_size, origin, rays, RAY_REACH * depth)
            logs.append(np.log(depth / met))
            if nth % IMAGE_EVERY == 0:
                reach = np.full(len(grid), RAY_REACH * float(np.median(depth)))
                seen = first_crossing(
                    keys,
                    values,
                    run.voxel_size,
                    origin,
                    grid_rays @ rotations[i] @ fit.rotation,
                    reach,
                )
                image_met.append(float(np.mean(np.isfinite(seen))))
    if not logs:
        return {"keypoints": 0}
    log = np.concatenate(logs)
    beyond = np.log(1.25)
    at_point = np.abs(log) <= beyond  # False for NaN
    return {
        "keypoints": int(log.size),
        "at_point": float(np.mean(at_point)),
        "before": float(np.mean(log > beyond)),
        "beyond": float(np.mean(log < -beyond)),
        "none": float(np.mean(np.isnan(log))),
        "error_p50": float(np.expm1(np.median(np.abs(log[at_point])))) if at_point.any() else 0.0,
        "image": float(np.mean(image_met)) if image_met else 0.0,
    }


def _front_depths(
    points: FloatArray,
    rotation: FloatArray,
    translation: FloatArray,
    k: FloatArray,
    keypoints: FloatArray,
    size: tuple[int, int],
    radius: FloatArray | float = MATCH_PX,
) -> FloatArray:
    """Depth of the front-most projected point within ``radius`` px of each keypoint (NaN: none)."""
    cam = points @ rotation.T + translation
    cam = cam[cam[:, 2] > 1e-9]
    uv = cam[:, :2] / cam[:, 2:3] * np.array([k[0, 0], k[1, 1]]) + k[:2, 2]
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < size[0]) & (uv[:, 1] >= 0) & (uv[:, 1] < size[1])
    uv, depth = uv[inside], cam[inside, 2]
    out = np.full(len(keypoints), np.nan)
    if depth.size:
        for row, group in enumerate(cKDTree(uv).query_ball_point(keypoints, r=radius)):
            if group:
                out[row] = depth[group].min()
    return out


def _summary(log: FloatArray) -> dict[str, float | int]:
    """Statistics of log(reference / ours) depth ratios after the per-keyframe scale."""
    beyond = np.log(1.25)
    return {
        "n": int(log.size),
        "error_p50": float(np.expm1(np.median(np.abs(log)))),
        "error_p90": float(np.expm1(np.percentile(np.abs(log), 90))),
        "beyond_25pct": float(np.mean(np.abs(log) > beyond)),
        "in_front_25pct": float(np.mean(log > beyond)),
        "behind_25pct": float(np.mean(log < -beyond)),
    }


def observations(path: Path) -> dict[int, tuple[npt.NDArray[np.int64], FloatArray]]:
    """Per keyframe of the run: the track ids it observed and their pixels (``online.pkl``)."""
    from sightline.bench.video import load_online

    keyframes = load_online(path).estimator._trajectory.keyframes
    return {int(kf.frame_id): (np.asarray(kf.ids), np.asarray(kf.pixels)) for kf in keyframes}


def distances(
    run: ResultArchive,
    reference: dict[str, npt.NDArray[np.generic]],
    observed: dict[int, tuple[npt.NDArray[np.int64], FloatArray]],
) -> dict[str, object]:
    """Relative depth error of landmarks and surface at keyframes COLMAP also registered."""
    k = np.asarray(run.metadata["K"], np.float64)
    distortion = np.asarray(run.metadata["distortion"], np.float64)
    width, height = (int(v) for v in run.metadata["processed_size"])
    vertices, _, _ = surface_zero_crossings(
        run.voxel_indices,
        run.voxel_distance,
        run.voxel_weight,
        run.voxel_intensity,
        run.voxel_size,
        10**9,
        2.0,
    )
    keyframe = {int(f): i for i, f in enumerate(run.keyframe_ids)}
    frames = np.asarray(reference["frame_ids"], np.int64)
    offsets = np.asarray(reference["offsets"], np.int64)
    errors: dict[str, list[FloatArray]] = {"landmarks": [], "surface": [], "observed": []}
    landmark_row = {int(v): r for r, v in enumerate(run.landmark_ids)}
    for j, frame in enumerate(frames):
        if int(frame) not in keyframe:
            continue
        rows = slice(offsets[j], offsets[j + 1])
        keep = np.asarray(reference["track_length"][rows]) >= 3
        keypoints = np.asarray(reference["xy"][rows], np.float64)[keep]
        depth = np.asarray(reference["depth"][rows], np.float64)[keep]
        if np.any(np.abs(distortion) > 1e-12):  # the run processed undistorted frames
            keypoints = cv2.undistortPoints(keypoints.reshape(-1, 1, 2), k, distortion, P=k)[:, 0]
        i = keyframe[int(frame)]
        pose = (run.keyframe_rotations[i], run.keyframe_translations[i])
        ours = _front_depths(run.landmark_means, *pose, k, keypoints, (width, height))
        ratio = depth / ours
        matched = np.isfinite(ratio)
        if np.count_nonzero(matched) < 10:
            continue
        scale = float(np.median(ratio[matched]))  # the keyframe's local scale
        errors["landmarks"].append(np.log(ratio[matched] / scale))
        surface = depth / _front_depths(vertices, *pose, k, keypoints, (width, height))
        if np.count_nonzero(np.isfinite(surface)) >= 10:
            errors["surface"].append(np.log(surface[np.isfinite(surface)] / scale))
        if int(frame) in observed:
            ids, pixels = observed[int(frame)]
            seen = np.array([n for n, v in enumerate(ids) if int(v) in landmark_row], np.int64)
            rows_seen = np.array([landmark_row[int(ids[n])] for n in seen], np.int64)
            if seen.size:
                ours_seen = (run.landmark_means[rows_seen] @ pose[0].T + pose[1])[:, 2]
                gap, nearest = cKDTree(keypoints).query(pixels[seen], distance_upper_bound=MATCH_PX)
                hit = np.isfinite(gap) & (ours_seen > 0.0)
                if np.count_nonzero(hit) >= 10:
                    own = depth[nearest[hit]] / ours_seen[hit]
                    errors["observed"].append(np.log(own / np.median(own)))
    report: dict[str, object] = {"surface_vertices": len(vertices)}
    for name, parts in errors.items():
        if parts:
            report[name] = _summary(np.concatenate(parts))
    return report


def _print_layout(
    placed: dict[str, dict[str, float | int]], windows: dict[str, dict[str, float | int]]
) -> None:
    for key, v in placed.items():
        print(
            f"  layout {key}: {v['frames']} frames of {v['segments']} segment(s), residual "
            f"p50 {v['residual_p50']:.3f} p90 {v['residual_p90']:.3f} "
            f"max {v['residual_max']:.2f} viewing depths"
        )
    if placed:
        worst = max(v["residual_p90"] for v in placed.values())
        print(f"  layout worst model p90 {worst:.3f} viewing depths")
    if windows:
        print(
            "  layout by window, p90 in viewing depths: "
            + " | ".join(
                f"{span} frames {v['residual_p90']:.4f} ({v['windows']})"
                for span, v in windows.items()
            )
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="sightline score",
        description=(__doc__ or "").split("\n\n")[0],
        epilog="--reference: NPZ of COLMAP's registered frames, arrays frame_ids, model, centres "
        "(model frame) and rotations (world->camera), one row per frame.  --depth-reference: NPZ "
        "of its keypoints with a 3-D point, per frame: frame_ids, model, offsets (row ranges), "
        "and per keypoint xy, depth, track_length.",
    )
    parser.add_argument("runs", nargs="+", help="run directories containing map.npz")
    parser.add_argument("--reference", type=Path, required=True, help="COLMAP poses (NPZ)")
    parser.add_argument("--window", type=int, default=25, help="reference frames per window")
    parser.add_argument("--min-images", type=int, default=77, help="smallest model used")
    parser.add_argument(
        "--depth-reference", type=Path, required=True, help="COLMAP keypoint depths (NPZ)"
    )
    parser.add_argument("--json", action="store_true", help="print the full report as JSON")
    parser.add_argument(
        "--against", type=Path, help="another run's directory: layout against its path instead"
    )
    args = parser.parse_args(argv)
    with np.load(args.reference) as data:
        reference = {key: data[key] for key in data.files}
    with np.load(args.depth_reference) as data:
        depth_reference = {key: data[key] for key in data.files}
    if args.against is not None:
        reference = reference_from_run(
            load_result(args.against / "map.npz"), reference, args.min_images
        )
    for path in args.runs:
        run = load_result(Path(path) / "map.npz")
        if args.against is not None:
            whole = layout(run, reference, depth_reference, args.window)
            windows = layout_by_window(run, reference, depth_reference, args.min_images)
            if args.json:
                print(
                    json.dumps(
                        {
                            "run": path,
                            "against": str(args.against),
                            "layout": whole,
                            "layout_by_window": windows,
                        },
                        indent=1,
                    )
                )
                continue
            print(f"{path} against {args.against}:")
            _print_layout(whole, windows)
            continue
        report = score(run, reference, args.window, args.min_images)
        report["distances"] = distances(
            run, depth_reference, observations(Path(path) / "online.pkl")
        )
        whole = layout(run, reference, depth_reference, args.window)
        windows = layout_by_window(run, reference, depth_reference, args.min_images)
        report["layout"], report["layout_by_window"] = whole, windows
        report["placed_surface"] = placed_surface(run, reference, depth_reference, args.window)
        if args.json:
            print(json.dumps({"run": path, **report}, indent=1))
            continue
        ratio, pairs = report["rotation_ratio_p50"], report["rotation_pairs"]
        print(f"{path}: rotation ratio p50 {ratio:.3f} over {pairs} keyframe turns")
        for key, value in report.items():
            if key.startswith("model_") and isinstance(value, dict):
                v = value
                print(
                    f"  {key} frames {v['frames'][0]}-{v['frames'][1]} n={v['shared']}: "
                    f"global residual {v['global_residual_p50']:.3f}"
                    f"/{v['global_residual_p90']:.3f}, local {v['local_residual_p50']:.3f} "
                    f"(worst window {v['local_residual_max']:.3f}), "
                    f"|log scale drift| max {v['scale_drift_log_max']:.2f}, "
                    f"heading drift max {v['heading_drift_deg_max']:.1f} deg"
                )
        _print_layout(whole, windows)
        depth = report["distances"]
        assert isinstance(depth, dict)
        for name in ("observed", "landmarks", "surface"):
            d = depth.get(name)
            if isinstance(d, dict):
                print(
                    f"  {name}: n={d['n']} relative depth error p50 {d['error_p50']:.1%} "
                    f"p90 {d['error_p90']:.1%}, >25 % off {d['beyond_25pct']:.1%}: "
                    f"in front {d['in_front_25pct']:.1%}, behind {d['behind_25pct']:.1%}"
                )
        placed_at = report["placed_surface"]
        assert isinstance(placed_at, dict)
        if placed_at["keypoints"]:
            print(
                f"  placed surface: {placed_at['keypoints']} reference rays: surface at the "
                f"point {placed_at['at_point']:.1%} (depth error p50 "
                f"{placed_at['error_p50']:.1%}), before it {placed_at['before']:.1%}, hole "
                f"{placed_at['beyond'] + placed_at['none']:.1%} "
                f"(something beyond {placed_at['beyond']:.1%}); of all image rays "
                f"{placed_at['image']:.1%} meet a surface"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
