"""Independent scoring for benchmark artifacts.

Ground truth is read only here, after inference, and never enters the estimator.
The trajectory comparison fits one global similarity transform.  A short
synthetic sequence with little orientation change is a smoke test, not evidence
of general accuracy.
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt

from .archive import StepHistory, load_result

FloatArray = npt.NDArray[np.float64]


def _similarity(source: FloatArray, target: FloatArray) -> tuple[float, FloatArray, FloatArray]:
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3:
        raise ValueError("alignment arrays must both have shape (N, 3)")
    if source.shape[0] < 3:
        raise ValueError("a similarity alignment needs at least three points")
    source_mean = np.mean(source, axis=0)
    target_mean = np.mean(target, axis=0)
    centred_source = source - source_mean
    centred_target = target - target_mean
    covariance = centred_target.T @ centred_source / source.shape[0]
    left, singular, right = np.linalg.svd(covariance)
    correction = np.eye(3)
    correction[2, 2] = 1.0 if np.linalg.det(left @ right) >= 0.0 else -1.0
    rotation = left @ correction @ right
    denominator = float(np.sum(centred_source * centred_source) / source.shape[0])
    if denominator <= 0.0:
        raise ValueError("cannot align a degenerate trajectory")
    scale = float(np.trace(np.diag(singular) @ correction) / denominator)
    translation = target_mean - scale * (rotation @ source_mean)
    return scale, rotation, translation


def _latency(history: StepHistory) -> dict[str, Any]:
    times = np.asarray(history.wall_time_s, dtype=np.float64)
    if times.size == 0:
        return {}
    revision_step = np.asarray(history.keyframe, dtype=bool)
    ordinary = times[~revision_step]
    revision = times[revision_step]

    def stats(values: npt.NDArray[np.float64]) -> dict[str, float] | None:
        if values.size == 0:
            return None
        return {
            "count": float(values.size),
            "p50_ms": float(np.percentile(values, 50.0) * 1000.0),
            "p95_ms": float(np.percentile(values, 95.0) * 1000.0),
            "max_ms": float(np.max(values) * 1000.0),
        }

    return {
        "ordinary": stats(ordinary),
        "revision": stats(revision),
        "total_estimator_seconds": float(np.sum(times)),
    }


def score_archive(result_path: str | Path, truth_path: str | Path) -> dict[str, Any]:
    result = load_result(result_path)
    with np.load(Path(truth_path), allow_pickle=False) as truth_archive:
        truth_ids = np.asarray(truth_archive["frame_ids"], dtype=np.int64).reshape(-1)
        truth_centres = np.asarray(truth_archive["centres"], dtype=np.float64).reshape(-1, 3)
    if truth_ids.size != truth_centres.shape[0]:
        raise ValueError("truth frame_ids and centres have different lengths")
    lookup = {int(frame_id): truth_centres[index] for index, frame_id in enumerate(truth_ids)}
    history = result.history
    estimated: list[FloatArray] = []
    reference: list[FloatArray] = []
    matched_ids: list[int] = []
    for frame_id, centre, accepted in zip(
        history.frame_ids, history.centres, history.accepted, strict=True
    ):
        if not accepted or not np.all(np.isfinite(centre)):
            continue
        truth = lookup.get(int(frame_id))
        if truth is None:
            continue
        estimated.append(np.asarray(centre, dtype=np.float64))
        reference.append(np.asarray(truth, dtype=np.float64))
        matched_ids.append(int(frame_id))
    versions: dict[str, str] = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
    }
    deterministic = {
        "result": str(result_path),
        "truth": str(truth_path),
        "input_frames": int(history.frame_ids.size),
        "truth_frames": int(truth_ids.size),
        "accepted_frames": int(np.count_nonzero(history.accepted)),
        "accepted_fraction": float(np.mean(history.accepted)) if history.accepted.size else 0.0,
        "matched_frames": len(matched_ids),
        "matched_coverage": (
            float(len(matched_ids) / history.frame_ids.size) if history.frame_ids.size else 0.0
        ),
        "first_accepted_frame_id": int(matched_ids[0]) if matched_ids else None,
        "map_revisions": int(result.map_revision),
        "landmarks": int(result.landmark_ids.size),
        "observed_cells": int(result.voxel_log_odds.size),
        "keyframes": int(result.keyframe_ids.size),
        "latency": _latency(history),
        "versions": versions,
        "semantics": {
            "trajectory": "one global Sim(3) alignment on accepted centres",
            "scale": "first accepted baseline equals one map unit; no metres",
            "probability": "voxel log odds from an inverse sensor model; calibration unmeasured",
        },
    }
    try:
        import scipy

        versions["scipy"] = scipy.__version__
    except ImportError:  # pragma: no cover
        pass
    try:
        import av

        versions["pyav"] = av.__version__
    except ImportError:  # pragma: no cover
        pass
    try:
        import matplotlib

        versions["matplotlib"] = matplotlib.__version__
    except ImportError:  # pragma: no cover
        pass

    if len(matched_ids) < 3:
        deterministic["trajectory"] = {
            "available": False,
            "reason": "fewer than three accepted and matched centres",
        }
        return deterministic
    source = np.stack(estimated)
    target = np.stack(reference)
    scale, rotation, translation = _similarity(source, target)
    aligned = scale * (source @ rotation.T) + translation
    errors = aligned - target
    distances = np.linalg.norm(errors, axis=1)
    rmse = float(np.sqrt(np.mean(np.sum(errors * errors, axis=1))))
    relative_errors: list[float] = []
    for index in range(len(matched_ids) - 1):
        if matched_ids[index + 1] - matched_ids[index] > 8:
            continue
        relative_estimate = aligned[index + 1] - aligned[index]
        relative_truth = target[index + 1] - target[index]
        relative_errors.append(float(np.linalg.norm(relative_estimate - relative_truth)))
    deterministic["trajectory"] = {
        "available": True,
        "similarity_scale": scale,
        "aligned_position_rmse": rmse,
        "aligned_position_median": float(np.median(distances)),
        "aligned_position_max": float(np.max(distances)),
        "rpe_translation_rmse": (
            float(np.sqrt(np.mean(np.square(relative_errors)))) if relative_errors else None
        ),
        "rpe_pairs": len(relative_errors),
        "matched_coverage": float(len(matched_ids) / history.frame_ids.size),
        "note": (
            "one global Sim(3); nearly straight synthetic path has weak orientation constraints"
        ),
    }
    return deterministic


def write_score(
    result_path: str | Path,
    truth_path: str | Path,
    output_path: str | Path,
) -> dict[str, Any]:
    score = score_archive(result_path, truth_path)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(score, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return score


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="sightline truth", description="Score a result archive against withheld truth."
    )
    parser.add_argument("result", type=Path)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    arguments = parser.parse_args(argv)
    score = score_archive(arguments.result, arguments.truth)
    if arguments.output is not None:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(
            json.dumps(score, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    print(json.dumps(score, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
