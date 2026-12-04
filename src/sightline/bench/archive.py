"""Versioned NPZ persistence for final-map inspection state (format 3).

An archive is self-contained and readable with ``allow_pickle=False``.  It holds
the final map (landmark Gaussians, sparse voxel surface field, keyframe poses and
segments), and the per-frame history written by the bench (status, revision,
accepted camera centre, wall time and every estimator diagnostic).  It does not
hold resumable estimator state: no track histories, images or solver internals.
Loading it never imports a decoder or runs the estimator.  Format 3 stores the
fused truncated signed-distance field (``voxel_distance``/``voxel_weight``);
format 2 archives (log-odds occupancy) are not readable by this version.

Semantics of stored quantities
------------------------------
* ``landmark_means`` / ``landmark_covariances``: conditional Gaussian
  N(mu, Sigma) of each landmark in L (map units, map units^2), poses held fixed.
* ``voxel_distance`` / ``voxel_weight``: fused signed range residual (map units)
  and summed inverse variance (dimensionless) per *observed* voxel; the fused
  posterior surface position is N(distance, 1/weight).  ``voxel_log_odds`` is the
  derived logit P(surface inside the voxel); voxels absent from the archive are
  unknown.
* ``voxel_indices`` are integer addresses floor(X_L / h); the cell covers
  [h i, h (i + 1)) and its centre is h (i + 1/2).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from ..frames import MapState, Snapshot, Status

FORMAT_VERSION = 3
ARCHIVE_KIND = "final_map_inspection"
FloatArray = npt.NDArray[np.float64]


def _frozen(array: npt.ArrayLike, dtype: npt.DTypeLike) -> npt.NDArray[Any]:
    out = np.array(array, dtype=dtype, copy=True)
    out.setflags(write=False)
    return out


@dataclass(frozen=True, slots=True)
class StepHistory:
    """Per-frame benchmark history, kept outside the estimator."""

    frame_ids: npt.NDArray[np.int64]
    timestamps_s: FloatArray
    statuses: tuple[str, ...]
    reasons: tuple[str, ...]
    centres: FloatArray  # NaN for frames without an accepted pose
    wall_time_s: FloatArray
    keyframe: npt.NDArray[np.bool_]
    diagnostic_names: tuple[str, ...] = ()
    diagnostics: FloatArray = field(
        default_factory=lambda: np.empty((0, 0))
    )  # (frames, names), NaN = absent

    def __post_init__(self) -> None:
        n = int(np.asarray(self.frame_ids).size)
        object.__setattr__(self, "frame_ids", _frozen(self.frame_ids, np.int64).reshape(n))
        object.__setattr__(self, "timestamps_s", _frozen(self.timestamps_s, np.float64).reshape(n))
        object.__setattr__(self, "centres", _frozen(self.centres, np.float64).reshape(n, 3))
        object.__setattr__(self, "wall_time_s", _frozen(self.wall_time_s, np.float64).reshape(n))
        object.__setattr__(self, "keyframe", _frozen(self.keyframe, np.bool_).reshape(n))
        names = tuple(str(v) for v in self.diagnostic_names)
        table = _frozen(self.diagnostics, np.float64).reshape(n, len(names))
        object.__setattr__(self, "diagnostic_names", names)
        object.__setattr__(self, "diagnostics", table)
        if len(self.statuses) != n or len(self.reasons) != n:
            raise ValueError("history statuses and reasons must have one entry per frame")

    @property
    def accepted(self) -> npt.NDArray[np.bool_]:
        return np.array([s == Status.TRACKING.value for s in self.statuses], bool)

    def column(self, name: str) -> FloatArray:
        if name not in self.diagnostic_names:
            return np.full(self.frame_ids.size, np.nan)
        return np.asarray(self.diagnostics[:, self.diagnostic_names.index(name)])

    @classmethod
    def from_snapshots(cls, rows: list[tuple[Snapshot, float]]) -> StepHistory:
        """Build a history from ``(snapshot, step wall time)`` pairs."""
        names = sorted({key for snap, _ in rows for key, _ in snap.diagnostics})
        position = {name: i for i, name in enumerate(names)}
        table = np.full((len(rows), len(names)), np.nan)
        centres = np.full((len(rows), 3), np.nan)
        for i, (snap, _) in enumerate(rows):
            for key, value in snap.diagnostics:
                table[i, position[key]] = value
            if snap.pose is not None:
                centres[i] = snap.pose.origin_in_target()
        return cls(
            frame_ids=np.array([s.frame_id for s, _ in rows], np.int64),
            timestamps_s=np.array([s.timestamp_s for s, _ in rows]),
            statuses=tuple(s.status.value for s, _ in rows),
            reasons=tuple(s.reason for s, _ in rows),
            centres=centres,
            wall_time_s=np.array([t for _, t in rows]),
            keyframe=np.array([s.keyframe for s, _ in rows], bool),
            diagnostic_names=tuple(names),
            diagnostics=table,
        )


@dataclass(frozen=True, slots=True)
class ResultArchive:
    """Read-only in-memory view of one result archive."""

    map_revision: int
    scale: float
    landmark_ids: npt.NDArray[np.int64]
    landmark_means: FloatArray
    landmark_covariances: FloatArray
    landmark_support: npt.NDArray[np.int64]
    voxel_size: float
    voxel_indices: npt.NDArray[np.int64]
    voxel_distance: npt.NDArray[np.float32]
    voxel_weight: npt.NDArray[np.float32]
    voxel_log_odds: npt.NDArray[np.float32]
    voxel_seen: npt.NDArray[np.uint32]
    voxel_hits: npt.NDArray[np.uint32]
    voxel_intensity: npt.NDArray[np.float32]
    keyframe_ids: npt.NDArray[np.int64]
    keyframe_rotations: FloatArray
    keyframe_translations: FloatArray
    keyframe_segments: npt.NDArray[np.int64]
    history: StepHistory
    metadata: dict[str, Any]

    @property
    def keyframe_centres(self) -> FloatArray:
        return np.asarray(
            -np.einsum("kji,kj->ki", self.keyframe_rotations, self.keyframe_translations)
        )

    @property
    def voxel_centres(self) -> FloatArray:
        return np.asarray(self.voxel_size * (self.voxel_indices.astype(np.float64) + 0.5))

    @property
    def voxel_probability(self) -> npt.NDArray[np.float32]:
        return np.asarray(1.0 / (1.0 + np.exp(-self.voxel_log_odds.astype(np.float64))), np.float32)


def save_result(
    path: str | Path,
    map_state: MapState,
    history: StepHistory,
    *,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Write one versioned archive atomically."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    landmarks, voxels = map_state.landmarks, map_state.occupancy
    poses = map_state.keyframe_poses
    payload: dict[str, Any] = {
        "format_version": np.int64(FORMAT_VERSION),
        "archive_kind": np.array(ARCHIVE_KIND),
        "map_revision": np.int64(map_state.revision),
        "scale": np.float64(map_state.scale),
        "landmark_ids": landmarks.ids,
        "landmark_means": landmarks.means,
        "landmark_covariances": landmarks.covariances,
        "landmark_support": landmarks.support,
        "voxel_size": np.float64(voxels.resolution),
        "voxel_indices": voxels.indices(),
        "voxel_distance": voxels.distance,
        "voxel_weight": voxels.weight,
        "voxel_log_odds": voxels.log_odds,
        "voxel_seen": voxels.seen,
        "voxel_hits": voxels.hits,
        "voxel_intensity": voxels.intensity,
        "keyframe_ids": np.asarray(map_state.keyframe_ids, np.int64),
        "keyframe_rotations": np.array([p.R for p in poses]).reshape(-1, 3, 3),
        "keyframe_translations": np.array([p.t for p in poses]).reshape(-1, 3),
        "keyframe_segments": np.asarray(map_state.keyframe_segments, np.int64),
        "history_frame_ids": history.frame_ids,
        "history_timestamps_s": history.timestamps_s,
        "history_statuses": np.array(history.statuses, dtype=np.str_),
        "history_reasons": np.array(history.reasons, dtype=np.str_),
        "history_centres": history.centres,
        "history_wall_time_s": history.wall_time_s,
        "history_keyframe": history.keyframe,
        "history_diagnostic_names": np.array(history.diagnostic_names, dtype=np.str_),
        "history_diagnostics": history.diagnostics,
        "metadata_json": np.array(json.dumps(metadata or {}, sort_keys=True)),
    }
    temporary = destination.with_name(destination.name + ".tmp")
    try:
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **payload)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def archive_path(path: str | Path) -> Path:
    """The archive of a run: ``path`` itself, or ``map.npz`` in it when it is a run directory."""
    given = Path(path)
    return given / "map.npz" if given.is_dir() else given


def load_result(path: str | Path) -> ResultArchive:
    """Load and validate an archive without pickle."""
    with np.load(Path(path), allow_pickle=False) as data:

        def get(name: str, dtype: npt.DTypeLike | None = None) -> Any:
            if name not in data.files:
                raise ValueError(f"archive is missing required array {name!r}")
            value = data[name]
            return np.asarray(value, dtype=dtype) if dtype is not None else value

        version = int(get("format_version").item())
        if version != FORMAT_VERSION:
            raise ValueError(
                f"archive format {version} not supported (expected {FORMAT_VERSION}); "
                "regenerate the map with `sightline map` or `sightline demo`"
            )
        if str(get("archive_kind").item()) != ARCHIVE_KIND:
            raise ValueError("unsupported archive kind")
        statuses = tuple(str(v) for v in get("history_statuses").reshape(-1))
        if any(s not in {m.value for m in Status} for s in statuses):
            raise ValueError("unknown status in history")
        history = StepHistory(
            frame_ids=get("history_frame_ids", np.int64),
            timestamps_s=get("history_timestamps_s", np.float64),
            statuses=statuses,
            reasons=tuple(str(v) for v in get("history_reasons").reshape(-1)),
            centres=get("history_centres", np.float64),
            wall_time_s=get("history_wall_time_s", np.float64),
            keyframe=get("history_keyframe", np.bool_),
            diagnostic_names=tuple(str(v) for v in get("history_diagnostic_names").reshape(-1)),
            diagnostics=get("history_diagnostics", np.float64),
        )
        ids = get("landmark_ids", np.int64).reshape(-1)
        n_vox = get("voxel_log_odds").size
        result = ResultArchive(
            map_revision=int(get("map_revision").item()),
            scale=float(get("scale").item()),
            landmark_ids=_frozen(ids, np.int64),
            landmark_means=_frozen(
                get("landmark_means", np.float64).reshape(ids.size, 3), np.float64
            ),
            landmark_covariances=_frozen(
                get("landmark_covariances", np.float64).reshape(ids.size, 3, 3), np.float64
            ),
            landmark_support=_frozen(get("landmark_support", np.int64).reshape(ids.size), np.int64),
            voxel_size=float(get("voxel_size").item()),
            voxel_indices=_frozen(get("voxel_indices", np.int64).reshape(n_vox, 3), np.int64),
            voxel_distance=_frozen(get("voxel_distance", np.float32).reshape(n_vox), np.float32),
            voxel_weight=_frozen(get("voxel_weight", np.float32).reshape(n_vox), np.float32),
            voxel_log_odds=_frozen(get("voxel_log_odds", np.float32).reshape(n_vox), np.float32),
            voxel_seen=_frozen(get("voxel_seen", np.uint32).reshape(n_vox), np.uint32),
            voxel_hits=_frozen(get("voxel_hits", np.uint32).reshape(n_vox), np.uint32),
            voxel_intensity=_frozen(get("voxel_intensity", np.float32).reshape(n_vox), np.float32),
            keyframe_ids=_frozen(get("keyframe_ids", np.int64).reshape(-1), np.int64),
            keyframe_rotations=_frozen(
                get("keyframe_rotations", np.float64).reshape(-1, 3, 3), np.float64
            ),
            keyframe_translations=_frozen(
                get("keyframe_translations", np.float64).reshape(-1, 3), np.float64
            ),
            keyframe_segments=_frozen(get("keyframe_segments", np.int64).reshape(-1), np.int64),
            history=history,
            metadata=json.loads(str(get("metadata_json").item())),
        )
    k = result.keyframe_ids.size
    if result.keyframe_rotations.shape != (k, 3, 3) or result.keyframe_segments.shape != (k,):
        raise ValueError("keyframe arrays do not match")
    return result


__all__ = [
    "ARCHIVE_KIND",
    "FORMAT_VERSION",
    "ResultArchive",
    "StepHistory",
    "archive_path",
    "load_result",
    "save_result",
]
