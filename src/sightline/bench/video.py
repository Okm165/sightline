"""PyAV video adapter and the ``sightline map`` command.

Codec, presentation timestamps, calibration loading and undistortion live here;
the estimator only receives :class:`~sightline.frames.Frame` values.  Frames are
processed at the decoded resolution: K describes the decoded image.  If the
calibration carries lens distortion, every frame is remapped once (precomputed
maps, bilinear) to the same K; otherwise the decoded pixels are used untouched.

A calibration JSON holds ``width, height, fx, fy, cx, cy`` and optionally
``distortion`` (OpenCV order k1, k2, p1, p2, k3).  Without a file, a pinhole with
an assumed horizontal field of view is used and written next to the output;
that is an assumption, not a measurement: measure the camera (a checkerboard or ChArUco
video in the same mode, ``cv2.calibrateCamera``) or take COLMAP's refined intrinsics.
"""

from __future__ import annotations

import argparse
import inspect
import json
import pickle
import sys
import time
import tomllib
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np
import numpy.typing as npt

from ..camera import Camera
from ..frames import Config, Frame, MapState, Snapshot
from ..pipeline import Estimator
from ..rigid import LOCAL_FRAME_ID, Rigid
from .archive import StepHistory, save_result
from .review import ReviewWriter

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class Calibration:
    camera: Camera
    distortion: FloatArray  # OpenCV coefficients; empty or all-zero means none
    assumed: bool


def load_calibration(path: str | Path, width: int, height: int) -> Calibration:
    """Load a calibration JSON for a decoded size; mismatched sizes are an error."""
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(
            f"calibration file not found: {source} "
            "(calibrate the camera with a ChArUco video or COLMAP)"
        )
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"calibration JSON is invalid: {error}") from error
    missing = [k for k in ("fx", "fy", "cx", "cy") if k not in data]
    if missing:
        raise ValueError(f"calibration is missing {', '.join(missing)}")
    stored = (data.get("width"), data.get("height"))
    if None not in stored and (int(stored[0]), int(stored[1])) != (width, height):
        raise ValueError(
            f"calibration is for {stored[0]}x{stored[1]} but the video decodes to {width}x{height}"
        )
    distortion = np.asarray(data.get("distortion", []), np.float64).reshape(-1)
    if distortion.size not in (0, 4, 5, 8, 12, 14) or not np.all(np.isfinite(distortion)):
        raise ValueError("distortion must be a finite OpenCV coefficient vector")
    camera = Camera(
        fx=float(data["fx"]),
        fy=float(data["fy"]),
        cx=float(data["cx"]),
        cy=float(data["cy"]),
        width=width,
        height=height,
        calibration_id=str(data.get("calibration_id", source.stem)),
    )
    return Calibration(camera, distortion, assumed=False)


def assumed_calibration(width: int, height: int, hfov_deg: float) -> Calibration:
    """Centred pinhole with an assumed horizontal field of view (an assumption)."""
    if not 10.0 <= hfov_deg <= 170.0:
        raise ValueError("hfov_deg must lie in [10, 170]")
    f = (width / 2.0) / float(np.tan(np.radians(hfov_deg) / 2.0))
    camera = Camera(
        fx=f,
        fy=f,
        cx=(width - 1) / 2.0,
        cy=(height - 1) / 2.0,
        width=width,
        height=height,
        calibration_id=f"assumed-hfov{hfov_deg:g}",
    )
    return Calibration(camera, np.zeros(0), assumed=True)


def write_calibration(path: str | Path, calibration: Calibration) -> Path:
    c = calibration.camera
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "calibration_id": c.calibration_id,
        "model": "pinhole",
        "width": c.width,
        "height": c.height,
        "fx": c.fx,
        "fy": c.fy,
        "cx": c.cx,
        "cy": c.cy,
        "distortion": calibration.distortion.tolist(),
        "assumed": calibration.assumed,
    }
    destination.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return destination


def probe_video(path: str | Path) -> tuple[int, int]:
    """Decoded width and height of the first video stream."""
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError(f"no video stream in {path}")
        context = container.streams.video[0].codec_context
        if context.width <= 0 or context.height <= 0:
            raise ValueError("video stream reports invalid dimensions")
        return int(context.width), int(context.height)


def probe_rotation(path: str | Path) -> int:
    """Clockwise quarter turns that display the stream upright (its display matrix).

    Frames are decoded and estimated in sensor orientation, where the calibration holds;
    a phone held in portrait stores a rotated image and says so in the container.
    """
    with av.open(str(path)) as container:
        frame = next(container.decode(container.streams.video[0]), None)
    degrees_counterclockwise = float(getattr(frame, "rotation", 0) or 0)
    return round(-degrees_counterclockwise / 90.0) % 4


def iter_frames(
    path: str | Path, calibration: Calibration, max_frames: int | None = None
) -> Iterator[tuple[int, float, npt.NDArray[np.uint8], npt.NDArray[np.uint8]]]:
    """Yield ``(index, PTS seconds, grey image, RGB image)`` of rectified frames."""
    camera = calibration.camera
    maps = None
    if calibration.distortion.size and np.any(np.abs(calibration.distortion) > 1e-9):
        maps = cv2.initUndistortRectifyMap(
            camera.K,
            calibration.distortion,
            None,
            camera.K,
            (camera.width, camera.height),
            cv2.CV_32FC1,
        )
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError(f"no video stream in {path}")
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        previous = -np.inf
        count = 0
        for decoded in container.decode(stream):
            if max_frames is not None and count >= max_frames:
                break
            if decoded.pts is None:
                raise ValueError("decoded frame has no presentation timestamp")
            timestamp = float(decoded.pts * decoded.time_base)
            if not timestamp > previous:
                raise ValueError(
                    f"presentation timestamps not increasing: {timestamp} after {previous}"
                )
            previous = timestamp
            rgb: npt.NDArray[np.uint8] = np.asarray(decoded.to_ndarray(format="rgb24"), np.uint8)
            if rgb.shape[:2] != camera.image_shape:
                raise ValueError(
                    f"decoded frame {rgb.shape[:2]} does not match calibration {camera.image_shape}"
                )
            if maps is not None:
                rgb = np.asarray(cv2.remap(rgb, maps[0], maps[1], cv2.INTER_LINEAR), np.uint8)
            grey = np.asarray(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), np.uint8)
            yield count, timestamp, grey, rgb
            count += 1
        if count == 0:
            raise ValueError(f"video contains no decodable frames: {path}")


def encode_video(
    path: str | Path, frames: Iterable[npt.NDArray[np.uint8]], *, fps: float = 30.0, crf: int = 18
) -> Path:
    """Encode grey uint8 frames into an H.264 MP4."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    container: Any = av.open(str(destination), mode="w")
    try:
        stream = container.add_stream("libx264", rate=round(fps))
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": str(int(crf)), "preset": "veryfast"}
        wrote = 0
        for image in frames:
            for packet in stream.encode(
                av.VideoFrame.from_ndarray(image, format="gray").reformat(format="yuv420p")
            ):
                container.mux(packet)
            wrote += 1
        if wrote == 0:
            raise ValueError("cannot encode an empty frame sequence")
        for packet in stream.encode():
            container.mux(packet)
    finally:
        container.close()
    return destination


@dataclass(slots=True)
class OnlinePass:
    """A run once its last frame is estimated, before any offline stage.

    The online pass is deterministic, so the offline stages - global refinement, the final
    path, the archive - can be re-run from this state alone: ``process_video(dump=...)``
    pickles it and :func:`finish` completes it (``load_online`` reads it back; a pickle
    executes code on load, so only read files this tool wrote).  Slots dataclasses are
    restored by field position, so a dump is only valid for code whose dataclass fields
    are unchanged - except ``Config``, which a reader rebuilds by name from ``metadata``.
    """

    estimator: Estimator
    rows: list[tuple[Snapshot, float]]  # per frame: snapshot (shell map) and step seconds
    snapshot: Snapshot  # the last frame's, carrying the full map
    metadata: dict[str, Any]  # archive metadata of the run
    decode_s: float
    estimate_s: float


class _Removed:
    """Stand-in for a class deleted since a dump was written: its objects load inert."""

    def __setstate__(self, state: object) -> None:
        pass


class _DumpUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        try:
            return super().find_class(module, name)
        except AttributeError:
            return _Removed


def load_online(path: str | Path) -> OnlinePass:
    with Path(path).open("rb") as stream:
        state = _DumpUnpickler(stream).load()
    if not isinstance(state, OnlinePass):
        raise ValueError(f"{path} does not hold an OnlinePass")
    return state


def process_video(
    video: str | Path,
    output: str | Path,
    *,
    camera_path: str | Path | None = None,
    hfov_deg: float = 90.0,
    config: Config | None = None,
    max_frames: int | None = None,
    review: str | Path | None = None,
    scale: float = 1.0,
    dump: str | Path | None = None,
) -> dict[str, Any]:
    """Decode, estimate frame by frame, save the last completed map and a JSON log.

    ``scale`` resizes every rectified frame (area averaging) before estimation and
    carries the intrinsics with it (``Camera.rescaled``: ``u' = (u + 1/2) s - 1/2``),
    so pixels and ``K`` always describe the processed image.  1.0 processes the
    decoded size.  ``dump`` pickles the :class:`OnlinePass` before the offline stages.
    """
    width, height = probe_video(video)
    calibration = (
        load_calibration(camera_path, width, height)
        if camera_path
        else assumed_calibration(width, height, hfov_deg)
    )
    output = Path(output)
    if not (np.isfinite(scale) and 0.0 < scale <= 1.0):
        raise ValueError("scale must be in (0, 1]")
    # Every file is written after the last frame: a folder that is missing then would cost
    # the whole run, so they exist before the first one.
    for target in (output, *((Path(dump),) if dump is not None else ())):
        target.parent.mkdir(parents=True, exist_ok=True)
    if calibration.assumed:
        write_calibration(output.with_suffix(".camera.json"), calibration)
    camera = calibration.camera if scale == 1.0 else calibration.camera.rescaled(scale, scale)
    size = (camera.width, camera.height)
    config = config or Config()
    estimator = Estimator(config)
    # The run log states what produced it: processed size, calibration and every config
    # value away from its default.  Two runs can then be compared without guessing.
    changed = {
        field.name: getattr(config, field.name)
        for field in fields(config)
        if getattr(config, field.name) != getattr(Config(), field.name)
    }
    print(
        f"processing {video} at {size[0]}x{size[1]} (scale {scale}), "
        f"calibration {'assumed' if calibration.assumed else camera_path}: "
        f"{json.dumps(changed, default=str) if changed else 'all defaults'}",
        flush=True,
    )
    quarter_turns = probe_rotation(video)
    writer = (
        ReviewWriter(review, camera=camera, quarter_turns=quarter_turns)
        if review is not None
        else None
    )
    rows: list[tuple[Snapshot, float]] = []
    # One shell map state per revision, reused by every frame of that revision.  The
    # history needs only the revision number, and keeping the frames' real MapStates kept
    # one full occupancy grid per revision alive (30 GB over a full run).
    shells: dict[int, MapState] = {}
    decode_s = estimate_s = review_s = 0.0
    started = time.perf_counter()
    snapshot: Snapshot | None = None
    for index, timestamp, grey, rgb in iter_frames(video, calibration, max_frames):
        if scale != 1.0:
            grey = np.asarray(cv2.resize(grey, size, interpolation=cv2.INTER_AREA), np.uint8)
            rgb = np.asarray(cv2.resize(rgb, size, interpolation=cv2.INTER_AREA), np.uint8)
        decode_s += time.perf_counter() - started
        frame = Frame(frame_id=index, timestamp_s=timestamp, image=grey, camera=camera)
        t0 = time.perf_counter()
        snapshot = estimator.step(frame)
        step_s = time.perf_counter() - t0
        estimate_s += step_s
        shell = shells.get(snapshot.map.revision)
        if shell is None:
            shell = MapState.shell(snapshot.map.revision)
            shells[snapshot.map.revision] = shell
        rows.append((replace(snapshot, map=shell), step_s))
        if writer is not None:
            t1 = time.perf_counter()
            writer.frame(snapshot, rgb, step_s)
            review_s += time.perf_counter() - t1
        print(
            f"{index:5d} {snapshot.status.value:12s} rev {snapshot.map.revision:4d} "
            f"{step_s:6.2f}s  {snapshot.reason}",
            flush=True,
        )
        started = time.perf_counter()
    if snapshot is None:
        raise RuntimeError(
            f"no frames decoded from {video} within the requested range; nothing to map"
        )
    metadata = {
        "source_video": str(video),
        "decoded_size": [width, height],
        "processed_size": [camera.width, camera.height],
        "scale": scale,
        "display_quarter_turns": quarter_turns,
        "K": camera.K.tolist(),
        "distortion": calibration.distortion.tolist(),
        "calibration_assumed": calibration.assumed,
        "hfov_deg_assumed": hfov_deg if calibration.assumed else None,
        "config": {
            name: getattr(estimator.config, name) for name in estimator.config.__dataclass_fields__
        },
        "state_kind": "final_map_inspection",
    }
    state = OnlinePass(estimator, rows, snapshot, metadata, decode_s, estimate_s)
    if dump is not None:
        Path(dump).write_bytes(pickle.dumps(state, protocol=pickle.HIGHEST_PROTOCOL))
    return finish(state, output, writer, review_s)


def finish(
    state: OnlinePass,
    output: str | Path,
    writer: ReviewWriter | None = None,
    review_s: float = 0.0,
) -> dict[str, Any]:
    """The offline stages: global refinement, the final path, the archive and its log."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    estimator, rows, snapshot = state.estimator, list(state.rows), state.snapshot
    refine_diag: dict[str, float] = {}
    if estimator.config.global_refinement:
        t0 = time.perf_counter()
        refined = estimator.global_refine(refine_diag)
        global_s = time.perf_counter() - t0
        if refined.revision != snapshot.map.revision:
            snapshot = replace(snapshot, map=refined)
            rows[-1] = (snapshot, rows[-1][1])
            print(f"global refinement: revision {refined.revision} in {global_s:.1f}s", flush=True)
        refine_diag["global_refinement_seconds"] = global_s
    # The path is a function of the map's final state: every frame was measured against a
    # keyframe whose pose the adjustments have since corrected, so the pose the estimator
    # returned at the time is stale by exactly that correction.  Measured on a test recording, 15
    # of 15 largest trajectory steps were at keyframes and equalled the keyframe's own
    # adjustment - the recording stepped where the map did not.  Compose each frame's
    # measured relative pose with its keyframe's final pose instead.
    derived = estimator.final_path()
    if derived:
        rows = [
            (
                replace(
                    snapshot,
                    pose=derived[snapshot.frame_id],
                )
                if snapshot.pose is not None
                and not snapshot.provisional
                and snapshot.frame_id in derived
                else snapshot,
                step_s,
            )
            for snapshot, step_s in rows
        ]
        if writer is not None:
            writer.rewrite_centres(
                {frame_id: pose.origin_in_target() for frame_id, pose in derived.items()},
                flag="path_derived",
            )
    # An unobserved stretch has one supported path: the one through its measured
    # endpoints.  Reconcile the provisional frames once the gap has closed.
    rows, interpolated = continuous_path(rows)
    if interpolated and writer is not None:
        writer.rewrite_centres(interpolated)
    history = StepHistory.from_snapshots(rows)
    save_result(output, snapshot.map, history, metadata=state.metadata)
    summary = summarize(history, snapshot, state.decode_s, state.estimate_s)
    summary["global_refinement"] = refine_diag
    summary.update(
        {
            "output": str(output),
            "decoded_size": state.metadata["decoded_size"],
            "review_seconds": review_s,
        }
    )
    if writer is not None:
        summary["review"] = writer.finish(history, snapshot.map)
    output.with_suffix(".log.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def continuous_path(
    rows: list[tuple[Snapshot, float]],
) -> tuple[list[tuple[Snapshot, float]], dict[int, FloatArray]]:
    """Give an unobserved stretch of the recording the one path it can support.

    A provisional pose is the motion model's mean where no observation located the
    camera.  Freezing it (the old clamp) left the recorded path discontinuous by exactly
    the distance the camera travelled - on a test recording that was a single 19.6 unit step at
    the end of the 780 frame blind stretch, the visible cut in the recording - and
    extrapolating it left the path ending somewhere the map disagreed with.

    Both measured endpoints of the stretch are known once it closes, and so are the
    velocities on either side.  The maximum-entropy statement between two known states is
    the cubic Hermite interpolant with the measured end tangents: it reproduces both
    endpoints, both end velocities and the total displacement, and invents no acceleration
    beyond what the cubic requires.  The frames stay provisional (the estimator committed
    no landmark and no keyframe there) and are marked ``path_interpolated``; no pose is
    claimed as measured.

    Returns the rows with corrected poses and the corrected centres by frame id.
    """
    count = len(rows)
    if count == 0:
        return rows, {}
    centres: list[FloatArray | None] = [
        None if snapshot.pose is None else snapshot.pose.origin_in_target() for snapshot, _ in rows
    ]
    measured = np.array(
        [
            snapshot.accepted and not snapshot.provisional and centre is not None
            for (snapshot, _), centre in zip(rows, centres, strict=True)
        ],
        bool,
    )

    def tangent(index: int, fallback: FloatArray) -> FloatArray:
        """Per-frame velocity at a measured index, from a measured neighbour."""
        here = centres[index]
        for other in (index - 1, index + 1):
            if here is not None and 0 <= other < count and measured[other]:
                there = centres[other]
                if there is not None:
                    return (here - there) / float(index - other)
        return fallback

    corrected: dict[int, FloatArray] = {}
    index = 0
    while index < count:
        if not (rows[index][0].provisional and centres[index] is not None):
            index += 1
            continue
        start = index
        while index < count and rows[index][0].provisional and centres[index] is not None:
            index += 1
        stop = index
        span = float(stop - start)
        left = centres[start - 1] if start > 0 and measured[start - 1] else None
        right = centres[stop] if stop < count and measured[stop] else None
        if left is None and right is None:
            continue
        if left is not None and right is not None:
            fallback = (right - left) / (span + 1.0)
            first = tangent(start - 1, fallback)
            last = tangent(stop, fallback)
            for k in range(int(span)):
                s = float(k + 1) / (span + 1.0)
                s2, s3 = s * s, s * s * s
                centre = (
                    (2.0 * s3 - 3.0 * s2 + 1.0) * left
                    + (s3 - 2.0 * s2 + s) * first
                    + (-2.0 * s3 + 3.0 * s2) * right
                    + (s3 - s2) * last
                )
                corrected[int(rows[start + k][0].frame_id)] = centre
        elif left is not None:
            first = tangent(start - 1, np.zeros(3))
            for k in range(int(span)):
                corrected[int(rows[start + k][0].frame_id)] = left + first * float(k + 1)
        else:
            assert right is not None
            last = tangent(stop, np.zeros(3))
            for k in range(int(span)):
                corrected[int(rows[start + k][0].frame_id)] = right - last * (span - k)

    out = list(rows)
    if corrected:
        by_frame = {int(snapshot.frame_id): position for position, (snapshot, _) in enumerate(rows)}
        for frame_id, centre in corrected.items():
            position = by_frame[frame_id]
            snapshot, seconds = rows[position]
            assert snapshot.pose is not None
            rotation = snapshot.pose.R
            pose = Rigid.from_rotation_translation(
                rotation=rotation,
                translation=-rotation @ centre,
                source=LOCAL_FRAME_ID,
                target=snapshot.frame_id,
            )
            diagnostics = (*snapshot.diagnostics, ("path_interpolated", 1.0))
            out[position] = (replace(snapshot, pose=pose, diagnostics=diagnostics), seconds)
    return out, corrected


def summarize(
    history: StepHistory, last: Snapshot, decode_s: float, estimate_s: float
) -> dict[str, Any]:
    accepted = history.accepted
    revision = history.keyframe
    times = history.wall_time_s
    first = int(history.frame_ids[accepted][0]) if accepted.any() else None

    def pct(values: FloatArray) -> dict[str, float] | None:
        return (
            {
                "p50": float(np.percentile(values, 50)),
                "p95": float(np.percentile(values, 95)),
                "max": float(values.max()),
            }
            if values.size
            else None
        )

    voxels = last.map.occupancy
    probability = voxels.probabilities()
    return {
        "input_frames": int(history.frame_ids.size),
        "accepted_frames": int(accepted.sum()),
        "accepted_fraction": float(accepted.mean()) if accepted.size else 0.0,
        "first_accepted_frame": first,
        "map_revisions": int(last.map.revision),
        "keyframes": len(last.map.keyframe_ids),
        "segments": int(max(last.map.keyframe_segments, default=-1)) + 1,
        "landmarks": last.map.landmarks.count,
        "observed_cells": voxels.observed_count,
        "occupied_cells_p_gt_0.5": int(np.count_nonzero(probability > 0.5)),
        "free_cells_p_lt_0.5": int(np.count_nonzero(probability < 0.5)),
        "voxel_size_map_units": voxels.resolution,
        "decode_seconds": decode_s,
        "estimator_seconds": estimate_s,
        "ordinary_step_seconds": pct(times[~revision]),
        "revision_step_seconds": pct(times[revision]),
        "status_counts": {
            s: int(sum(1 for v in history.statuses if v == s))
            for s in sorted(set(history.statuses))
        },
    }


def settings_toml() -> str:
    """Every setting with its default, as a TOML file, each under its comment in ``Config``."""
    lines = ["# Sightline settings: every field of sightline.frames.Config with its default.", ""]
    comment: list[str] = []
    defaults = Config()
    for raw in inspect.getsource(Config).splitlines():
        text = raw.strip()
        if text.startswith("#"):
            comment.append(text)
            continue
        name = text.split(":", 1)[0]
        if name in defaults.__dataclass_fields__ and text.startswith(f"{name}:"):
            value = getattr(defaults, name)
            shown = str(value).lower() if isinstance(value, bool) else repr(value)
            lines += [*comment, f"{name} = {shown}", ""]
        comment = [] if text else comment
    return "\n".join(lines)


def load_settings(path: Path | None, assignments: Iterable[str]) -> Config:
    """The defaults, then a TOML file of settings, then ``NAME=VALUE`` assignments."""
    values: dict[str, Any] = {}
    if path is not None:
        with path.open("rb") as stream:
            values.update(tomllib.load(stream))
    for assignment in assignments:
        name, sep, value = assignment.partition("=")
        if not sep:
            raise ValueError(f"--set takes NAME=VALUE, not {assignment!r}")
        values[name.strip()] = value
    return Config().updated(values)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="sightline map",
        description="Map a recorded video with the frame estimator and save an archive.",
        epilog="Settings: `sightline settings > settings.toml` writes every one with "
        "its default and its meaning; pass the edited file with --config, or single values "
        "with --set NAME=VALUE.",
    )
    parser.add_argument("video", type=Path, nargs="?", help="the video to map")
    parser.add_argument(
        "--run", type=Path, help="run directory: map.npz, review/ and the log go there"
    )
    parser.add_argument("--output", type=Path, help="result NPZ archive (instead of --run)")
    parser.add_argument(
        "--camera", type=Path, default=None, help="calibration JSON for the decoded size"
    )
    parser.add_argument(
        "--hfov-deg",
        type=float,
        default=90.0,
        help="field of view assumed when there is no --camera (a guess: calibrate instead)",
    )
    parser.add_argument("--config", type=Path, default=None, help="TOML file of settings")
    parser.add_argument(
        "--set",
        dest="assignments",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="one setting (repeatable; after --config)",
    )
    parser.add_argument(
        "--show-config", action="store_true", help="print every setting as TOML and exit"
    )
    parser.add_argument(
        "--max-frames", type=int, default=None, help="stop early; the last map is still saved"
    )
    parser.add_argument(
        "--review", type=Path, default=None, help="review directory (with --run: RUN/review)"
    )
    parser.add_argument(
        "--dump",
        type=Path,
        default=None,
        help="save the online pass (for `sightline passes` and `sightline live-view`)",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="resize frames before estimation (0.5 = half size); intrinsics follow",
    )
    args = parser.parse_args(argv)
    if args.show_config:
        print(settings_toml())
        return 0
    if args.run is not None:
        args.output = args.output or args.run / "map.npz"
        args.review = args.review or args.run / "review"
    if args.video is None or args.output is None:
        parser.error("a video and --run (or --output) are required")
    try:
        summary = process_video(
            args.video,
            args.output,
            camera_path=args.camera,
            hfov_deg=args.hfov_deg,
            config=load_settings(args.config, args.assignments),
            max_frames=args.max_frames,
            review=args.review,
            scale=args.scale,
            dump=args.dump,
        )
    except (OSError, ValueError, RuntimeError, tomllib.TOMLDecodeError) as error:
        print(f"sightline map: {error}", file=sys.stderr)
        return 2
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
