"""The pipeline: a video in, a run directory out.

1. **Features** - every frame's SIFT keypoints, extracted in parallel (a frame's features
   depend on nothing but the frame).
2. **Tracking** - :class:`sightline.track.Tracker`: per frame a prior, an association and a
   posterior pose; per keyframe new landmarks and the window's joint estimate.  Each frame's
   line in ``log.jsonl`` carries both the prior and the posterior pose.
3. **Everything given everything** - a sweep of window adjustments, the loop links between
   keyframes that see the same place and the Sim(3) pose graph over them, the sweep again,
   the smoothed path of every frame.
4. **Outputs** - ``trajectory.tum``, ``keyframes.tum``, ``landmarks.ply``, the dense surface
   fused at the final poses (``surface.ply``), ``run.json``.
5. **Judgement** - :mod:`sightline.verify` scores the trajectory against the video itself,
   and :mod:`sightline.health` turns the log and that score into ``health.txt``.
"""

from __future__ import annotations

import contextlib
import json
import multiprocessing
import sys
import threading
import time
import traceback
from collections.abc import Callable, Generator, Iterator
from pathlib import Path
from typing import Any, TextIO

import numpy as np
import numpy.typing as npt

from . import track, video
from .camera import Camera
from .config import Settings
from .map import Map, smooth_path
from .rigid import Rigid

FloatArray = npt.NDArray[np.float64]


def quaternion(rotation: FloatArray) -> list[float]:
    """Unit quaternion (x, y, z, w) of a rotation matrix (Shepperd's method)."""
    m = rotation
    trace = float(np.trace(m))
    if trace > 0.0:
        s = 2.0 * np.sqrt(trace + 1.0)
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        q = [0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        q = [(m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    else:
        s = 2.0 * np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        q = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s]
    return [float(v) for v in q]


class Log:
    """The append-only log (``log.jsonl``): one line per frame, and one per stage and note."""

    def __init__(self, path: Path) -> None:
        self.stream: TextIO = path.open("a", encoding="utf-8", buffering=1)

    def write(self, record: dict[str, Any]) -> None:
        self.stream.write(json.dumps(record, separators=(",", ":")) + "\n")

    def close(self) -> None:
        self.stream.close()


def write_tum(path: Path, rows: list[tuple[float, Rigid]]) -> int:
    """Write TUM poses; a non-finite pose is not a pose, so it is dropped and counted."""
    dropped = 0
    with path.open("w", encoding="utf-8") as out:
        out.write("# timestamp tx ty tz qx qy qz qw (camera centre and camera-to-map rotation)\n")
        for timestamp, pose in rows:
            c = pose.origin_in_target()
            q = quaternion(pose.R.T)
            if not np.all(np.isfinite([timestamp, *c, *q])):
                dropped += 1
                continue
            out.write(
                f"{timestamp:.6f} {c[0]:.12g} {c[1]:.12g} {c[2]:.12g} "
                f"{q[0]:.10g} {q[1]:.10g} {q[2]:.10g} {q[3]:.10g}\n"
            )
    return dropped


def write_landmarks(path: Path, the_map: Map, max_relative_sigma: float) -> tuple[int, int]:
    """The sparse map as a PLY: ``(written, left out)``.

    A landmark is written when its position is finite, its largest position sigma is within
    ``max_relative_sigma`` of its distance to the nearest keyframe of its segment, and a third
    keyframe saw it.  A landmark from two views only is a hypothesis: its depth rests on one
    match, and in the replays such points hung in the air in front of the walls (half to
    two-thirds of all landmarks, a third of all never found again where later keyframes
    looked).  The working map keeps them, where their covariance weighs them (removing them
    there cost the loop stage its links); the written map is what was confirmed.
    """
    from scipy.spatial import cKDTree

    lm = the_map.landmarks
    if len(lm) == 0:
        return 0, 0
    sigma = np.sqrt(np.clip(np.linalg.eigvalsh(lm.covariances)[:, -1], 0, None))
    placed = np.empty_like(lm.means)
    located = np.zeros(len(lm), bool)
    for segment in np.unique(lm.segment):
        mine = lm.segment == segment
        placed[mine] = the_map.placed_points(lm.means[mine], int(segment))
        centres = np.asarray(
            [kf.pose.origin_in_target() for kf in the_map.keyframes if kf.segment == segment]
        )
        if len(centres):
            reach, _ = cKDTree(centres).query(lm.means[mine])
            located[mine] = sigma[mine] <= max_relative_sigma * reach
        sigma[mine] *= float(the_map.placements[int(segment)][0])  # the output frame's unit
    views = np.zeros(len(lm), np.int64)
    for kf in the_map.keyframes:
        rows = lm.rows(kf.ids[kf.inlier], kf.segment)
        views[rows[rows >= 0]] += 1
    keep = located & (views >= 3) & np.all(np.isfinite(placed), axis=1) & np.isfinite(sigma)
    record = np.empty(
        int(np.count_nonzero(keep)),
        [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("segment", "<i4"), ("sigma", "<f4")],
    )
    record["x"], record["y"], record["z"] = placed[keep].T.astype(np.float32)
    record["segment"] = lm.segment[keep].astype(np.int32)
    record["sigma"] = sigma[keep].astype(np.float32)
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(record)}\nproperty float x\nproperty float y\nproperty float z\n"
        "property int segment\nproperty float sigma\nend_header\n"
    )
    with path.open("wb") as out:
        out.write(header.encode())
        out.write(record.tobytes())
    return len(record), int(np.count_nonzero(~keep))


# ------------------------------------------------------------------ features
def _extract(
    item: tuple[int, float, npt.NDArray[np.uint8], int],
) -> tuple[int, float, Any, npt.NDArray[np.uint8]]:
    """A frame's features, and its image at the depth model's size (for a keyframe)."""
    from .depth import reduced

    index, timestamp, image, count = item
    return index, timestamp, track.extract(image, count), reduced(image)


def _single_thread() -> None:
    import cv2

    cv2.setNumThreads(1)


def features(
    info: video.VideoInfo, settings: Settings, calib: video.Calibration, pool: Any, ahead: int
) -> Generator[tuple[int, float, track.Features, npt.NDArray[np.uint8]]]:
    """``(index, timestamp, features, reduced image)`` of every frame, in order, extracted
    ``ahead`` at a time.

    Closing the generator early ends the decoding too: the pool feeds one sequence at a
    time, so a reader left waiting for room would block every later one (a run that measured
    its field of view on the first frames then never read a frame).
    """
    gate = threading.Semaphore(ahead)
    stopped = threading.Event()
    count = settings.frontend.max_features

    def frames() -> Iterator[tuple[int, float, npt.NDArray[np.uint8], int]]:
        for index, timestamp, image in video.frames(info, settings.video, calib):
            gate.acquire()
            if stopped.is_set():
                return
            yield index, timestamp, image, count

    try:
        for item in pool.imap(_extract, frames(), chunksize=1):
            gate.release()
            yield item
    finally:
        stopped.set()
        gate.release()


CALIBRATION_ROUNDS = 6  # fixed-point iterations of the focal length (stops within a degree)


def _calibration_map(
    info: video.VideoInfo, settings: Settings, hfov: float, pool: Any, ahead: int
) -> tuple[track.Tracker, Any, int]:
    """The video's first stretch mapped at ``hfov``: the tracker, its camera, frames read."""
    trial = settings.updated(
        {"video.hfov_deg": hfov, "video.duration_s": settings.video.calibrate_max_s}
    )
    calib = video.calibration(info, trial.video)
    tracker = track.Tracker(trial, calib.camera)
    frames = 0
    with contextlib.closing(features(info, trial, calib, pool, ahead)) as source:
        for index, timestamp, found, _image in source:
            tracker.step(index, timestamp, found)
            frames += 1
            if len(tracker.map.keyframes) >= settings.video.calibrate_keyframes:
                break
            if tracker.map.segment:
                break
    return tracker, calib.camera, frames


def calibrate(
    info: video.VideoInfo, settings: Settings, pool: Any, ahead: int, quiet: bool
) -> tuple[Settings, dict[str, Any]]:
    """Measure the field of view and the lens's radial distortion on the video's first stretch.

    A map built at a wrong focal length is distorted, and the cost profile searched from it
    settles near the guess (apartment video: 75.4 from a 70 deg map, 80.5 from a 77 deg one, and the
    room's height in map units is constant only at about 81).  So the stretch is mapped
    again at each estimate until the estimate stays within a degree - a fixed point - and
    the distortion is searched on the last map.
    """
    from .calibrate import estimate_focal, estimate_lens

    began = time.perf_counter()
    hfov, rounds = video.GUESS_HFOV_DEG, []
    for _ in range(CALIBRATION_ROUNDS):
        tracker, camera, frames = _calibration_map(info, settings, hfov, pool, ahead)
        estimate = estimate_focal(
            tracker.map,
            camera,
            tracker.sigma_px,
            max_keyframes=settings.video.calibrate_keyframes,
            start_hfov=hfov,
        )
        rounds.append(
            {
                "mapped_at": hfov,
                "estimate": estimate.hfov_deg,
                "keyframes": len(tracker.map.keyframes),
            }
        )
        if not estimate.determined:
            break
        moved, hfov = abs(estimate.hfov_deg - hfov), estimate.hfov_deg
        if not quiet:
            print(
                f"  field of view: mapped at {rounds[-1]['mapped_at']:.1f}, measured {hfov:.1f}",
                flush=True,
            )
        if moved < 1.0:
            break
    if estimate.determined and abs(estimate.hfov_deg - rounds[-1]["mapped_at"]) >= 1.0:
        tracker, camera, frames = _calibration_map(info, settings, hfov, pool, ahead)
    focal, lens = estimate_lens(
        tracker.map, camera, tracker.sigma_px, max_keyframes=settings.video.calibrate_keyframes
    )
    if focal.determined:
        hfov = focal.hfov_deg
    k1 = lens.k1 if lens.determined else 0.0
    record = {
        "hfov_deg": hfov,
        "determined": focal.determined,
        "reason": focal.reason,
        "rounds": rounds,
        "profile": focal.profile,
        "distortion_k1": k1,
        "distortion_reason": lens.reason,
        "distortion_profile": lens.profile,
        "frames": frames,
        "keyframes": len(tracker.map.keyframes),
        "seconds": round(time.perf_counter() - began, 1),
    }
    if not quiet:
        state = "measured" if focal.determined else f"assumed ({focal.reason})"
        print(
            f"field of view {hfov:.1f} deg {state}, lens k1 {k1:+.3f} ({lens.reason}) "
            f"in {len(rounds)} round(s), {record['seconds']:.0f} s",
            flush=True,
        )
    return settings.updated({"video.hfov_deg": hfov, "video.distortion_k1": k1}), record


def _match_device(settings: Settings) -> Any:
    """The GPU with the most to give for the descriptor search, or None (the CPU)."""
    from . import device as devices

    gpus = [
        g for g in devices.gpus(devices.excluded(settings.device.exclude)) if g["free"] >= 2 * 2**30
    ]
    if not gpus:
        return None
    import torch

    return torch.device(f"cuda:{max(gpus, key=lambda g: g['score'])['index']}")


# ------------------------------------------------------------------ the run
def run(
    video_path: str | Path, folder: str | Path, settings: Settings, *, quiet: bool = False
) -> dict[str, Any]:
    """Map a video into ``folder``; returns the summary also written to ``run.json``."""
    from . import device as devices

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    devices.limit_threads(settings.device.threads)
    info = video.probe(video_path)
    (folder / "log.jsonl").unlink(missing_ok=True)
    log = Log(folder / "log.jsonl")
    workers = max(2, settings.device.threads)
    match_on = _match_device(settings)
    if match_on is not None:
        track.use_device(match_on)
        log.write({"type": "note", "text": f"descriptors matched on {match_on}"})
    ahead = 4 * workers
    began = time.perf_counter()
    with multiprocessing.get_context("spawn").Pool(workers, initializer=_single_thread) as pool:
        focal = None
        if not settings.video.camera and settings.video.hfov_deg <= 0:
            settings, focal = calibrate(info, settings, pool, ahead, quiet)
            log.write({"type": "calibration", **focal})
        calib = video.calibration(info, settings.video)
        camera = calib.camera
        meta: dict[str, Any] = {
            "video": str(video_path),
            "processed": [camera.width, camera.height],
            "fps": info.fps,
            "frames": info.frames,
            "display_quarter_turns": info.quarter_turns,
            "camera": {
                "fx": camera.fx,
                "fy": camera.fy,
                "cx": camera.cx,
                "cy": camera.cy,
                "distortion": [float(v) for v in calib.distortion],
                "assumed": calib.assumed,
                "source": calib.source,
            },
            "focal_calibration": focal,
            "settings": settings.as_dict(),
            "changed": settings.changed(),
            "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "status": "running",
        }
        (folder / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
        (folder / "settings.toml").write_text(settings.to_toml())
        depth = None
        if settings.frontend.depth_model and match_on is not None:
            from .depth import DepthModel

            depth = DepthModel(settings.frontend.depth_model, match_on, camera, info.quarter_turns)
            log.write({"type": "note", "text": f"depth model on {match_on}"})
        elif settings.frontend.depth_model:
            log.write({"type": "note", "text": "no GPU for the depth model: mapping without depth"})
        tracker = track.Tracker(settings, camera, depth)
        timestamps: dict[int, float] = {}
        posed = keyframes = 0
        shown = time.monotonic()
        for index, timestamp, found, image in features(info, settings, calib, pool, ahead):
            result = tracker.step(index, timestamp, found, image)
            timestamps[index] = timestamp
            posed += result.pose is not None
            keyframes += result.keyframe
            log.write(_record(result, tracker.map))
            if not quiet and time.monotonic() - shown > 5.0:
                shown = time.monotonic()
                rate = len(timestamps) / max(time.perf_counter() - began, 1e-9)
                print(
                    f"[{time.strftime('%H:%M:%S')}] t {timestamp:7.1f} s of {info.duration_s:.0f}"
                    f"  {rate:5.1f} fps  posed {100 * posed / len(timestamps):5.1f} %  "
                    f"keyframes {keyframes}  landmarks {len(tracker.map.landmarks)}  "
                    f"segment {tracker.map.segment}",
                    flush=True,
                )
    count = len(timestamps)
    tracked_s = time.perf_counter() - began
    summary: dict[str, Any] = {
        "frames": count,
        "tracked_share": posed / max(count, 1),
        "keyframes": len(tracker.map.keyframes),
        "segments": tracker.map.segment + 1,
        "landmarks": len(tracker.map.landmarks),
        "sigma_px": tracker.sigma_px,
        "fps": count / max(tracked_s, 1e-9),
        "stopped": "end of video",
    }
    summary.update(_finish(tracker, settings, folder, timestamps, log, camera))
    log.close()
    meta.update(status="done", finished=time.strftime("%Y-%m-%dT%H:%M:%S%z"), summary=summary)
    (folder / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
    if settings.output.verify and summary.get("trajectory_frames", 0) > 0:
        try:  # the one judgement of this run that does not come from its own map
            from . import verify

            checked = verify.verify(folder, video_path)
            summary["verify"] = {k: v for k, v in checked.items() if k != "pairs"}
        except Exception as error:  # the check must never cost the run's outputs
            summary["verify"] = {"error": repr(error)}
            print(f"verify: {error!r}", file=sys.stderr)
    try:
        from . import health

        summary["verdict"] = health.write_report(folder).get("verdict")
    except Exception as error:  # the report must never cost the run's outputs
        print(f"report: {error!r}", file=sys.stderr)
    meta["summary"] = summary
    (folder / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
    return summary


def _record(result: track.FrameResult, the_map: Map) -> dict[str, Any]:
    """A frame's log line: status, the prior (``pc``, ``pq``) and the posterior (``c``, ``q``)
    pose in the output frame, and every metric."""
    record: dict[str, Any] = {
        "f": result.frame_id,
        "t": round(result.timestamp, 4),
        "s": result.status,
        "kf": int(result.keyframe),
        "seg": result.segment,
    }
    if result.status != track.TRACKING:
        record["why"] = result.reason
    for (centre, turn), pose in ((("c", "q"), result.pose), (("pc", "pq"), result.prior)):
        if pose is not None:
            placed = the_map.placed(pose, result.segment)
            record[centre] = [float(f"{v:.12g}") for v in placed.origin_in_target()]
            record[turn] = [float(f"{v:.10g}") for v in quaternion(placed.R.T)]
    record["m"] = {k: float(f"{v:.6g}") for k, v in result.metrics.items() if np.isfinite(v)}
    return record


def _finish(
    tracker: track.Tracker,
    settings: Settings,
    folder: Path,
    timestamps: dict[int, float],
    log: Log,
    camera: Camera,
) -> dict[str, Any]:
    """The offline stages and every output.  A stage that fails is logged with its traceback
    and skipped: the trajectory, keyframes and landmarks are written whatever happens."""
    the_map, ms = tracker.map, settings.mapping
    summary: dict[str, Any] = {"failed_stages": []}

    def stage(name: str, work: Callable[[], None]) -> None:
        began = time.perf_counter()
        try:
            work()
            log.write({"type": "stage", "name": name, "s": round(time.perf_counter() - began, 2)})
        except Exception as error:  # a failed stage must not cost the run's outputs
            summary["failed_stages"].append(name)
            log.write(
                {
                    "type": "error",
                    "stage": name,
                    "error": repr(error),
                    "traceback": traceback.format_exc(),
                }
            )
            print(f"stage {name} failed: {error!r}", file=sys.stderr)

    def refine() -> None:
        reports = the_map.refine(
            camera, tracker.sigma_px, 2 * ms.ba_window, ms.ba_fixed, ms.ba_iterations
        )
        summary["refine"] = {"windows": len(reports), "accepted": sum(r.accepted for r in reports)}

    def close_loops() -> None:
        from . import loops

        report = loops.close(the_map, tracker.descriptors, camera, tracker.sigma_px)
        summary["loops"] = report.summary()
        log.write({"type": "loops", **report.summary(), "pairs": report.links})
        if report.graph.get("applied"):
            refine()  # the graph moved whole neighbourhoods; the windows settle the local geometry

    if len(the_map.keyframes) >= 4:
        if ms.global_ba:
            stage("refine", refine)
        if ms.close_loops:
            stage("loops", close_loops)

    segment_of = {
        frame: the_map.keyframes[index].segment
        for frame, index in zip(the_map.path.frames, the_map.path.keyframe, strict=True)
    }
    path: dict[int, Rigid] = {}
    stage("path", lambda: path.update(the_map.final_path()))

    def smooth() -> None:
        information = {
            f: np.asarray(lam, np.float64)
            for f, lam in zip(the_map.path.frames, the_map.path.information, strict=True)
            if lam is not None
        }
        smoothed, statistics = smooth_path(
            path, information, segment_of, {kf.frame_id for kf in the_map.keyframes}
        )
        path.update(smoothed)
        summary["smoothing"] = statistics

    if ms.smooth_path and path:
        stage("smooth", smooth)
    rows = [
        (timestamps[f], the_map.placed(path[f], segment_of[f]))
        for f in sorted(path)
        if f in timestamps
    ]
    dropped = write_tum(folder / "trajectory.tum", rows)
    dropped += write_tum(
        folder / "keyframes.tum",
        [
            (timestamps.get(kf.frame_id, 0.0), the_map.placed(kf.pose, kf.segment))
            for kf in the_map.keyframes
        ],
    )
    written, left_out = write_landmarks(folder / "landmarks.ply", the_map, ms.insert_relative_sigma)
    sources = dict(the_map.placement_source)
    summary.update(
        trajectory_frames=len(rows),
        poses_dropped=dropped,
        landmarks_written=written,
        landmarks_dropped=left_out,
        placement_sources={str(k): v for k, v in sorted(sources.items())},
        # Segments no link reaches lie where the camera was last posed, at a guessed scale.
        unmeasured_links=sorted(
            int(k) for k, v in sources.items() if v not in ("origin", "measured")
        ),
    )
    if settings.dense.enabled and the_map.keyframes:
        stage("surface", lambda: summary.update(_surface(the_map, settings, folder, log)))
    return summary


def _surface(the_map: Map, settings: Settings, folder: Path, log: Log) -> dict[str, Any]:
    """The dense surface, fused at the final poses on the GPU with the most memory to give."""
    from . import dense, ply
    from . import device as devices

    source = video.find_video(folder)
    if source is None:
        return {"surface_error": "the run's video was not found"}
    choice = settings.dense.device.strip().lower()
    if choice.startswith("cuda"):
        targets = [choice]
    else:
        gpus = devices.gpus(devices.excluded(settings.device.exclude))
        roomy = [g for g in gpus if g["free"] >= settings.dense.min_free_gb * 2**30]
        if not roomy:
            log.write({"type": "note", "text": "no GPU has the memory for the dense surface"})
            return {"surface_error": "no GPU has the memory for the dense surface"}
        targets = [f"cuda:{g['index']}" for g in sorted(roomy, key=lambda g: -g["score"])]
    d = settings.dense
    size = min(d.max_size or 1 << 30, max(settings_size(folder)))
    surface_settings = {
        "max_size": size,
        "sources": d.sources,
        "planes": d.planes,
        "window": d.window,
        "min_consistent": d.min_consistent,
        "voxels_per_depth": d.voxels_per_depth,
        "trunc_voxels": d.trunc_voxels,
        "max_voxels": d.max_voxels,
    }
    # On a shared machine another job can take a GPU's memory while the field is built, and
    # the runtime then aborts the process.  A failed build moves to the next GPU with memory
    # to give.
    built: dict[str, Any] = {}
    target = targets[0]
    for target in targets:
        built = dense.rebuild(the_map, source, settings, surface_settings, target, folder)
        if built.get("files"):
            break
        log.write(
            {
                "type": "note",
                "text": f"dense surface on {target} failed: {built.get('error')}",
                "traceback": built.get("traceback", ""),
            }
        )
    out: dict[str, Any] = {
        "dense_device": target,
        "surface_commits": built.get("commits", 0),
        "surface_skipped": built.get("skipped", []),
    }
    if built.get("error"):
        out["surface_error"] = built["error"]
    names = list(dict.fromkeys(built.get("files", [])))
    if len(names) > 1 or (names and names[0] != "surface.ply"):
        # One field per segment, each already in the output frame: the map is their union.
        whole = ply.union([ply.read_ply(folder / name) for name in names])
        ply.write_ply(folder / "surface.ply", whole["xyz"], whole["rgb"], whole["faces"])
        out["surface_vertices"] = len(whole["xyz"])
        names = list(dict.fromkeys([*names, "surface.ply"]))
    elif names:
        out["surface_vertices"] = int(ply.read_ply(folder / names[0])["vertex_count"])
    out["surface_files"] = names
    return out


def settings_size(folder: Path) -> tuple[int, int]:
    """The processed image size of a run (width, height)."""
    width, height = json.loads((folder / "run.json").read_text())["processed"]
    return int(width), int(height)


__all__ = ["Log", "quaternion", "run", "write_landmarks", "write_tum"]
