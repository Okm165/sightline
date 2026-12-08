"""The dense surface, fused once at the map's final poses, in a process of its own.

After the run (and the loop correction, which moves poses by up to a factor 1.7 in scale)
the keyframes' frames are read from the video again and fused at the poses the map ends
with, so a revisited wall is one wall.

The work runs in a spawned process: a GPU runtime that dies natively under memory pressure
must cost the surface, never the run's other outputs.
"""

from __future__ import annotations

import multiprocessing
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from .config import Settings
from .map import Map

F64 = npt.NDArray[np.float64]


def plan(the_map: Map) -> list[dict[str, Any]]:
    """What the surface needs of each keyframe: frame, segment, pose and the sparse map's
    depth range there (2nd-98th percentile of the landmarks it observes), in map order."""
    items = []
    for kf in the_map.keyframes:
        rows = the_map.landmarks.rows(kf.ids, kf.segment)
        means = the_map.landmarks.means[rows[rows >= 0]]
        depth_range = None
        if means.shape[0] >= 20:
            z = (means @ kf.pose.R.T + kf.pose.t)[:, 2]
            z = z[z > 0]
            if z.size >= 20:
                depth_range = (float(np.percentile(z, 2)), float(np.percentile(z, 98)))
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = kf.pose.R, kf.pose.t
        items.append(
            {"frame": kf.frame_id, "segment": kf.segment, "pose": pose, "depth_range": depth_range}
        )
    return items


def _build(*args: Any) -> None:
    """The child process: :func:`_build_field`, with any failure sent back as text (a dead
    child only says its exit code)."""
    outbox = args[7]
    try:
        _build_field(*args)
    except BaseException as error:  # reported to the parent, which records it
        import traceback

        outbox.put({"error": f"{error!r}", "traceback": traceback.format_exc()})


def _build_field(
    video_path: str,
    settings: Settings,
    items: list[dict[str, Any]],
    placements: dict[int, tuple[float, F64, F64]],
    surface_settings: dict[str, Any],
    device: str,
    folder: str,
    outbox: Any,
    share: float = 1.0,
) -> None:
    """The child process: one field per segment, written in the output frame.  ``share``:
    the part of the memory free at the start the voxel budget is fitted to."""
    from dataclasses import replace

    import torch

    from . import video
    from .surface import (
        SURFACE_RESERVE_GB,
        VOXEL_BYTES_PEAK,
        SurfaceMapper,
        SurfaceSettings,
        _working_size,
        memory_gb,
    )

    info = video.probe(video_path)
    calib = video.calibration(info, settings.video)
    camera = calib.camera
    chosen = SurfaceSettings(**surface_settings)
    target = torch.device(device)
    if target.type == "cuda":
        # Fit the voxel budget to what is free *now*: the card may be shared (two full runs
        # rebuilt on one card at once, each sized for the whole card, and both ran out of
        # memory with 0.1 GB left).  The field prunes its weakest voxels at the budget.
        torch.cuda.set_device(target)
        free, total = torch.cuda.mem_get_info(target)
        width, height = _working_size((camera.width, camera.height), chosen.max_size)
        fixed_gb = SURFACE_RESERVE_GB + memory_gb(replace(chosen, max_voxels=0), width, height)
        fitting = int(share * (free / 2**30 - fixed_gb) * 2**30 / VOXEL_BYTES_PEAK)
        if fitting < 1_000_000:
            outbox.put({"error": f"only {free / 2**30:.1f} GB free on {device} for the surface"})
            return
        if chosen.max_voxels <= 0 or chosen.max_voxels > fitting:
            chosen = replace(chosen, max_voxels=fitting)
        torch.cuda.set_per_process_memory_fraction(min(1.0, free / total), target)
    by_frame = {item["frame"]: item for item in items}
    last = max(by_frame) if by_frame else -1
    lag = int(surface_settings["sources"])
    mapper: Any = None
    segment = -1
    added: list[int] = []
    files: list[str] = []
    commits = 0
    skipped: list[str] = []  # keyframes the mapper could not fuse, and why

    def save() -> None:
        nonlocal mapper, commits
        if mapper is None:
            return
        commits += len(mapper.finish())
        scale, rotation, shift = placements[segment]

        def placed(points: F64) -> F64:
            return np.asarray(scale * points @ rotation.T + shift, np.float64)

        name = "surface.ply" if segment == 0 else f"surface.seg{segment}.ply"
        if mapper.save_ply(Path(folder) / name, mesh=True, transform=placed):
            files.append(name)
        mapper.release()
        mapper = None

    for index, _time, image in video.frames(info, settings.video, calib):
        item = by_frame.get(index)
        if item is not None:
            if item["segment"] != segment or mapper is None:
                save()
                mapper = SurfaceMapper(
                    camera.fx,
                    camera.fy,
                    camera.cx,
                    camera.cy,
                    camera.width,
                    camera.height,
                    chosen,
                    device,
                )
                segment, added = item["segment"], []
            mapper.add_keyframe(index, np.asarray(image), item["pose"], item["depth_range"])
            if not added:
                mapper.wait_for_kernels(300.0)
            added.append(index)
            # A keyframe is fused once it has its neighbours on both sides in the ring.
            if len(added) > lag:
                try:
                    commits += int(mapper.commit(added[-lag - 1])["committed"])
                except (ValueError, torch.OutOfMemoryError) as error:
                    # The mapper stays consistent: this keyframe is lost, nothing else.
                    skipped.append(f"{added[-lag - 1]}: {error!r}"[:200])
        if index >= last:
            break
    save()
    outbox.put({"files": files, "commits": commits, "skipped": skipped})


def rebuild(
    the_map: Map,
    video_path: Path,
    settings: Settings,
    surface_settings: dict[str, Any],
    device: str,
    folder: Path,
    timeout_s: float = 3600.0,
) -> dict[str, Any]:
    """Fuse the surface again at the map's final poses; ``{"files": [...], "commits": n}``.

    ``surface_settings`` are :class:`sightline.surface.SurfaceSettings` fields.
    """
    # The memory free at the start is what the budget is fitted to, but a shared card's
    # free memory shrinks while the field is built (apartment and drone videos, full runs: out of
    # memory while pruning, no surface at all).  On a failure the build is repeated at half the
    # budget, twice.
    import os

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    result: dict[str, Any] = {}
    for share in (1.0, 0.5, 0.25):
        result = _spawn(
            the_map, video_path, settings, surface_settings, device, folder, timeout_s, share
        )
        if result.get("files"):
            break
        for name in result.get("partial", []):
            (Path(folder) / name).unlink(missing_ok=True)
    return result


def _spawn(
    the_map: Map,
    video_path: Path,
    settings: Settings,
    surface_settings: dict[str, Any],
    device: str,
    folder: Path,
    timeout_s: float,
    share: float,
) -> dict[str, Any]:
    context = multiprocessing.get_context("spawn")
    outbox = context.Queue()
    placements = {
        int(k): (float(v[0]), np.asarray(v[1]), np.asarray(v[2]))
        for k, v in the_map.placements.items()
    }
    process = context.Process(
        target=_build,
        args=(
            str(video_path),
            settings,
            plan(the_map),
            placements,
            surface_settings,
            device,
            str(folder),
            outbox,
            share,
        ),
        name="sightline-dense-rebuild",
        daemon=True,
    )
    process.start()
    import queue
    import time

    result: dict[str, Any] = {}
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            result = outbox.get(timeout=1.0)
            break
        except queue.Empty:
            if not process.is_alive():  # died without answering (a native GPU crash)
                break
    else:
        result = {"error": "the surface rebuild ran out of time"}
    process.join(timeout=30.0)
    if process.is_alive():
        process.terminate()
    if process.exitcode not in (0, None) and "files" not in result:
        result = {"error": f"the surface rebuild exited with code {process.exitcode}"}
    result["budget_share"] = share
    return result


__all__ = ["plan", "rebuild"]
