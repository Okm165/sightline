"""Reading a video: probing, the camera it was taken with, and its frames as grey images.

Frames are decoded straight to grey (3x cheaper than RGB plus a conversion), downscaled so
the longer side is at most ``[video] max_size``, then undistorted when the calibration
carries distortion.  The camera always describes the processed image.  Frame skipping
(``max_fps``) and the time range (``start_s``, ``duration_s``) happen in the decoder loop.

A calibration JSON holds ``width, height, fx, fy, cx, cy`` for the decoded image and
optionally ``distortion`` (OpenCV order).  Without one, a centred pinhole with the assumed
``hfov_deg`` is used - an assumption the run records as such.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np
import numpy.typing as npt

from .camera import Camera
from .config import Video

Image = npt.NDArray[np.uint8]
# Where the focal-length pass starts: phone and action cameras record 60-90 degrees.
GUESS_HFOV_DEG = 70.0


@dataclass(frozen=True, slots=True)
class VideoInfo:
    path: str
    width: int
    height: int
    fps: float
    frames: int  # as the container reports it (0 when unknown)
    duration_s: float
    quarter_turns: int  # clockwise quarter turns that display the stream upright


@dataclass(frozen=True, slots=True)
class Calibration:
    camera: Camera  # of the processed image
    distortion: npt.NDArray[np.float64]  # OpenCV coefficients; empty when none
    assumed: bool
    source: str


def probe(path: str | Path) -> VideoInfo:
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError(f"no video stream in {path}")
        stream = container.streams.video[0]
        fps = float(stream.average_rate or stream.guessed_rate or 30.0)
        duration = (
            float(stream.duration * stream.time_base)
            if stream.duration and stream.time_base
            else float(container.duration or 0) / av.time_base
        )
        first = next(container.decode(stream), None)
        rotation = float(getattr(first, "rotation", 0) or 0)
        return VideoInfo(
            str(path),
            int(stream.codec_context.width),
            int(stream.codec_context.height),
            fps,
            int(stream.frames or round(duration * fps)),
            duration,
            round(-rotation / 90.0) % 4,
        )


def processed_size(info: VideoInfo, settings: Video) -> tuple[int, int]:
    """(width, height) after the ``max_size`` downscale."""
    longer = max(info.width, info.height)
    if settings.max_size <= 0 or longer <= settings.max_size:
        return info.width, info.height
    scale = settings.max_size / longer
    return round(info.width * scale), round(info.height * scale)


def calibration(info: VideoInfo, settings: Video) -> Calibration:
    """The camera of the processed image, from the calibration file or the assumed FOV."""
    if settings.camera:
        source = Path(settings.camera)
        data = json.loads(source.read_text(encoding="utf-8"))
        missing = [k for k in ("fx", "fy", "cx", "cy") if k not in data]
        if missing:
            raise ValueError(f"calibration {source} is missing {', '.join(missing)}")
        size = (int(data.get("width", info.width)), int(data.get("height", info.height)))
        if size != (info.width, info.height):
            raise ValueError(
                f"calibration is for {size[0]}x{size[1]}, the video decodes to "
                f"{info.width}x{info.height}"
            )
        decoded = Camera(
            fx=float(data["fx"]),
            fy=float(data["fy"]),
            cx=float(data["cx"]),
            cy=float(data["cy"]),
            width=info.width,
            height=info.height,
            calibration_id=source.stem,
        )
        distortion = np.asarray(data.get("distortion", []), np.float64).reshape(-1)
        assumed, label = False, str(source)
    else:
        hfov = settings.hfov_deg or GUESS_HFOV_DEG
        if not 10.0 <= hfov <= 170.0:
            raise ValueError("video.hfov_deg must lie in [10, 170] (or 0 to measure it)")
        f = (info.width / 2.0) / float(np.tan(np.radians(hfov) / 2.0))
        decoded = Camera(
            fx=f,
            fy=f,
            cx=(info.width - 1) / 2.0,
            cy=(info.height - 1) / 2.0,
            width=info.width,
            height=info.height,
            calibration_id=f"hfov{hfov:g}",
        )
        k1 = float(getattr(settings, "distortion_k1", 0.0))
        distortion = np.array([k1, 0.0, 0.0, 0.0]) if k1 != 0.0 else np.zeros(0)
        assumed = True
        label = f"hfov {hfov:.4g} deg" + (f", k1 {k1:+.3f}" if k1 != 0.0 else "")
    width, height = processed_size(info, settings)
    camera = (
        decoded
        if (width, height) == (info.width, info.height)
        else decoded.rescaled(width / info.width, height / info.height)
    )
    return Calibration(camera, distortion, assumed, label)


def frames(
    info: VideoInfo, settings: Video, calib: Calibration
) -> Iterator[tuple[int, float, Image]]:
    """``(index, PTS seconds, grey image)`` of every processed frame, in order.

    ``index`` is the frame's time in frames of the nominal rate, so skipped frames leave gaps.
    """
    camera = calib.camera
    size = (camera.width, camera.height)
    maps = None
    if calib.distortion.size and np.any(np.abs(calib.distortion) > 1e-12):
        maps = cv2.initUndistortRectifyMap(
            camera.K, calib.distortion, None, camera.K, size, cv2.CV_16SC2
        )
    step = 1.0 / settings.max_fps if settings.max_fps > 0 else 0.0
    end = settings.start_s + settings.duration_s if settings.duration_s > 0 else float("inf")
    with av.open(info.path) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        if settings.start_s > 0 and stream.time_base:
            container.seek(int(settings.start_s / stream.time_base), stream=stream, backward=True)
        base = float(stream.start_time * stream.time_base) if stream.start_time else 0.0
        next_time = -np.inf
        previous = -np.inf
        last_index = -1
        for decoded in container.decode(stream):
            if decoded.pts is None:
                continue
            timestamp = float(decoded.pts * decoded.time_base) - base
            if timestamp < settings.start_s - 1e-6 or timestamp <= previous:
                continue
            if timestamp >= end:
                break
            previous = timestamp
            if timestamp + 1e-6 < next_time:
                continue
            next_time = max(next_time + step, timestamp) if step else timestamp
            # The index is the frame's time in frames (so a variable frame rate keeps the
            # motion model's clock), strictly increasing.
            index = max(round(timestamp * info.fps), last_index + 1)
            last_index = index
            grey: npt.NDArray[Any] = decoded.to_ndarray(format="gray")
            if grey.shape[::-1] != size:
                grey = cv2.resize(grey, size, interpolation=cv2.INTER_AREA)
            if maps is not None:
                grey = cv2.remap(grey, maps[0], maps[1], cv2.INTER_LINEAR)
            yield index, timestamp, np.ascontiguousarray(grey, np.uint8)


__all__ = [
    "Calibration",
    "VideoInfo",
    "calibration",
    "frames",
    "probe",
    "processed_size",
]


def find_video(folder: str | Path) -> Path | None:
    """A run's video (``run.json``, else the log's start record), if it can be found.

    A relative path is tried as given (the directory the run was started from), then against
    the run directory and each of its parents.
    """
    import json

    folder = Path(folder)
    name = ""
    meta_path = folder / "run.json"
    if meta_path.exists():
        name = str(json.loads(meta_path.read_text()).get("video", "") or "")
    log_path = folder / "log.jsonl"
    if not name and log_path.exists():
        with log_path.open(encoding="utf-8") as log:
            first = log.readline()
        if first.strip():
            name = str(json.loads(first).get("video", "") or "")
    if not name:
        return None
    path = Path(name)
    if path.is_absolute():
        return path if path.exists() else None
    for base in (Path.cwd(), folder.resolve(), *folder.resolve().parents):
        if (base / path).exists():
            return base / path
    return None
