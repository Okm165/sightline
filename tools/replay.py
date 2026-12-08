#!/usr/bin/env python
"""Frame-by-frame review video of a run: what the camera saw beside what the map says it saw.

    just replay RUN [-o RUN/replay.mp4] [--every N] [--start S --end S]

Top row, for every frame:
  1. the frame as the tracker saw it (upright), with the frame's status and PnP numbers;
  2. the dense surface (the sparse landmarks when there is none) rendered from the frame's
     final pose - the posterior: what the finished map and trajectory claim this frame shows;
  3. the two interleaved in a checkerboard: where map and trajectory are right, every edge
     of the scene continues across the tiles.
Bottom row:
  4. the path as it was tracked live (the prior: the per-frame pose in log.jsonl), top view;
  5. the final path (trajectory.tum, the posterior), top view - each in its own gauge;
  6. the camera's speed in both (a walking camera does not change speed tenfold: a step in
     one curve that the other lacks is the map's unit changing); how far each frame's
     posterior pose landed from its prior (the prediction made before the frame was seen);
     the landmarks and bearings the pose explains; and the status of every frame, with a
     cursor at the frame shown.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import threading
from pathlib import Path

import av
import cv2
import numpy as np

os.environ.setdefault("MPLBACKEND", "Agg")

SEGMENT_COLOURS = [  # BGR
    (80, 220, 80), (60, 160, 255), (255, 160, 60), (220, 80, 220), (60, 220, 220),
    (255, 90, 90), (160, 255, 160), (90, 90, 255), (220, 220, 60), (180, 130, 255),
]  # fmt: skip
STATUS_COLOURS = {"tracking": (80, 200, 80), "lost": (60, 60, 230), "init": (0, 200, 230)}
G: dict = {}  # the workers' shared state (inherited by fork)


def rotation(q: np.ndarray) -> np.ndarray:
    """Rotation matrices of unit quaternions (x, y, z, w), shape (n, 3, 3)."""
    x, y, z, w = (q[:, k] for k in range(4))
    return np.stack(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
            2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
            2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
        ],
        axis=1,
    ).reshape(-1, 3, 3)  # fmt: skip


def read_points(run: Path, cap: int) -> tuple[np.ndarray, np.ndarray, str]:
    """The map as coloured points: the dense surface's vertices, else the landmarks."""
    from sightline.ply import read_ply

    for name in ("surface.ply", "landmarks.ply"):
        path = run / name
        if not path.exists():
            continue
        data = read_ply(path)
        xyz = np.asarray(data["xyz"], np.float32)
        rgb = np.asarray(data["rgb"], np.uint8)
        keep = np.all(np.isfinite(xyz), axis=1)
        xyz, rgb = xyz[keep], rgb[keep]
        if len(xyz) > cap:
            pick = np.random.default_rng(0).choice(len(xyz), cap, replace=False)
            xyz, rgb = xyz[pick], rgb[pick]
        if len(xyz):
            return xyz, np.ascontiguousarray(rgb[:, ::-1]), name
    return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8), "nothing"


def render(rcm: np.ndarray, centre: np.ndarray, splat: int) -> np.ndarray:
    """The map's points seen from a pose: nearest point per pixel, leaks through sparse
    foreground removed (a pixel much deeper than its neighbourhood's nearest), holes filled."""
    w, h, k = G["rw"], G["rh"], G["k"]
    pc = (G["xyz"] - centre.astype(np.float32)) @ rcm.T.astype(np.float32)
    z = pc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = k[0] * pc[:, 0] / z + k[2]
        v = k[1] * pc[:, 1] / z + k[3]
    ok = (z > 0) & (u >= 0) & (u < w - splat) & (v >= 0) & (v < h - splat)
    image = np.zeros((h * w, 3), np.uint8)
    depth = np.full(h * w, np.inf, np.float32)
    if np.any(ok):
        z, colour = z[ok], G["bgr"][ok]
        base = v[ok].astype(np.int32) * w + u[ok].astype(np.int32)
        order = np.argsort(-z)  # far first: the nearest is written last
        base, z, colour = base[order], z[order], colour[order]
        for dy in range(splat):
            for dx in range(splat):
                image[base + dy * w + dx] = colour
                depth[base + dy * w + dx] = z
    image, depth = image.reshape(h, w, 3), depth.reshape(h, w)
    near = cv2.erode(depth, np.ones((7, 7), np.uint8))
    empty = ~np.isfinite(depth) | (depth > 1.25 * near)
    image[empty] = 0
    for _ in range(3):  # fill small holes from their neighbours
        if not np.any(empty):
            break
        grown = cv2.dilate(image, np.ones((3, 3), np.uint8))
        filled = empty & np.any(grown > 0, axis=2)
        image[filled] = grown[filled]
        empty &= ~filled
    return image


def upright(image: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.rot90(image, k=-G["turns"])) if G["turns"] else image


def gravity(rotations: np.ndarray) -> np.ndarray:
    """Up in the map: a hand-held camera is held upright, so the image's vertical axis (x of
    a portrait video's stored frame, y of a landscape one), averaged over the path, points
    down.  The more consistent axis is taken."""
    means = [np.nanmean(rotations[:, :, k], axis=0) for k in (0, 1)]  # camera axes in the map
    k = int(np.argmax([np.linalg.norm(v) for v in means]))
    return -means[k] / max(float(np.linalg.norm(means[k])), 1e-12)


def top_view(
    centres: np.ndarray, up: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The path seen from above (along ``up``), a robust box around it, and the plane axes."""
    axes = np.linalg.svd(np.eye(3) - np.outer(up, up))[0][:, :2].T
    mean = np.nanmedian(centres, axis=0)
    flat = (centres - mean) @ axes.T
    lo, hi = np.nanpercentile(flat, 0.5, axis=0), np.nanpercentile(flat, 99.5, axis=0)
    margin = 0.15 * (hi - lo)
    return flat, lo - margin, hi + margin, np.vstack([axes, mean])


def floor(
    points: np.ndarray, colours: np.ndarray, view: np.ndarray, up: np.ndarray, centres: np.ndarray
):
    """The map's points between floor and ceiling, in the plan's coordinates."""
    height = (points - view[2]) @ up
    camera = (centres - view[2]) @ up
    lo, hi = np.nanpercentile(camera, [5, 95])
    span = max(hi - lo, 0.25 * float(np.nanmedian(np.linalg.norm(points - view[2], axis=1))))
    band = (height > lo - span) & (height < hi + span)
    return (points[band] - view[2]) @ view[:2].T, colours[band]


def path_panel(flat, lo, hi, segments, upto, size, title, background=None) -> np.ndarray:
    w, h = size
    panel = np.full((h, w, 3), 24, np.uint8)
    span = np.maximum(hi - lo, 1e-9)
    scale = min((w - 40) / span[0], (h - 60) / span[1])
    centre = (lo + hi) / 2

    def pixels(xy: np.ndarray) -> np.ndarray:
        px = np.empty_like(xy)
        px[:, 0] = w / 2 + (xy[:, 0] - centre[0]) * scale
        px[:, 1] = h / 2 + 15 - (xy[:, 1] - centre[1]) * scale
        return px

    if background is not None:
        xy, colour = background
        px = pixels(xy)
        inside = (px[:, 0] >= 0) & (px[:, 0] < w) & (px[:, 1] >= 0) & (px[:, 1] < h)
        q = px[inside].astype(np.int32)
        panel[q[:, 1], q[:, 0]] = (0.55 * colour[inside] + 0.45 * 24).astype(np.uint8)
    px = pixels(flat)
    ok = np.all(np.isfinite(px), axis=1)
    pts = np.clip(px, -10_000, 10_000).astype(np.int32)
    cv2.polylines(panel, [pts[ok]], False, (110, 110, 110), 1, cv2.LINE_AA)
    done = ok.copy()
    done[upto + 1 :] = False
    for segment in np.unique(segments[done]):
        mine = done & (segments == segment)
        colour = SEGMENT_COLOURS[int(segment) % len(SEGMENT_COLOURS)]
        cv2.polylines(panel, [pts[mine]], False, colour, 2, cv2.LINE_AA)
    if ok[upto]:
        cv2.circle(panel, tuple(int(x) for x in pts[upto]), 7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(
        panel, title, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (235, 235, 235), 1, cv2.LINE_AA
    )
    return panel


def _room(run: Path) -> np.ndarray:
    """Per keyframe: time, camera -> floor, camera -> ceiling (see sightline.health)."""
    from sightline.health import _space

    rows = np.asarray(_space(run).get("keyframes", []), float).reshape(-1, 3)
    return rows[np.all(np.isfinite(rows), axis=1) & (rows[:, 1] > 0) & (rows[:, 2] > 0)]


def chart(times, series, status, size) -> tuple[np.ndarray, float, float]:
    """The time series as one image, and the pixel columns of the first and last time."""
    import matplotlib.pyplot as plt

    w, h = size
    fig, axes = plt.subplots(5, 1, figsize=(w / 100, h / 100), dpi=100, sharex=True,
                             gridspec_kw={"height_ratios": [3, 2, 3, 3, 1]})  # fmt: skip
    fig.patch.set_facecolor("#181818")
    for ax in axes:
        ax.set_facecolor("#101010")
        ax.tick_params(colors="#cccccc", labelsize=8)
        for spine in ax.spines.values():
            spine.set_color("#555555")
    axes[0].semilogy(times, series["live_speed"], color="#ff7a3c", lw=0.8, label="live (prior)")
    axes[0].semilogy(
        times, series["final_speed"], color="#4cd964", lw=0.8, label="final (posterior)"
    )
    axes[0].set_ylabel("camera speed [map units / s]", color="#cccccc", fontsize=8)
    axes[0].legend(fontsize=7, loc="upper right", facecolor="#202020", labelcolor="#dddddd")
    axes[1].semilogy(times, series["innovation"], color="#d0a0ff", lw=0.6)
    axes[1].set_ylabel("prior -> posterior\n[scene depths]", color="#cccccc", fontsize=8)
    axes[2].semilogy(
        times,
        np.maximum(series["bearings"], 1),
        color="#888888",
        lw=0.6,
        label="bearings explained",
    )
    axes[2].semilogy(
        times,
        np.maximum(series["inliers"], 1),
        color="#4ca3ff",
        lw=0.8,
        label="landmarks explained",
    )
    axes[2].set_ylabel("measurements in the frame", color="#cccccc", fontsize=8)
    axes[2].legend(fontsize=7, loc="lower right", facecolor="#202020", labelcolor="#dddddd")
    space = series.get("space")
    if space is not None and len(space):
        axes[3].semilogy(
            space[:, 0], space[:, 1], ".", ms=3, color="#e0c060", label="camera -> floor"
        )
        axes[3].semilogy(
            space[:, 0],
            space[:, 1] + space[:, 2],
            ".",
            ms=3,
            color="#60c0e0",
            label="floor -> ceiling",
        )
        axes[3].legend(fontsize=7, loc="upper left", facecolor="#202020", labelcolor="#dddddd")
    axes[3].set_ylabel("room height\n[map units]", color="#cccccc", fontsize=8)
    colours = {"tracking": "#4cc850", "lost": "#e63c3c", "init": "#e6c800"}
    for name, colour in colours.items():
        mask = np.array([s == name for s in status])
        axes[4].fill_between(times, 0, 1, where=mask, color=colour, step="mid", lw=0)
    axes[4].set_yticks([])
    axes[4].set_ylabel("status", color="#cccccc", fontsize=8)
    axes[4].set_xlabel("video time [s]", color="#cccccc", fontsize=8)
    axes[4].set_xlim(times[0], times[-1])
    fig.subplots_adjust(left=0.11, right=0.985, top=0.98, bottom=0.07, hspace=0.06)
    fig.canvas.draw()
    image = cv2.cvtColor(np.asarray(fig.canvas.buffer_rgba()), cv2.COLOR_RGBA2BGR)
    x0 = axes[4].transData.transform((times[0], 0))[0]
    x1 = axes[4].transData.transform((times[-1], 0))[0]
    plt.close(fig)
    return cv2.resize(image, (w, h)), float(x0), float(x1)


def compose(task: tuple[int, np.ndarray]) -> np.ndarray:
    row, frame = task
    lay, rec = G["layout"], G["records"][row]
    pw, ph = lay["panel"]
    canvas = np.zeros((1080, 1920, 3), np.uint8)
    real = upright(frame)
    if np.isfinite(G["final_c"][row, 0]):
        drawn = upright(render(G["final_r"][row].T, G["final_c"][row], G["splat"]))
    else:
        drawn = np.zeros_like(real)
    tiles = (np.indices((ph, pw)) // 60).sum(0) % 2
    mixed = np.where(tiles[..., None] == 0, real, drawn)
    status = rec["s"]
    colour = STATUS_COLOURS.get(status, (200, 200, 200))
    cv2.rectangle(real, (0, 0), (pw - 1, ph - 1), colour, 3)
    m = rec["m"]
    lines = [
        f"t {rec['t']:7.2f} s  frame {rec['f']}",
        f"{status}{'  KEYFRAME' if rec['kf'] else ''}  seg {rec['seg']}",
        f"landmarks {m.get('inliers', 0):.0f} of {m.get('associations', 0):.0f}, "
        f"bearings {m.get('bearings', 0):.0f}",
        f"residuals x{m.get('noise_scale', float('nan')):.1f} of the noise model",
        f"prior missed by {m.get('innovation_shift', float('nan')):.5f} depth, "
        f"{m.get('innovation_turn_deg', float('nan')):.2f} deg",
    ]
    for k, text in enumerate(lines):
        cv2.putText(
            real, text, (8, 22 + 20 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA
        )
        cv2.putText(
            real,
            text,
            (8, 22 + 20 * k),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    for name, panel in (
        ("map from the final pose (" + G["source"] + ")", drawn),
        ("frame | map", mixed),
    ):
        cv2.putText(panel, name, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(
            panel, name, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA
        )
    for k, panel in enumerate((real, drawn, mixed)):
        canvas[0:ph, k * pw : (k + 1) * pw] = panel
    for (x, y, w, h), (flat, lo, hi), title in zip(
        lay["maps"], (G["live_top"], G["final_top"]),
        (
            "live path (prior): as tracked, from above",
            "final path (posterior) in the map, from above",
        ),
        strict=True,
    ):  # fmt: skip
        background = G["floor"] if title.startswith("final") else None
        canvas[y : y + h, x : x + w] = path_panel(
            flat, lo, hi, G["segments"], row, (w, h), title, background
        )
    x, y, w, h = lay["chart"]
    picture = G["chart"].copy()
    t0, t1 = G["times"][0], G["times"][-1]
    column = round(
        G["chart_x"][0] + (rec["t"] - t0) / max(t1 - t0, 1e-9) * (G["chart_x"][1] - G["chart_x"][0])
    )
    cv2.line(picture, (column, 0), (column, h - 1), (255, 255, 255), 1)
    canvas[y : y + h, x : x + w] = picture
    return canvas


def speed(
    times: np.ndarray, centres: np.ndarray, segments: np.ndarray, window_s: float = 0.5
) -> np.ndarray:
    """Median speed over ``window_s`` around each frame, within one segment."""
    step = np.full(len(times), np.nan)
    same = segments[1:] == segments[:-1]
    with np.errstate(invalid="ignore", divide="ignore"):
        step[1:] = np.where(
            same, np.linalg.norm(np.diff(centres, axis=0), axis=1) / np.diff(times), np.nan
        )
    half = max(1, round(window_s / 2 / np.median(np.diff(times))))
    padded = np.pad(step, half, constant_values=np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * half + 1)
    with np.errstate(all="ignore"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return np.nanmedian(windows, axis=1)


def decode(
    video: str, size: tuple[int, int], distortion: np.ndarray, k: np.ndarray, small: tuple[int, int]
):
    """``(timestamp, BGR frame at the panel's size)``: the frames as the run processed them."""
    maps = None
    if distortion.size and np.any(np.abs(distortion) > 1e-12):
        maps = cv2.initUndistortRectifyMap(k, distortion, None, k, size, cv2.CV_16SC2)
    with av.open(video) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        base = float(stream.start_time * stream.time_base) if stream.start_time else 0.0
        for decoded in container.decode(stream):
            if decoded.pts is None:
                continue
            image = decoded.to_ndarray(format="bgr24")
            if maps is not None:
                if image.shape[1::-1] != size:
                    image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
                image = cv2.remap(image, maps[0], maps[1], cv2.INTER_LINEAR)
            yield (
                float(decoded.pts * decoded.time_base) - base,
                cv2.resize(image, small, interpolation=cv2.INTER_AREA),
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("run", type=Path)
    parser.add_argument("-o", "--output", type=Path)
    parser.add_argument("--every", type=int, default=1, help="show every Nth frame")
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--end", type=float, default=float("inf"))
    parser.add_argument("--points", type=int, default=5_000_000, help="map points rendered at most")
    parser.add_argument("--workers", type=int, default=min(24, os.cpu_count() or 1))
    args = parser.parse_args()
    run = args.run
    meta = json.loads((run / "run.json").read_text())
    from sightline.video import find_video

    video = find_video(run)
    if video is None:
        raise SystemExit("the run's video was not found")
    width, height = meta["processed"]
    camera = meta["camera"]
    turns = int(meta.get("display_quarter_turns", 0)) % 4
    records = []
    for line in (run / "log.jsonl").open():
        if line.startswith('{"f"'):
            records.append(json.loads(line))
    times = np.array([r["t"] for r in records])
    live_c = np.array([r["c"] if r.get("c") else [np.nan] * 3 for r in records], float)
    segments = np.array([r["seg"] for r in records])
    final = np.loadtxt(run / "trajectory.tum", ndmin=2)
    final_c = np.full((len(records), 3), np.nan)
    final_r = np.tile(np.eye(3), (len(records), 1, 1))
    after = np.clip(np.searchsorted(times, final[:, 0]), 1, len(times) - 1)
    where = np.where(  # the log frame nearest in time
        np.abs(times[after] - final[:, 0]) < np.abs(times[after - 1] - final[:, 0]),
        after,
        after - 1,
    )
    near = np.abs(times[where] - final[:, 0]) < 2e-3
    final_c[where[near]] = final[near, 1:4]
    final_r[where[near]] = rotation(final[near, 4:8])

    portrait = turns % 2 == 1
    upright_w, upright_h = (height, width) if portrait else (width, height)
    if upright_h > upright_w:
        ph = 640
        pw = int(round(ph * upright_w / upright_h / 2) * 2)
        layout = {
            "panel": (pw, ph),
            "chart": (3 * pw, 0, 1920 - 3 * pw, ph),
            "maps": [(0, ph, 960, 1080 - ph), (960, ph, 960, 1080 - ph)],
        }
    else:
        pw = 640
        ph = int(round(pw * upright_h / upright_w / 2) * 2)
        layout = {
            "panel": (pw, ph),
            "maps": [(0, ph, 640, 1080 - ph), (640, ph, 640, 1080 - ph)],
            "chart": (1280, ph, 640, 1080 - ph),
        }
    rw, rh = (ph, pw) if portrait else (pw, ph)  # the render, in the processed orientation
    sx, sy = rw / width, rh / height
    xyz, bgr, source = read_points(run, args.points)
    up = gravity(final_r.transpose(0, 2, 1)[np.isfinite(final_c[:, 0])])
    final_top = top_view(final_c, up)
    live_r = np.array(
        [
            rotation(np.array([r["q"]]))[0] if r.get("q") else np.full((3, 3), np.nan)
            for r in records
        ]
    )
    live_top = top_view(live_c, gravity(live_r[np.isfinite(live_c[:, 0])]))
    plan_points = floor(xyz.astype(np.float64), bgr.astype(np.float64), final_top[3], up, final_c)
    if len(plan_points[0]) > 100:  # frame the plan on the map and the path together
        both = np.r_[plan_points[0], final_top[0][np.isfinite(final_top[0][:, 0])]]
        lo, hi = np.percentile(both, 2, axis=0), np.percentile(both, 98, axis=0)
        final_top = (final_top[0], lo, hi, final_top[3])
    series = {
        "live_speed": speed(times, live_c, segments),
        "final_speed": speed(times, final_c, segments),
        "inliers": np.array([r["m"].get("inliers", 0.0) for r in records]),
        "bearings": np.array([r["m"].get("bearings", 0.0) for r in records]),
        "innovation": np.array([r["m"].get("innovation_shift", np.nan) for r in records]),
        "space": _room(run),
    }
    picture, x0, x1 = chart(times, series, [r["s"] for r in records], layout["chart"][2:])
    G.update(
        records=records, times=times, segments=segments, final_c=final_c, final_r=final_r,
        live_top=live_top[:3],
        final_top=final_top[:3],
        floor=plan_points,
        layout=layout,
        turns=turns,
        xyz=xyz, bgr=bgr, source=source, rw=rw, rh=rh, splat=2 if source == "surface.ply" else 3,
        k=(
            camera["fx"] * sx,
            camera["fy"] * sy,
            (camera["cx"] + 0.5) * sx - 0.5,
            (camera["cy"] + 0.5) * sy - 0.5,
        ),
        chart=picture, chart_x=(x0, x1),
    )  # fmt: skip
    matrix = np.array(
        [[camera["fx"], 0, camera["cx"]], [0, camera["fy"], camera["cy"]], [0, 0, 1.0]]
    )
    distortion = np.asarray(camera.get("distortion") or [], np.float64)
    output = args.output or run / "replay.mp4"
    fps = float(meta.get("fps") or 30.0) / args.every
    gate = threading.Semaphore(4 * args.workers)

    def tasks():
        shown = 0
        for timestamp, image in decode(str(video), (width, height), distortion, matrix, (rw, rh)):
            if timestamp < args.start - 1e-6:
                continue
            if timestamp > args.end or timestamp > times[-1] + 1e-3:
                break
            row = int(np.argmin(np.abs(times - timestamp)))
            if abs(times[row] - timestamp) > 2e-3:
                continue
            shown += 1
            if (shown - 1) % args.every:
                continue
            gate.acquire()
            yield row, image

    cv2.setNumThreads(1)
    with av.open(str(output), "w") as container:
        stream = container.add_stream("libx264", rate=round(fps))
        stream.width, stream.height, stream.pix_fmt = 1920, 1080, "yuv420p"
        stream.options = {"crf": "24", "preset": "veryfast"}
        with mp.get_context("fork").Pool(args.workers) as pool:
            for count, canvas in enumerate(pool.imap(compose, tasks(), chunksize=1)):
                gate.release()
                for packet in stream.encode(av.VideoFrame.from_ndarray(canvas, format="bgr24")):
                    container.mux(packet)
                if count % 500 == 0:
                    print(f"{count} frames", flush=True)
        for packet in stream.encode():
            container.mux(packet)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
