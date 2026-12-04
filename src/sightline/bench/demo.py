"""Self-contained synthetic scene, encoded video, estimator run and scoring.

The scene is three textured planes viewed by a calibrated camera translating
laterally with a yaw oscillation.  The renderer and truth writer are benchmark code;
the estimator only
receives ``Frame`` values.  Encoding the rendered frames to MP4 makes the video
adapter exercise a real codec and real presentation timestamps.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt

from ..camera import Camera
from ..frames import Config
from ..rigid import LOCAL_FRAME_ID, Rigid
from .score import write_score
from .video import encode_video, process_video

FloatArray = npt.NDArray[np.float64]
Image = npt.NDArray[np.uint8]


@dataclass(frozen=True, slots=True)
class Plane:
    axis: int
    value: float
    u_axis: int
    v_axis: int
    texture: Image
    texture_scale: float
    brightness: float


def make_texture(seed: int = 7, size: int = 256) -> Image:
    rng = np.random.default_rng(seed)
    base = rng.random((size, size), dtype=np.float64)
    smooth = cv2.GaussianBlur(base, (0, 0), 1.1)
    smooth = (smooth - float(smooth.min())) / max(float(smooth.max() - smooth.min()), 1.0e-9)
    fine = rng.random((size, size), dtype=np.float64)
    texture = 0.78 * smooth + 0.22 * fine
    texture = np.clip(35.0 + 190.0 * texture, 0.0, 255.0)
    return texture.astype(np.uint8)


def make_planes(seed: int = 7) -> tuple[Plane, ...]:
    texture = make_texture(seed=seed)
    return (
        Plane(
            axis=2,
            value=9.0,
            u_axis=0,
            v_axis=1,
            texture=texture,
            texture_scale=3.2,
            brightness=1.0,
        ),
        Plane(
            axis=1,
            value=2.4,
            u_axis=0,
            v_axis=2,
            texture=_shift_texture(texture, 47),
            texture_scale=2.8,
            brightness=0.83,
        ),
        Plane(
            axis=0,
            value=-3.0,
            u_axis=2,
            v_axis=1,
            texture=_shift_texture(texture, 103),
            texture_scale=3.5,
            brightness=0.68,
        ),
    )


def _shift_texture(texture: Image, roll: int) -> Image:
    return np.roll(texture, roll, axis=1)


def render_frame(
    camera: Camera,
    pose: Rigid,
    planes: tuple[Plane, ...],
    *,
    background: int = 6,
) -> Image:
    """Render one grayscale frame by ray/plane intersection with a z-buffer."""
    columns, rows = np.meshgrid(
        np.arange(camera.width, dtype=np.float64),
        np.arange(camera.height, dtype=np.float64),
    )
    pixels = np.column_stack((columns.reshape(-1), rows.reshape(-1)))
    rays_camera = camera.rays(pixels)
    rays_local = rays_camera @ pose.R
    origin = pose.origin_in_target()
    count = rays_local.shape[0]
    best_depth = np.full(count, np.inf, dtype=np.float64)
    image = np.full(count, float(background), dtype=np.float64)
    for plane in planes:
        denominator = rays_local[:, plane.axis]
        with np.errstate(divide="ignore", invalid="ignore"):
            depth = (plane.value - origin[plane.axis]) / denominator
        valid = (
            np.isfinite(depth)
            & (np.abs(denominator) > 1.0e-9)
            & (depth > 0.05)
            & (depth < best_depth)
        )
        if not np.any(valid):
            continue
        points = origin + depth[:, None] * rays_local
        u = points[valid, plane.u_axis] * plane.texture_scale
        v = points[valid, plane.v_axis] * plane.texture_scale
        size = plane.texture.shape[0]
        u_index = np.mod(np.floor(u).astype(np.int64), size)
        v_index = np.mod(np.floor(v).astype(np.int64), size)
        sampled = plane.texture[v_index, u_index].astype(np.float64)
        distance_falloff = 1.0 / (1.0 + 0.014 * depth[valid])
        shaded = plane.brightness * distance_falloff * sampled + 8.0
        image[valid] = shaded
        best_depth[valid] = depth[valid]
    return np.clip(image.reshape(camera.height, camera.width), 0.0, 255.0).astype(np.uint8)


def camera_path(index: int) -> FloatArray:
    return np.array([0.08 * index, 0.0, 0.008 * index], dtype=np.float64)


def camera_yaw_rad(index: int) -> float:
    """Looks into the corner of the front and left walls (non-planar view) with a gentle
    yaw oscillation so rotation is observable."""
    return float(np.radians(-28.0) + np.radians(8.0) * np.sin(2.0 * np.pi * index / 48.0))


def pose_for(index: int) -> Rigid:
    """T_CL for frame ``index``: camera centre on ``camera_path``, yaw about local y."""
    yaw = camera_yaw_rad(index)
    c, s = np.cos(yaw), np.sin(yaw)
    rotation_lc = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])  # camera -> local
    rotation_cl = rotation_lc.T
    return Rigid(
        source=LOCAL_FRAME_ID, target=index, R=rotation_cl, t=-(rotation_cl @ camera_path(index))
    )


def build_scene(
    output: Path,
    *,
    frames: int,
    width: int,
    height: int,
    seed: int,
) -> tuple[Camera, list[Image], list[FloatArray]]:
    fx = 0.8125 * width
    camera = Camera(
        fx=fx,
        fy=fx,
        cx=(width - 1) / 2.0,
        cy=(height - 1) / 2.0,
        width=width,
        height=height,
        calibration_id=f"synthetic-{width}x{height}",
    )
    planes = make_planes(seed=seed)
    images: list[Image] = []
    centres: list[FloatArray] = []
    for index in range(frames):
        image = render_frame(camera, pose_for(index), planes)
        images.append(image)
        centres.append(camera_path(index))
    calibration = {
        "calibration_id": camera.calibration_id,
        "model": "pinhole",
        "width": width,
        "height": height,
        "fx": camera.fx,
        "fy": camera.fy,
        "cx": camera.cx,
        "cy": camera.cy,
        "distortion": [0.0, 0.0, 0.0, 0.0, 0.0],
        "note": "Minimal rectified pinhole calibration for the synthetic scene.",
    }
    (output / "camera.json").write_text(json.dumps(calibration, indent=2) + "\n", encoding="utf-8")
    return camera, images, centres


def demo_config(dense: bool) -> Config:
    """Pixel-scale parameters chosen for the demo's small images (windows, spacing, budgets)."""
    return Config(
        dense=dense,
        max_features=800,
        grid_cols=8,
        grid_rows=6,
        feature_min_distance_px=8.0,
        lk_window_px=21,
        lk_levels=3,
        bootstrap_min_tracks=80,
        bootstrap_min_inliers=60,
        dense_stride_px=2,
    )


def run_demo(arguments: argparse.Namespace) -> dict[str, Any]:
    output = Path(arguments.output)
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    _, images, truth_centres = build_scene(
        output,
        frames=arguments.frames,
        width=arguments.width,
        height=arguments.height,
        seed=arguments.seed,
    )
    render_seconds = time.perf_counter() - started
    video_path = encode_video(output / "scene.mp4", images, fps=arguments.fps)
    np.savez_compressed(
        output / "truth.npz",
        frame_ids=np.arange(arguments.frames, dtype=np.int64),
        centres=np.stack(truth_centres),
        note=np.array("withheld synthetic trajectory in the truth frame (camera 0 at the origin)"),
    )
    # The estimator sees only decoded frames, through the same adapter as a recording.
    summary = process_video(
        video_path,
        output / "map.npz",
        camera_path=output / "camera.json",
        config=demo_config(arguments.dense),
        review=output / "review",
    )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .archive import load_result
    from .view import build_figure

    figure, _ = build_figure(load_result(output / "map.npz"), show_landmarks=True)
    figure.savefig(output / "preview.png", dpi=150)
    plt.close(figure)
    score = write_score(output / "map.npz", output / "truth.npz", output / "score.json")
    summary.update({"render_seconds": render_seconds, "trajectory": score.get("trajectory")})
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="sightline demo",
        description="Create and process a self-contained calibrated synthetic scene.",
    )
    parser.add_argument("--output", type=Path, default=Path("runs/demo"))
    parser.add_argument(
        "--dense",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="dense two-view surface evidence (on, as in every run)",
    )
    parser.add_argument("--frames", type=int, default=72)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=7)
    arguments = parser.parse_args(argv)
    summary = run_demo(arguments)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
