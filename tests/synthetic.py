"""A textured box room rendered from a smooth camera path: images with a known answer.

The room is closed (floor, ceiling, four walls) with a free-standing tilted panel in it, so
every view holds several depths and two-view geometry is never planar.  Each surface carries
band-limited noise at three scales, so Lucas-Kanade finds texture on every pyramid level.
Images are rendered by inverse warping: each pixel's ray is intersected with the surfaces,
the nearest hit is kept and its texture sampled with ``cv2.remap`` (optionally supersampled
and area-downscaled; the textures are band-limited enough that the tracker does as well
without, at a quarter of the cost).

Poses are ``T_CL`` (room -> camera), the package's convention; the room's frame has ``x``
right, ``y`` down and ``z`` forward like the camera's.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np
import numpy.typing as npt

from sightline.camera import Camera
from sightline.motion import rotation_from_vector
from sightline.rigid import LOCAL_FRAME_ID, Rigid

F64 = npt.NDArray[np.float64]
F32 = npt.NDArray[np.float32]
U8 = npt.NDArray[np.uint8]

WIDTH, HEIGHT = 640, 360
HFOV_DEG = 70.0
FPS = 30
TEXEL = 0.02  # room units per texel
ROOM_LOW = (-3.0, -1.8, -3.0)  # x right, y down (floor at y = 1.2), z forward
ROOM_HIGH = (3.0, 1.2, 8.0)
_PAD = 4  # texels between atlas tiles, so bilinear sampling never bleeds across faces
# In-face texture axes of the walls normal to x, y and z: (column axis, row axis).
_FACE_AXES = ((2, 1), (0, 2), (0, 1))


def camera_for(hfov_deg: float = HFOV_DEG, width: int = WIDTH, height: int = HEIGHT) -> Camera:
    """A centred pinhole with the given horizontal field of view (as ``sightline.video``)."""
    focal = (width / 2.0) / float(np.tan(np.radians(hfov_deg) / 2.0))
    return Camera(
        fx=focal, fy=focal, cx=(width - 1) / 2.0, cy=(height - 1) / 2.0, width=width, height=height
    )


def _texture(rng: np.random.Generator, rows: int, cols: int) -> F32:
    layers = []
    for sigma, weight in ((1.3, 1.0), (4.0, 0.7), (12.0, 0.5)):
        layer = cv2.GaussianBlur(rng.normal(size=(rows, cols)).astype(np.float32), (0, 0), sigma)
        layers.append(weight * layer / max(float(layer.std()), 1e-6))
    tex = np.sum(layers, axis=0)
    return np.clip(128.0 + 38.0 * tex / float(tex.std()), 8.0, 247.0).astype(np.float32)


@dataclass(frozen=True)
class Panel:
    """A textured rectangle ``origin + a u + b v`` standing in the room."""

    origin: F64
    u: F64
    v: F64
    texture: F32  # rows along v, columns along u, one texel = TEXEL


@dataclass(frozen=True)
class Room:
    """The box ``ROOM_LOW``-``ROOM_HIGH``, its six faces' textures in one atlas, and a panel."""

    atlas: F32  # the six faces' textures side by side
    tiles: tuple[tuple[int, int, int, int], ...]  # per face 2k + (positive side): col, row, w, h
    panel: Panel


def room(seed: int = 3) -> Room:
    """The room with every texture drawn from ``seed``."""
    rng = np.random.default_rng(seed)
    low, high = np.asarray(ROOM_LOW), np.asarray(ROOM_HIGH)
    textures, tiles, column = [], [], 0
    for axis in range(3):
        u_axis, v_axis = _FACE_AXES[axis]
        cols = round((high[u_axis] - low[u_axis]) / TEXEL) + 1
        rows = round((high[v_axis] - low[v_axis]) / TEXEL) + 1
        for _side in range(2):
            textures.append(_texture(rng, rows, cols))
            tiles.append((column + _PAD, _PAD, cols, rows))
            column += cols + 2 * _PAD
    atlas = np.full((max(t.shape[0] for t in textures) + 2 * _PAD, column), 128.0, np.float32)
    for texture, (col, row, cols, rows) in zip(textures, tiles, strict=True):
        atlas[row : row + rows, col : col + cols] = texture
    tilt = np.array([np.cos(np.radians(30.0)), 0.0, np.sin(np.radians(30.0))])
    panel = Panel(
        np.array([-2.2, -0.7, 4.2]),
        tilt,
        np.array([0.0, 1.0, 0.0]),
        _texture(rng, round(1.5 / TEXEL) + 1, round(1.4 / TEXEL) + 1),
    )
    return Room(atlas, tuple(tiles), panel)


def render(scene: Room, camera: Camera, pose: Rigid, supersample: int = 1) -> U8:
    """The grey image ``camera`` sees at ``pose`` (``T_CL``) from inside the room."""
    s = supersample
    w, h = camera.width * s, camera.height * s
    cx, cy = (camera.cx + 0.5) * s - 0.5, (camera.cy + 0.5) * s - 0.5
    v, u = np.mgrid[0:h, 0:w].astype(np.float32)
    x, y = (
        (u - np.float32(cx)) / np.float32(camera.fx * s),
        (v - np.float32(cy)) / np.float32(camera.fy * s),
    )
    r = [[float(value) for value in row] for row in pose.R.T]  # camera -> room
    # Room-frame ray directions with unit optical-axis depth: a hit's parameter is its depth.
    d = [r[k][0] * x + r[k][1] * y + r[k][2] for k in range(3)]
    c = [float(value) for value in pose.origin_in_target()]
    # The walls: the ray leaves the box through the face of the axis it reaches first.
    positive = [d[k] > 0 for k in range(3)]
    exits = []
    for k in range(3):
        bound = np.where(positive[k], np.float32(ROOM_HIGH[k]), np.float32(ROOM_LOW[k]))
        with np.errstate(divide="ignore"):
            exits.append((bound - np.float32(c[k])) / d[k])
    depth = np.minimum(np.minimum(exits[0], exits[1]), exits[2])
    on_x = exits[0] == depth
    on_y = ~on_x & (exits[1] == depth)
    face = np.where(on_x, positive[0], np.where(on_y, 2 + positive[1], 4 + positive[2]))
    # Texel coordinates in the face (_FACE_AXES): columns along z on the x walls, x elsewhere;
    # rows along z on the floor and ceiling, y elsewhere.
    low = [np.float32(value) for value in ROOM_LOW]
    along_z = (c[2] - low[2] + depth * d[2]) / TEXEL
    map_x = np.where(on_x, along_z, (c[0] - low[0] + depth * d[0]) / TEXEL)
    map_y = np.where(on_y, along_z, (c[1] - low[1] + depth * d[1]) / TEXEL)
    tiles = np.asarray(scene.tiles, np.float32)[face]
    map_x = np.clip(map_x, 0, tiles[..., 2] - 1) + tiles[..., 0]
    map_y = np.clip(map_y, 0, tiles[..., 3] - 1) + tiles[..., 1]
    grey = cv2.remap(scene.atlas, map_x, map_y, cv2.INTER_LINEAR)
    # The panel, where it is nearer than the wall behind it.
    panel = scene.panel
    n = np.cross(panel.u, panel.v)
    offset = [c[k] - float(panel.origin[k]) for k in range(3)]
    denominator = d[0] * float(n[0]) + d[1] * float(n[1]) + d[2] * float(n[2])
    with np.errstate(divide="ignore", invalid="ignore"):
        lam = -float(np.dot(offset, n)) / denominator
    rel = [offset[k] + lam * d[k] for k in range(3)]
    a = sum(rel[k] * float(panel.u[k]) for k in range(3)) / TEXEL
    b = sum(rel[k] * float(panel.v[k]) for k in range(3)) / TEXEL
    rows, cols = panel.texture.shape
    hit = (lam > 0.05) & (lam < depth) & (a >= 0) & (a <= cols - 1) & (b >= 0) & (b <= rows - 1)
    if np.any(hit):
        sample = cv2.remap(
            panel.texture,
            np.where(hit, a, 0.0).astype(np.float32),
            np.where(hit, b, 0.0).astype(np.float32),
            cv2.INTER_LINEAR,
        )
        grey = np.where(hit, sample, grey)
    if s > 1:
        grey = cv2.resize(grey, (camera.width, camera.height), interpolation=cv2.INTER_AREA)
    return np.clip(np.round(grey), 0, 255).astype(np.uint8)


def trajectory(count: int) -> list[Rigid]:
    """A smooth walk forward and sideways with yaw, pitch and roll: ``T_CL`` per frame."""
    poses = []
    for i in range(count):
        s = i / max(count - 1, 1)
        centre = np.array(
            [1.2 * np.sin(np.pi * s), 0.12 * np.sin(2.0 * np.pi * s), -0.5 + 2.4 * s], np.float64
        )
        yaw = np.radians(11.0) * np.sin(2.0 * np.pi * s)
        pitch = np.radians(4.0) * np.sin(np.pi * s + 0.3)
        roll = np.radians(2.5) * np.sin(3.0 * np.pi * s)
        camera_to_room = (
            rotation_from_vector([0.0, yaw, 0.0])
            @ rotation_from_vector([pitch, 0.0, 0.0])
            @ rotation_from_vector([0.0, 0.0, roll])
        )
        rotation = camera_to_room.T
        poses.append(Rigid(LOCAL_FRAME_ID, i, rotation, -rotation @ centre))
    return poses


@dataclass(frozen=True)
class Sequence:
    camera: Camera
    images: list[U8]
    poses: list[Rigid]  # T_CL of each frame, frame id = index

    @property
    def centres(self) -> F64:
        return np.stack([pose.origin_in_target() for pose in self.poses])


def render_sequence(
    count: int = 120, hfov_deg: float = HFOV_DEG, *, seed: int = 3, supersample: int = 1
) -> Sequence:
    camera = camera_for(hfov_deg)
    scene = room(seed)
    poses = trajectory(count)
    images = [render(scene, camera, pose, supersample) for pose in poses]
    return Sequence(camera, images, poses)


def write_video(path: Path, images: list[U8], fps: int = FPS, crf: int = 10) -> None:
    """Encode grey frames as H.264 (yuv420p), as a phone would hand them over."""
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=Fraction(fps, 1))
        stream.width, stream.height = images[0].shape[1], images[0].shape[0]
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": str(crf), "preset": "veryfast"}
        for image in images:
            frame = av.VideoFrame.from_ndarray(image, format="gray").reformat(format="yuv420p")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)


def umeyama(source: F64, target: F64) -> tuple[float, F64, F64]:
    """The similarity ``target ~ s R source + t`` of least squares (Umeyama 1991)."""
    mu_s, mu_t = source.mean(axis=0), target.mean(axis=0)
    a, b = source - mu_s, target - mu_t
    covariance = b.T @ a / source.shape[0]
    u, singular, vt = np.linalg.svd(covariance)
    sign = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[2, 2] = -1.0
    rotation = np.asarray(u @ sign @ vt, np.float64)
    scale = float(np.trace(np.diag(singular) @ sign) / np.mean(np.sum(a * a, axis=1)))
    return scale, rotation, np.asarray(mu_t - scale * rotation @ mu_s, np.float64)


def absolute_trajectory_error(estimate: F64, truth: F64) -> tuple[float, F64]:
    """RMS centre error after the best Sim(3) alignment, and the aligned estimate."""
    scale, rotation, translation = umeyama(estimate, truth)
    aligned = np.asarray(scale * estimate @ rotation.T + translation, np.float64)
    return float(np.sqrt(np.mean(np.sum((aligned - truth) ** 2, axis=1)))), aligned


def path_length(centres: F64) -> float:
    return float(np.sum(np.linalg.norm(np.diff(centres, axis=0), axis=1)))
