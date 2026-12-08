"""Dense surface mapping on synthetic textured planes rendered from known poses."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt
import pytest

torch = pytest.importorskip("torch")

from sightline import surface  # noqa: E402
from sightline.surface import SurfaceMapper, SurfaceSettings  # noqa: E402

F64 = npt.NDArray[np.float64]
WIDTH, HEIGHT = 320, 240
FOCAL = 260.0
K = np.array([[FOCAL, 0.0, 159.5], [0.0, FOCAL, 119.5], [0.0, 0.0, 1.0]])
DEPTH_RANGE = (1.0, 6.5)
LAG = 2  # keyframes added after one before it is committed


@dataclass(frozen=True)
class Plane:
    """A textured rectangle: origin corner, unit edge directions, texture (rows along ``v``)."""

    origin: F64
    u: F64
    v: F64
    texture: npt.NDArray[np.float32]
    texel: float

    @property
    def normal(self) -> F64:
        return np.cross(self.u, self.v)

    def distance(self, points: F64) -> F64:
        """Distance of points (N, 3) to the rectangle's plane, inf off the rectangle."""
        rel = points - self.origin
        a, b = rel @ self.u / self.texel, rel @ self.v / self.texel
        rows, cols = self.texture.shape
        on = (a > -2) & (a < cols + 1) & (b > -2) & (b < rows + 1)
        return np.where(on, np.abs(rel @ self.normal), np.inf)


def _texture(rng: np.random.Generator, rows: int, cols: int) -> npt.NDArray[np.float32]:
    fine = cv2.GaussianBlur(rng.normal(size=(rows, cols)).astype(np.float32), (0, 0), 1.5)
    coarse = cv2.GaussianBlur(rng.normal(size=(rows, cols)).astype(np.float32), (0, 0), 6.0)
    tex = fine / fine.std() + 0.5 * coarse / coarse.std()
    return np.clip(128.0 + 40.0 * tex, 0, 255).astype(np.float32)


def scene(seed: int = 7) -> list[Plane]:
    """A back wall, a floor and a tilted panel in front of the wall (occlusions)."""
    rng = np.random.default_rng(seed)
    texel = 0.015
    angle = np.radians(35.0)
    tilted = np.array([np.cos(angle), 0.0, np.sin(angle)])
    down = np.array([0.0, 1.0, 0.0])
    planes = []
    for origin, u, v, size in (
        ((-5.0, -3.5, 6.0), (1.0, 0.0, 0.0), down, (10.0, 7.0)),
        ((-5.0, 1.4, 1.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (10.0, 5.0)),
        (np.array([-0.6, -0.2, 3.2]) - 0.8 * tilted - 0.8 * down, tilted, down, (1.6, 1.6)),
    ):
        cols, rows = round(size[0] / texel), round(size[1] / texel)
        planes.append(
            Plane(
                np.asarray(origin, np.float64),
                np.asarray(u, np.float64),
                np.asarray(v, np.float64),
                _texture(rng, rows, cols),
                texel,
            )
        )
    return planes


def render(
    planes: list[Plane], pose_cw: F64, supersample: int = 2
) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.float32]]:
    """Grey image (supersampled, area-averaged) and depth (inf where nothing is hit)."""

    def trace(scale: int) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float64]]:
        w, h = WIDTH * scale, HEIGHT * scale
        fx, cx, cy = FOCAL * scale, (K[0, 2] + 0.5) * scale - 0.5, (K[1, 2] + 0.5) * scale - 0.5
        v, u = np.mgrid[0:h, 0:w].astype(np.float64)
        rays = np.stack(((u - cx) / fx, (v - cy) / fx, np.ones_like(u)), -1) @ pose_cw[:3, :3]
        centre = -pose_cw[:3, :3].T @ pose_cw[:3, 3]
        depth = np.full((h, w), np.inf)
        grey = np.zeros((h, w), np.float32)
        for plane in planes:
            with np.errstate(divide="ignore", invalid="ignore"):
                lam = ((plane.origin - centre) @ plane.normal) / (rays @ plane.normal)
            rel = centre + lam[..., None] * rays - plane.origin
            a, b = rel @ plane.u / plane.texel, rel @ plane.v / plane.texel
            rows, cols = plane.texture.shape
            hit = (lam > 0.05) & (lam < depth) & (a >= 0) & (a <= cols - 1)
            hit &= (b >= 0) & (b <= rows - 1)
            sample = cv2.remap(
                plane.texture, a.astype(np.float32), b.astype(np.float32), cv2.INTER_LINEAR
            )
            depth = np.where(hit, lam, depth)
            grey = np.where(hit, sample, grey)
        return grey, depth

    fine, _ = trace(supersample)
    image = cv2.resize(fine, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    _, depth = trace(1)
    return np.clip(np.round(image), 0, 255).astype(np.uint8), depth.astype(np.float32)


def poses(count: int = 9) -> list[F64]:
    """A sideways sweep with a little forward drift and yaw."""
    out = []
    for i in range(count):
        s = i - (count - 1) / 2
        yaw = np.radians(0.6 * s)
        rotation = np.array(
            [[np.cos(yaw), 0.0, -np.sin(yaw)], [0.0, 1.0, 0.0], [np.sin(yaw), 0.0, np.cos(yaw)]]
        )
        centre = np.array([0.1 * s, 0.02 * np.sin(i), 0.03 * s])
        pose = np.eye(4)
        pose[:3, :3] = rotation
        pose[:3, 3] = -rotation @ centre
        out.append(pose)
    return out


def _mapper(
    planes: int = 48, sources: int = 4, max_voxels: int = 30_000_000, device: str = "cpu"
) -> SurfaceMapper:
    settings = replace(
        SurfaceSettings(),
        max_size=WIDTH,
        planes=planes,
        sources=sources,
        voxels_per_depth=100,
        max_voxels=max_voxels,
    )
    return SurfaceMapper(K[0, 0], K[1, 1], K[0, 2], K[1, 2], WIDTH, HEIGHT, settings, device)


@pytest.fixture(scope="module")
def mapped() -> tuple[SurfaceMapper, list[Plane], dict[int, npt.NDArray[np.float32]], list[F64]]:
    planes = scene()
    path = poses()
    mapper = _mapper()
    depths: dict[int, npt.NDArray[np.float32]] = {}
    for i, pose in enumerate(path):
        image, _ = render(planes, pose)
        mapper.add_keyframe(i, image, pose, DEPTH_RANGE)
        if i >= LAG:
            stats = mapper.commit(i - LAG)
            assert stats["committed"] == 1.0
            depth = mapper.depth_map(i - LAG)
            assert depth is not None
            depths[i - LAG] = depth
    mapper.finish()
    return mapper, planes, depths, path


def test_depth_is_accurate_on_textured_pixels(
    mapped: tuple[SurfaceMapper, list[Plane], dict[int, npt.NDArray[np.float32]], list[F64]],
) -> None:
    mapper, planes, depths, path = mapped
    assert mapper.width == WIDTH and mapper.height == HEIGHT
    for frame in (2, 4):
        _, truth = render(planes, path[frame], supersample=1)
        depth = depths[frame]
        valid = depth > 0
        assert valid.mean() > 0.5
        error = np.abs(depth[valid] - truth[valid]) / truth[valid]
        assert np.median(error) < 0.01
        assert np.mean(error < 0.05) > 0.97


def test_fused_surface_lies_on_the_planes(
    mapped: tuple[SurfaceMapper, list[Plane], dict[int, npt.NDArray[np.float32]], list[F64]],
) -> None:
    mapper, planes, _, _ = mapped
    points, grey = mapper.points()
    assert points.dtype == np.float32 and grey.dtype == np.uint8
    assert len(points) == len(grey) > 5000
    size = mapper.stats()["voxel_size"]
    distance = np.min([plane.distance(points.astype(np.float64)) for plane in planes], axis=0)
    assert np.median(distance) < 2.0 * size
    assert np.mean(distance < 2.0 * size) > 0.9
    # The texture's grey levels come through.
    assert 90 < np.median(grey) < 170


def test_mesh_faces_the_cameras_and_saves_as_ply(
    mapped: tuple[SurfaceMapper, list[Plane], dict[int, npt.NDArray[np.float32]], list[F64]],
    tmp_path: Path,
) -> None:
    mapper, _, _, path = mapped
    vertices, triangles, grey = mapper.mesh()
    assert triangles.dtype == np.int32 and triangles.shape[1] == 3 and len(triangles) > 5000
    assert triangles.min() >= 0 and triangles.max() < len(vertices) == len(grey)
    corners = vertices[triangles].astype(np.float64)
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    area = np.linalg.norm(normal, axis=1)
    centre = -path[4][:3, :3].T @ path[4][:3, 3]
    facing = np.einsum("ij,ij->i", normal, centre - corners.mean(1)) > 0
    # By area: surface nets leaves some zero-area and folded slivers on noisy surfaces.
    assert area[facing].sum() > 0.95 * area.sum()

    count = mapper.save_ply(tmp_path / "surface.ply")
    assert count == len(triangles)
    data = (tmp_path / "surface.ply").read_bytes()
    header, body = data.split(b"end_header\n", 1)
    assert b"binary_little_endian" in header
    assert f"element vertex {len(vertices)}".encode() in header
    assert f"element face {len(triangles)}".encode() in header
    assert len(body) == 15 * len(vertices) + 13 * len(triangles)
    assert mapper.save_ply(tmp_path / "points.ply", mesh=False) == len(mapper.points()[0])


def test_ring_stays_bounded_and_finish_commits_everything() -> None:
    planes = scene()
    path = poses(9)
    mapper = _mapper(planes=16, sources=2)
    images = [render(planes, pose)[0] for pose in path]
    for i, (image, pose) in enumerate(zip(images, path, strict=True)):
        mapper.add_keyframe(i, image, pose, None if i else DEPTH_RANGE)
    assert mapper.stats()["pending"] == len(path)
    assert mapper.commit(99)["committed"] == 0.0
    assert mapper.commit(0)["committed"] == 1.0
    assert mapper.commit(0)["committed"] == 0.0
    mapper.finish()
    stats = mapper.stats()
    assert stats["pending"] == 0 and stats["committed"] == len(path)
    assert stats["ring"] <= 2  # committed keyframes beyond ``sources`` are evicted
    assert stats["voxels"] > 0
    with pytest.raises(ValueError):
        mapper.add_keyframe(100, images[0][:10], path[0], None)

    mapper.release()
    released = mapper.stats()
    assert released["voxels"] == 0 and released["ring"] == 0 and released["held_mb"] == 0
    assert len(mapper.points()[0]) == 0
    mapper.add_keyframe(0, images[0], path[0], DEPTH_RANGE)  # usable again, as a new map
    assert mapper.stats()["pending"] == 1


def test_voxel_cap_prunes_the_least_observed() -> None:
    planes = scene()
    path = poses(5)
    mapper = _mapper(planes=16, sources=2, max_voxels=20_000)
    for i, pose in enumerate(path):
        mapper.add_keyframe(i, render(planes, pose)[0], pose, DEPTH_RANGE)
    mapper.finish()
    stats = mapper.stats()
    assert stats["pruned"] > 0 and 0 < stats["voxels"] <= 20_000
    keys = mapper._keys
    assert bool((keys[1:] > keys[:-1]).all())  # still sorted and unique
    assert len(mapper.points()[0]) > 0


def test_streaming_sweep_matches_a_dense_cost_volume() -> None:
    """The plane-by-plane winner-take-all equals the dense (planes, H, W) computation."""
    planes, sources, h, w = 37, 2, 17, 19  # not a multiple of the fold's chunk
    generator = torch.Generator().manual_seed(3)
    bowl = (torch.linspace(-1, 1, planes)[:, None, None, None] - 0.3) ** 2
    costs = (0.6 * bowl + 1.4 * torch.rand((planes, sources, h, w), generator=generator)).half()
    keep = (sources + 1) // 2
    inverse0, step = 2.0, -0.05
    settings = replace(SurfaceSettings(), sources=sources, planes=planes)
    mapper = SurfaceMapper(10.0, 10.0, 9.0, 8.0, w, h, settings, "cpu")
    state = mapper._fresh_state()
    spare = [torch.empty_like(t) for t in state]
    chunk = surface.CHUNK_PLANES
    buffer = torch.full((chunk, sources, h, w), 2.0, dtype=torch.float16)
    for first in range(0, math.ceil((planes + 1) / chunk) * chunk, chunk):
        n = max(0, min(chunk, planes - first))
        buffer[:n] = costs[first : first + n]
        surface._sweep_step(
            buffer,
            torch.tensor(first, dtype=torch.int32),
            torch.tensor(planes),
            torch.tensor(keep),
            state,
            spare,
        )
        state, spare = spare, state
    interior = torch.ones((h, w), dtype=torch.bool)
    ok, depth = surface._sweep_result(
        state, torch.tensor(inverse0), torch.tensor(step), planes, torch.ones(h, w), interior
    )

    total = costs.float().topk(keep, dim=1, largest=False).values.mean(1)
    best_cost, best = total.min(0)
    below = total.gather(0, (best - 1).clamp_min(0)[None])[0]
    above = total.gather(0, (best + 1).clamp_max(planes - 1)[None])[0]
    curve = below - 2.0 * best_cost + above
    offset = torch.where(curve > 1e-6, 0.5 * (below - above) / curve.clamp_min(1e-6), 0.0)
    rho = inverse0 + (best + offset.clamp(-0.5, 0.5)) * step
    padded = torch.nn.functional.pad(total[None, None], (0, 0, 0, 0, 1, 1), value=math.inf)[0, 0]
    minimum = (total < padded[:-2]) & (total <= padded[2:])
    minimum &= (torch.arange(planes)[:, None, None] - best[None]).abs() > 2
    second = torch.where(minimum, total, math.inf).min(0).values
    expected = (
        (best > 0)
        & (best < planes - 1)
        & (best_cost < surface.MAX_COST)
        & (best_cost < surface.MAX_AMBIGUITY * second)
        & (rho > 0)
    )
    assert torch.equal(state[5].long(), best)
    assert torch.equal(ok, expected) and 0 < int(ok.sum()) < h * w
    assert torch.allclose(depth[ok], 1.0 / rho[ok], rtol=1e-6)
    own = torch.stack(state[6 + 2 * surface.MINIMA :]).float()
    assert torch.equal(own, costs.float().gather(0, best[None, None].expand(1, sources, h, w))[0])


def test_an_out_of_memory_error_loses_one_keyframe_only(monkeypatch: pytest.MonkeyPatch) -> None:
    planes = scene()
    path = poses(7)
    mapper = _mapper(planes=16, sources=2)
    for i, pose in enumerate(path):
        mapper.add_keyframe(i, render(planes, pose)[0], pose, DEPTH_RANGE)
    assert mapper.commit(0)["committed"] == 1.0
    voxels = mapper.stats()["voxels"]

    def out_of_memory(*args: Any, **kwargs: Any) -> None:
        raise torch.OutOfMemoryError("simulated")

    for method in ("_merge", "_reference"):  # in the fusion, in the sweep
        with monkeypatch.context() as patch:
            patch.setattr(SurfaceMapper, method, out_of_memory)
            with pytest.raises(torch.OutOfMemoryError):
                mapper.commit(1 if method == "_merge" else 2)
    assert mapper.commit(1)["committed"] == 0.0  # lost, not retried
    fields = (mapper._keys, mapper._tsdf, mapper._weight, mapper._grey)
    assert len({int(f.numel()) for f in fields}) == 1 and mapper.stats()["voxels"] == voxels
    for i in range(3, len(path)):
        assert mapper.commit(i)["committed"] == 1.0
    mapper.finish()
    assert mapper.stats()["voxels"] > voxels and len(mapper.points()[0]) > 1000


def test_commits_wait_for_the_compiled_kernels_then_catch_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    planes = scene()
    path = poses(9)
    mapper = _mapper(planes=16, sources=2)
    compiling = {"now": True}
    monkeypatch.setattr(surface._COMPILER, "compiling", lambda key: compiling["now"])
    monkeypatch.setattr(surface._COMPILER, "request", lambda key, warm: None)
    mapper._compile = True  # as on a GPU whose kernels are being compiled
    for i, pose in enumerate(path):
        mapper.add_keyframe(i, render(planes, pose)[0], pose, DEPTH_RANGE)
    for frame in range(4):
        stats = mapper.commit(frame)
        assert stats["committed"] == 0.0 and stats["deferred"] == frame + 1
    compiling["now"] = False
    stats = mapper.commit(4)  # the oldest held-back keyframe and one more
    assert stats["committed"] == 2.0 and stats["deferred"] == 3.0
    assert mapper.depth_map(0) is not None and mapper.depth_map(2) is None
    mapper.finish()
    assert mapper.stats()["committed"] == len(path) and mapper.stats()["pending"] == 0


def test_commit_and_finish_report_each_keyframe() -> None:
    planes = scene()
    path = poses(6)
    mapper = _mapper(planes=16, sources=2)
    for i, pose in enumerate(path):
        mapper.add_keyframe(i, render(planes, pose)[0], pose, DEPTH_RANGE)
    stats = mapper.commit(0)
    (record,) = stats["commits"]
    assert set(record) == {
        "frame",
        "valid_share",
        "sweep_share",
        "consistent_share",
        "near",
        "far",
        "depth_ms",
        "fuse_ms",
        "voxels",
        "compiled",
    }
    assert record["frame"] == stats["frame"] == 0.0 and record["compiled"] == 0.0
    assert record["valid_share"] == stats["depth_valid_share"] > 0.2
    assert mapper.commit(0)["commits"] == []
    assert [r["frame"] for r in mapper.finish()] == [1.0, 2.0, 3.0, 4.0, 5.0]
    assert mapper.finish() == []
    assert not mapper.wait_for_kernels(0.1)  # on the CPU the kernels run eagerly


@pytest.mark.skipif(
    not torch.cuda.is_available() or os.environ.get("SIGHTLINE_TEST_GPU") != "1",
    reason="GPU test (compiles kernels, up to a minute): set SIGHTLINE_TEST_GPU=1",
)
def test_compiled_kernels_match_the_eager_ones(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SIGHTLINE_SURFACE_COMPILE", "0")  # no background build: this thread's
    planes = scene()
    path = poses(5)
    images = [render(planes, pose)[0] for pose in path]
    depths = []
    for device in ("cuda", "cpu"):
        mapper = _mapper(device=device)
        if device == "cuda":
            mapper._force_compiled = True  # compile now, in this thread
        for i, (image, pose) in enumerate(zip(images, path, strict=True)):
            mapper.add_keyframe(i, image, pose, DEPTH_RANGE)
        mapper.commit(1)
        assert mapper.commit(2)["compiled"] == float(device == "cuda")
        depths.append(mapper.depth_map(2))
        mapper.release()
    gpu, cpu = depths
    assert gpu is not None and cpu is not None
    both = (gpu > 0) & (cpu > 0)
    assert both.sum() > 0.97 * max((gpu > 0).sum(), (cpu > 0).sum())
    assert np.median(np.abs(gpu[both] - cpu[both]) / cpu[both]) < 1e-3
