"""The surface explorer: PLY loading, path overlay, and view construction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sightline import explore


def _write_ply(path: Path, xyz: list[tuple[float, float, float]], faces: bool = False) -> None:
    header = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {len(xyz)}",
        "property float x",
        "property float y",
        "property float z",
        "property uchar red",
        "property uchar green",
        "property uchar blue",
    ]
    if faces:
        header += ["element face 1", "property list uchar int vertex_indices"]
    header += ["end_header"]
    body = np.array(
        [(x, y, z, 255, 0, 0) for x, y, z in xyz],
        dtype=np.dtype(
            [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")]
        ),
    )
    with open(path, "wb") as f:
        f.write(("\n".join(header) + "\n").encode())
        f.write(body.tobytes())
        if faces:
            f.write(bytes([3, 0, 1, 2]))


def test_read_ply_gives_vertices_and_colours(tmp_path: Path) -> None:
    ply = tmp_path / "surface.ply"
    _write_ply(ply, [(1, 2, 3), (4, 5, 6)])
    surface = explore.read_ply(ply)
    assert surface["xyz"].shape == (2, 3)
    assert np.allclose(surface["xyz"][1], (4, 5, 6))
    assert surface["rgb"][0, 0] == 255


def test_find_surface_prefers_the_ply_and_errors_on_missing(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    with pytest.raises(FileNotFoundError):
        explore.find_surface(run)
    _write_ply(run / "surface.ply", [(0, 0, 0)])
    assert explore.find_surface(run) == run / "surface.ply"
    other = tmp_path / "other.ply"
    _write_ply(other, [(0, 0, 0)])
    assert explore.find_surface(other) == other


def test_the_camera_path_is_the_xyz_columns(tmp_path: Path) -> None:
    (tmp_path / "trajectory.tum").write_text(
        "# timestamp tx ty tz qx qy qz qw\n0 1 2 3 0 0 0 1\n1 4 5 6 0 0 0 1\n"
    )
    path = explore.read_path(tmp_path)
    assert path is not None and np.allclose(path, [(1, 2, 3), (4, 5, 6)])


def test_views_render_without_a_display(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MPLBACKEND", "Agg")
    ply = tmp_path / "surface.ply"
    _write_ply(ply, [(x * 0.1, y * 0.1, 0.0) for x in range(20) for y in range(20)])
    surface = explore.read_ply(ply)
    path = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 0.0]])
    for fig in (
        explore.orbit(surface, path, points=100),
        explore.flat(surface, path, view="top"),
        explore.flat(surface, path, view="oblique"),
    ):
        assert fig is not None
