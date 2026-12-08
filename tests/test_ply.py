"""The shared PLY module: write/read round trip, transforms, union."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from sightline import ply


def test_write_read_round_trip_with_faces(tmp_path: Path) -> None:
    xyz = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0)], np.float32)
    rgb = np.array([(255, 0, 0), (0, 255, 0), (0, 0, 255)], np.uint8)
    faces = np.array([[0, 1, 2]], np.int32)
    path = tmp_path / "s.ply"
    assert ply.write_ply(path, xyz, rgb, faces) == 3
    back = ply.read_ply(path)
    assert np.allclose(back["xyz"], xyz)
    assert np.array_equal(back["rgb"], rgb)
    assert np.array_equal(back["faces"], faces)
    assert back["vertex_count"] == 3


def test_union_offsets_face_indices(tmp_path: Path) -> None:
    a = ply.read_ply(_write(tmp_path / "a.ply", 0))
    b = ply.read_ply(_write(tmp_path / "b.ply", 3))
    whole = ply.union([a, b])
    assert len(whole["xyz"]) == 6
    assert np.array_equal(whole["faces"][:1], [[0, 1, 2]])
    assert np.array_equal(whole["faces"][1:], [[3, 4, 5]])


def _write(path: Path, base: int) -> Path:
    xyz = np.array([(base, 0, 0), (base + 1, 0, 0), (base, 1, 0)], np.float32)
    ply.write_ply(path, xyz, faces=np.array([[0, 1, 2]], np.int32))
    return path


def _rotation(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def test_a_landmark_ply_is_read_by_its_own_layout(tmp_path: Path) -> None:
    """x y z segment:int sigma:float must not be read with the surface dtype.

    The surface dtype (x y z r g b) read a landmark file with the wrong stride and turned
    its int segment bytes into 1e38 floats - every landmark map.html looked degenerate.
    """
    path = tmp_path / "landmarks.ply"
    record = np.array(
        [(0.0, 0.0, 4.0, 0, 0.1), (1.0, 2.0, 5.0, 2, 0.2)],
        np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("segment", "<i4"), ("sigma", "<f4")]),
    )
    header = (
        "ply\nformat binary_little_endian 1.0\nelement vertex 2\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property int segment\nproperty float sigma\nend_header\n"
    )
    path.write_bytes(header.encode() + record.tobytes())
    back = ply.read_ply(path)
    assert np.allclose(back["xyz"], record[["x", "y", "z"]].tolist())
    assert back["vertex_count"] == 2
    assert back["rgb"].shape == (2, 3)


def test_the_writer_drops_nonfinite_vertices_and_their_faces(tmp_path: Path) -> None:
    """A NaN vertex is not a point; it and only the faces using it must go."""
    xyz = np.array([(0, 0, 0), (np.nan, 0, 0), (0, 1, 0), (1, 1, 0)], np.float32)
    faces = np.array([[0, 1, 2], [0, 2, 3]], np.int32)
    path = tmp_path / "s.ply"
    assert ply.write_ply(path, xyz, faces=faces) == 3
    back = ply.read_ply(path)
    assert len(back["xyz"]) == 3
    assert np.all(np.isfinite(back["xyz"]))
    # The face that used the dropped vertex is gone; the other is remapped, not offset.
    assert np.array_equal(back["faces"], [[0, 1, 2]])
