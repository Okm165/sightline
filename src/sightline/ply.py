"""Binary little-endian PLY: the format the dense surface, landmarks and explorer share.

A run's dense surface is built one field per segment, each already in the output frame;
:func:`union` joins them into the one ``surface.ply``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

VERTEX = np.dtype(
    [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")]
)
FACE = np.dtype([("n", "u1"), ("v", "<i4", (3,))])


FACE = np.dtype([("n", "u1"), ("v", "<i4", (3,))])

_PLY_TYPES = {
    "float": "<f4",
    "double": "<f8",
    "int": "<i4",
    "uint": "<u4",
    "short": "<i2",
    "ushort": "<u2",
    "char": "i1",
    "uchar": "u1",
}


def read_ply(path: str | Path, count_cap: int = 60_000_000) -> dict[str, Any]:
    """``{"xyz": (n,3) float32, "rgb": (n,3) uint8, "faces": (m,3) int32 | None}``.

    Binary little-endian PLY whose vertex element starts with float x/y/z; the remaining
    properties are read as the header lists them, so both layouts sightline writes are
    read back correctly - the dense surface's ``x y z red green blue`` and the sparse
    landmarks' ``x y z segment:int sigma:float``.  A landmark file read with the surface
    dtype reads its int segment as float bytes: 1e38-scale garbage that made every viewer
    of a landmarks.ply look degenerate.  Colour comes from rgb when the file has it, else
    from the segment index, else grey.
    """
    with open(path, "rb") as f:
        header: list[bytes] = []
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"{path}: truncated PLY header")
            header.append(line)
            if line.strip() == b"end_header":
                break
        if not any(b"binary_little_endian" in line for line in header[:2]):
            raise ValueError(f"{path}: only binary_little_endian PLY is supported")
        count = 0
        props: list[tuple[str, str]] = []
        current = ""
        for raw in header:
            parts = raw.decode(errors="replace").split()
            if parts[:1] == ["element"]:
                current = parts[1]
                if current == "vertex":
                    declared = int(parts[2])
                    count = min(declared, count_cap)
            elif parts[:1] == ["property"] and current == "vertex":
                props.append((parts[2], parts[1]))
        if not count or not props:
            raise ValueError(f"{path}: no vertex element with properties")
        unknown = [t for _name, t in props if t not in _PLY_TYPES]
        if unknown:
            raise ValueError(f"{path}: unsupported property types {unknown}")
        body = np.fromfile(f, dtype=np.dtype([(n, _PLY_TYPES[t]) for n, t in props]), count=count)
        xyz = np.stack([body["x"], body["y"], body["z"]], axis=1).astype(np.float32)
        if {"red", "green", "blue"} <= set(body.dtype.names or ()):
            rgb = np.stack([body["red"], body["green"], body["blue"]], axis=1)
        elif "segment" in (body.dtype.names or ()):
            palette = np.array(
                [
                    (76, 120, 168),
                    (245, 133, 24),
                    (228, 87, 86),
                    (114, 183, 178),
                    (84, 162, 75),
                    (178, 121, 162),
                    (255, 157, 166),
                    (157, 117, 93),
                ],
                np.uint8,
            )
            rgb = palette[body["segment"].astype(np.int64) % len(palette)]
        else:
            rgb = np.full((len(body), 3), 180, np.uint8)
        faces = None
        face_lines = [ln for ln in header if b"element face" in ln]
        if face_lines:
            face_count = int(face_lines[0].split()[2])
            face_rows = np.fromfile(f, dtype=FACE, count=face_count)
            faces = (
                face_rows["v"].astype(np.int32) if len(face_rows) else np.zeros((0, 3), np.int32)
            )
        return {
            "xyz": xyz,
            "rgb": rgb,
            "faces": faces,
            "vertex_count": declared,
        }


def write_ply(
    path: str | Path,
    xyz: ArrayLike,
    rgb: ArrayLike | None = None,
    faces: ArrayLike | None = None,
) -> int:
    """Write vertices (+ optional triangles); grey when ``rgb`` is absent.  Returns vertices."""
    vertices = np.asarray(xyz, np.float32).reshape(-1, 3)
    colour = (
        np.asarray(rgb, np.uint8).reshape(-1, 3)
        if rgb is not None
        else np.full((len(vertices), 3), 180, np.uint8)
    )
    triangles = None if faces is None else np.asarray(faces, np.int32).reshape(-1, 3)
    # A non-finite vertex is a corrupt record: it turns every reader into a 1e38/NaN smear
    # (a landmark file read with the wrong layout did this).  Drop it, and the triangles that
    # used it, by index remap.
    if len(vertices):
        keep = np.all(np.isfinite(vertices), axis=1)
        if not keep.all():
            remap = np.full(keep.size, -1, np.int32)
            remap[keep] = np.arange(int(np.count_nonzero(keep)), dtype=np.int32)
            vertices, colour = vertices[keep], colour[keep]
            if triangles is not None and len(triangles):
                triangles = remap[triangles[keep[triangles].all(axis=1)]]
    header = [
        "ply",
        "format binary_little_endian 1.0",
        "comment sightline dense surface",
        f"element vertex {len(vertices)}",
        "property float x",
        "property float y",
        "property float z",
        "property uchar red",
        "property uchar green",
        "property uchar blue",
    ]
    if triangles is not None:
        header += [f"element face {len(triangles)}", "property list uchar int vertex_indices"]
    header.append("end_header")
    rows = np.empty(len(vertices), VERTEX)
    rows["x"], rows["y"], rows["z"] = vertices.T
    rows["red"], rows["green"], rows["blue"] = colour.T
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("wb") as out:
        out.write(("\n".join(header) + "\n").encode("ascii"))
        out.write(rows.tobytes())
        if triangles is not None and len(triangles):
            faces_out = np.empty(len(triangles), FACE)
            faces_out["n"] = 3
            faces_out["v"] = triangles
            out.write(faces_out.tobytes())
    return len(vertices)


def union(parts: list[dict[str, Any]]) -> dict[str, Any]:
    """Concatenate meshes, offsetting each part's face indices."""
    xyz = np.concatenate([p["xyz"] for p in parts]) if parts else np.zeros((0, 3), np.float32)
    rgb = np.concatenate([p["rgb"] for p in parts]) if parts else np.zeros((0, 3), np.uint8)
    faces: list[NDArray[np.int32]] = []
    offset = 0
    for part in parts:
        if part.get("faces") is not None and len(part["faces"]):
            faces.append(np.asarray(part["faces"], np.int32) + offset)
        offset += len(part["xyz"])
    return {
        "xyz": xyz,
        "rgb": rgb,
        "faces": np.concatenate(faces) if faces else np.zeros((0, 3), np.int32),
    }
