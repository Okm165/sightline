#!/usr/bin/env python
"""Floor plan of a run: is the space it built a real one?

    just plan RUN [-o RUN/plan.png]

For a walking (hand-held) camera the vertical is the direction the camera path varies least
in; looking down it, the landmarks between floor and ceiling should draw the rooms' walls as
thin straight lines, at the sizes the video shows, and the path should run between them.
Each segment has its own colour (a segment no loop link placed sits where the camera was
last posed, at a guessed scale - it will look wrong, and that is the point).  The plot also
prints how thick the walls are: the spread of landmarks across the dominant wall directions.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sightline.ply import read_ply


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("run", type=Path)
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args()
    run = args.run
    path = np.loadtxt(run / "trajectory.tum", ndmin=2)[:, 1:4]
    data = read_ply(run / "landmarks.ply")
    points = np.asarray(data["xyz"], np.float64)
    import struct

    # the segment of each landmark (the PLY's int property), for the colours
    with open(run / "landmarks.ply", "rb") as f:
        while f.readline().strip() != b"end_header":
            pass
        raw = np.frombuffer(
            f.read(),
            np.dtype(
                [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("segment", "<i4"), ("sigma", "<f4")]
            ),
        )
    segment = raw["segment"].astype(int)
    del struct
    centre = np.median(path, axis=0)
    # Gravity: a hand-held camera is held upright, so the image's vertical axis (x in the
    # stored frame of a portrait video, y of a landscape one), averaged over the path, points
    # down.  The axis whose average is most consistent is the one; the path's own flattest
    # direction is the fallback (it is wrong when the camera is raised and lowered).
    q = np.loadtxt(run / "trajectory.tum", ndmin=2)[:, 4:8]
    x, y, z, w = q.T
    r = np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
            np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
            np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
        ],
        axis=1,
    )  # camera -> map; columns are the camera's axes in the map
    means = [r[:, :, k].mean(0) for k in (0, 1)]
    consistency = [float(np.linalg.norm(v)) for v in means]
    k = int(np.argmax(consistency))
    up = -means[k] / max(consistency[k], 1e-12)
    print(
        f"vertical from camera axis {'xy'[k]}: consistency {consistency[k]:.2f} "
        f"(other {consistency[1 - k]:.2f})"
    )
    axes = np.linalg.svd(np.eye(3) - np.outer(up, up))[0][:, :2].T
    axes = np.vstack([axes, up])
    height = (points - centre) @ up
    camera_height = (path - centre) @ up
    spread = np.percentile(np.abs(camera_height), 90) + 1e-9
    # Between floor and ceiling: the band around the camera's height, scaled by the scene.
    scene = np.percentile(np.linalg.norm(points - centre, axis=1), 50)
    band = np.abs(height) < max(0.25 * scene, 3 * spread)
    plane = axes[:2]
    xy = (points[band] - centre) @ plane.T
    cxy = (path - centre) @ plane.T
    lo = np.percentile(np.r_[xy, cxy], 1, axis=0)
    hi = np.percentile(np.r_[xy, cxy], 99, axis=0)
    fig, ax = plt.subplots(figsize=(12, 12 * (hi[1] - lo[1]) / max(hi[0] - lo[0], 1e-9) + 1))
    colours = plt.cm.tab10(np.arange(10))
    for s in np.unique(segment[band]):
        mine = segment[band] == s
        ax.scatter(
            xy[mine, 0], xy[mine, 1], s=0.3, color=colours[s % 10], alpha=0.5, label=f"segment {s}"
        )
    ax.plot(cxy[:, 0], cxy[:, 1], "k-", lw=0.7, label="camera path")
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_aspect("equal")
    ax.legend(markerscale=20, fontsize=8, loc="upper right")
    # Wall thickness: the dominant directions of the in-band points (a histogram of the
    # directions between near neighbours), and the spread across them.
    from scipy.spatial import cKDTree

    tree = cKDTree(xy)
    _, near = tree.query(xy, k=8)
    d = xy[near[:, 1:]] - xy[:, None]
    angle = np.mod(np.arctan2(d[..., 1], d[..., 0]), np.pi).ravel()
    histogram, edges = np.histogram(angle, bins=90, range=(0, np.pi))
    main_angle = edges[np.argmax(histogram)] + np.pi / 180
    across = np.array([-np.sin(main_angle), np.cos(main_angle)])
    # local thickness: residual of each point's neighbours across the wall direction
    local = np.abs(d.reshape(-1, 2) @ across)
    thickness = float(np.median(local)) / scene
    ax.set_title(
        f"{run}: {band.sum()} landmarks between floor and ceiling, "
        f"{len(np.unique(segment))} segment(s); wall thickness (neighbour spread across the "
        f"main wall direction) {thickness:.3f} of the scene depth"
    )
    out = args.output or run / "plan.png"
    fig.savefig(out, dpi=80, bbox_inches="tight")
    print(
        f"wrote {out}  (landmarks in band {band.sum()}, wall thickness {thickness:.4f} "
        f"of scene depth {scene:.3g})"
    )


if __name__ == "__main__":
    main()
