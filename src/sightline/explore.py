"""Interactive exploration of a run's dense surface.

``sightline explore RUN`` opens the surface.ply in a matplotlib window: drag rotates,
right-drag/scroll zooms.  The camera path from ``trajectory.tum`` is drawn through the
map, so what the odometry believed can be checked against what the surface says.
Top-down and oblique projections are the fast static views for orientation and reports.

The surface can be millions of vertices; views decimate to ``--points`` by stride.
"""

from __future__ import annotations

import argparse
import contextlib
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .ply import read_ply as read_ply


# ------------------------------------------------------------------------ the surface
def find_surfaces(
    run: str | Path, *, segment: str | int | None = None, every: bool = False
) -> list[tuple[str, Path]]:
    """The run's surface meshes as ``[(label, path)]``.

    A run with breaks writes ``surface.ply`` (the whole field) and one
    ``surface.seg<N>.ply`` per segment that finished - the house video's 16 files are where the
    mesh story actually is.  ``segment`` picks one (``10`` or ``"seg10"``), ``every``
    returns all of them, and the default is the combined ``surface.ply``.
    """
    path = Path(run)
    if path.suffix == ".ply":
        if not path.exists():
            raise FileNotFoundError(f"no such mesh: {path}")
        return [(path.stem, path)]
    if not path.is_dir():
        raise FileNotFoundError(f"no such run: {path}")
    if every:
        found = sorted(path.glob("surface.seg*.ply"), key=lambda p: int(p.stem.split("seg")[-1]))
        if found:
            return [(p.stem.replace("surface.", ""), p) for p in found]
    if segment is not None:
        number = int(str(segment).removeprefix("seg"))
        chosen = path / f"surface.seg{number}.ply"
        if not chosen.exists():
            raise FileNotFoundError(f"{path} has no surface.seg{number}.ply")
        return [(f"seg{number}", chosen)]
    combined = path / "surface.ply"
    if combined.exists():
        return [("surface", combined)]
    raise FileNotFoundError(
        f"{path} has no surface*.ply (dense mapping disabled, or every segment failed?)"
    )


def _segment_count(run: str | Path) -> int:
    """The run's segment count from run.json (1 when unknown or a bare .ply)."""
    meta = Path(run) / "run.json"
    if not meta.exists():
        return 1
    try:
        import json

        summary = json.loads(meta.read_text()).get("summary", {})
        return int(summary.get("segments") or 1)
    except (ValueError, OSError, TypeError):
        return 1


def find_surface(run: str | Path) -> Path:
    """The run's combined surface mesh (kept for callers that want one path)."""
    return find_surfaces(run)[0][1]


def read_path(run: str | Path) -> NDArray[np.float64] | None:
    """The camera path from ``trajectory.tum`` (t x y z qx qy qz qw), or None."""
    tum = Path(run) / "trajectory.tum"
    if not tum.exists():
        return None
    rows = [
        [float(x) for x in line.split()]
        for line in tum.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]
    if not rows:
        return None
    path = np.array([row[1:4] for row in rows])
    path = path[np.all(np.isfinite(path), axis=1)]
    return path if len(path) else None


# ------------------------------------------------------------------------------ views
def _robust_box(
    arrays: list[NDArray[np.floating]],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The 0.5-99.5 percentile box over everything drawn, padded 5 %.

    A few far-flung landmarks (a degenerate triangulation sits 1e5-1e6 units from a scene
    whose p50 depth is 4) stretch a min/max-framed view into a smear in which the map is
    invisible, so both views frame and clip on this box instead - and report what fell
    outside rather than hiding it.
    """
    stacked = np.concatenate([np.asarray(a, np.float64).reshape(-1, 3) for a in arrays], axis=0)
    stacked = stacked[np.all(np.isfinite(stacked), axis=1)]
    lo = np.percentile(stacked, 0.5, axis=0)
    hi = np.percentile(stacked, 99.5, axis=0)
    span = np.maximum(hi - lo, 1e-9)
    return lo - 0.05 * span, hi + 0.05 * span


def overview(
    surfaces: list[tuple[str, dict[str, Any]]],
    path: NDArray[np.float64] | None,
    *,
    view: str = "orbit",
    points: int = 400_000,
    title: str = "",
) -> Any:
    """One colour per segment: where each segment's field landed, and whether they join."""
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(11, 8.5))
    ax: Any = fig.add_subplot(projection="3d") if view == "orbit" else fig.add_subplot()
    colours = plt.get_cmap("tab20")
    budget = max(1, points // max(1, len(surfaces)))
    lo, hi = _robust_box(
        [surface["xyz"] for _label, surface in surfaces]
        + ([path] if path is not None and len(path) else [])
    )

    def inside(xyz: NDArray[np.floating]) -> NDArray[np.bool_]:
        return np.all((xyz >= lo) & (xyz <= hi), axis=1)

    for i, (label, surface) in enumerate(surfaces):
        outside = int(np.count_nonzero(~inside(surface["xyz"])))
        xyz, _ = _decimate(surface["xyz"][inside(surface["xyz"])], surface["rgb"], budget)
        colour = colours(i % 20)
        if view == "orbit":
            ax.scatter(
                xyz[:, 0],
                xyz[:, 1],
                xyz[:, 2],
                color=colour,
                s=0.4,
                linewidths=0,
                label=f"{label} ({len(surface['xyz']) - outside:,} inside, {outside:,} out)",
            )
        else:
            u, w = xyz[:, 0], xyz[:, 1]
            if view == "oblique":
                c, sn = np.cos(np.radians(35)), np.sin(np.radians(35))
                u, w = c * u - sn * w, sn * u + c * w
            ax.scatter(u, w, color=colour, s=0.5, alpha=0.7, linewidths=0)
    if path is not None and len(path):
        path = path[inside(path)]
        if view == "orbit":
            ax.plot(path[:, 0], path[:, 1], path[:, 2], "k-", lw=2, label="camera path")
        else:
            ax.plot(path[:, 0], path[:, 1], "k-", lw=1.2, label="camera path")
    if view == "orbit":
        _equal_3d(ax)
        ax.set_xlabel("x (map units)")
        ax.set_ylabel("y (map units)")
        ax.set_zlabel("z (map units)")
    else:
        ax.set_aspect("equal")
    ax.legend(fontsize=7, loc="upper right")
    ax.set_title(title or f"{len(surfaces)} segment surfaces")
    return fig


def _decimate(xyz: NDArray[np.floating], rgb: NDArray[np.uint8], points: int) -> tuple[Any, Any]:
    if len(xyz) <= points:
        return xyz, rgb
    stride = int(np.ceil(len(xyz) / points))
    return xyz[::stride], rgb[::stride]


def _equal_3d(ax: Any) -> None:
    """matplotlib's 3D axes do not do this by default; without it the map is distorted."""
    x, y, z = (np.concatenate([lim]) for lim in (ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d()))
    centre = [
        (a + b) / 2
        for a, b in zip((x.min(), y.min(), z.min()), (x.max(), y.max(), z.max()), strict=True)
    ]
    radius = max(x.max() - x.min(), y.max() - y.min(), z.max() - z.min()) / 2 or 1.0
    ax.set_xlim(centre[0] - radius, centre[0] + radius)
    ax.set_ylim(centre[1] - radius, centre[1] + radius)
    ax.set_zlim(centre[2] - radius, centre[2] + radius)
    with contextlib.suppress(AttributeError):  # older matplotlib
        ax.set_box_aspect((1, 1, 1))


def orbit(
    surface: dict[str, Any],
    path: NDArray[np.float64] | None,
    *,
    points: int = 400_000,
    color: str = "texture",
    title: str = "",
) -> Any:
    """The interactive 3D view: drag rotates, right-drag pans, scroll zooms."""
    import matplotlib.pyplot as plt

    xyz, rgb = _decimate(surface["xyz"], surface["rgb"], points)
    fig = plt.figure(figsize=(11, 8.5))
    ax = fig.add_subplot(projection="3d")
    if color == "height":
        z = xyz[:, 2]
        lo, hi = np.percentile(z, 1), np.percentile(z, 99)
        from matplotlib.colors import Normalize

        norm = Normalize(lo, hi)
        ax.scatter(
            xyz[:, 0], xyz[:, 1], xyz[:, 2], c=z, cmap="viridis", norm=norm, s=0.4, linewidths=0
        )
    else:
        ax.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], c=rgb / 255.0, s=0.4, linewidths=0)
    if path is not None and len(path):
        ax.plot(path[:, 0], path[:, 1], path[:, 2], "r-", lw=2, label="camera path")
        ax.scatter(*path[0], c="lime", s=60, marker="^")  # start
        ax.scatter(*path[-1], c="red", s=60, marker="v")  # end
        ax.legend()
    _equal_3d(ax)
    ax.set_xlabel("x (map units)")
    ax.set_ylabel("y (map units)")
    ax.set_zlabel("z (map units)")
    ax.set_title(title or f"{len(surface['xyz']):,} vertices (showing {len(xyz):,})")
    fig.text(
        0.01,
        0.01,
        "drag: rotate   right-drag: pan   scroll: zoom   s: save png   q: quit",
        fontsize=8,
        color="0.4",
    )

    def on_key(event: Any) -> None:
        if event.key == "s":
            out = Path(f"{(title or 'surface').split()[0].rstrip('/').replace('/', '_')}-orbit.png")
            fig.savefig(out, dpi=130, bbox_inches="tight")
            print(f"wrote {out}")

    fig.canvas.mpl_connect("key_press_event", on_key)
    return fig


def web(
    surfaces: list[tuple[str, dict[str, Any]]],
    path: NDArray[np.float64] | None,
    *,
    points: int = 600_000,
    title: str = "",
) -> Any:
    """A self-contained interactive Plotly scene: opens in any browser over an SSH tunnel.

    With faces and a small-enough mesh the triangles are drawn (decimated with an index
    remap); otherwise the vertices as WebGL points.  Multiple segment meshes get one
    colour each, like :func:`overview`.
    """
    try:
        import plotly.graph_objects as go
    except ImportError as missing:  # a plain `sightline` install has no plot extra
        raise RuntimeError(
            "the web view needs the plot extra: uv sync --extra plot (or pip install plotly)"
        ) from missing

    fig = go.Figure()
    palette = [
        "#4c78a8",
        "#f58518",
        "#e45756",
        "#72b7b2",
        "#54a24b",
        "#b279a2",
        "#ff9da6",
        "#9d755d",
        "#bab0ac",
        "#d37295",
        "#f1ce63",
        "#79706e",
    ]
    budget = max(1, points // max(1, len(surfaces)))
    # A handful of far-flung landmarks (a degenerate triangulation is 1e5-1e6 units from a
    # scene whose p50 depth is 4) stretch an extent-framed scene into a smear in which the
    # map is invisible.  Frame on the robust box instead, keep only what is inside it, and
    # say how much was outside: the viewer must not hide the outliers, it must show the map.
    everything = [surface["xyz"] for _label, surface in surfaces]
    if path is not None and len(path):
        everything.append(path)
    lo, hi = _robust_box(everything)

    def inside(xyz: NDArray[np.floating]) -> NDArray[np.bool_]:
        return np.all((xyz >= lo) & (xyz <= hi), axis=1)

    for i, (label, surface) in enumerate(surfaces):
        colour = palette[i % len(palette)]
        name = label if len(surfaces) > 1 else "surface"
        outside = int(np.count_nonzero(~inside(surface["xyz"])))
        if outside:
            name = f"{name} ({outside:,} outside the framed box)"
        faces = surface.get("faces")
        if faces is not None and len(surface["xyz"]) <= 3 * points and len(faces):
            keep = inside(surface["xyz"])
            full = np.asarray(surface["xyz"], np.float64)
            faces_in = np.asarray(faces, np.int64)[keep[faces].all(axis=1)]
            used = np.unique(faces_in)
            remap = np.full(len(full), -1, np.int64)
            remap[used] = np.arange(len(used))
            xyz, tri = _decimate_mesh(full[used], remap[faces_in], points)
            fig.add_trace(
                go.Mesh3d(
                    x=xyz[:, 0],
                    y=xyz[:, 1],
                    z=xyz[:, 2],
                    i=tri[:, 0],
                    j=tri[:, 1],
                    k=tri[:, 2],
                    color=colour,
                    opacity=0.55,
                    flatshading=True,
                    name=name,
                    lighting=dict(ambient=0.7, diffuse=0.6),
                )
            )
        else:
            keep = inside(surface["xyz"])
            xyz, rgb = _decimate(
                np.asarray(surface["xyz"], np.float64)[keep],
                np.asarray(surface["rgb"], np.uint8)[keep],
                budget,
            )
            fig.add_trace(
                go.Scatter3d(
                    x=xyz[:, 0],
                    y=xyz[:, 1],
                    z=xyz[:, 2],
                    mode="markers",
                    marker=dict(size=1.2, color=rgb, opacity=0.6),
                    name=f"{name} ({len(surface['xyz']):,})",
                )
            )
    if path is not None and len(path):
        path = np.asarray(path, np.float64)[inside(path)]
        fig.add_trace(
            go.Scatter3d(
                x=path[:, 0],
                y=path[:, 1],
                z=path[:, 2],
                mode="lines",
                line=dict(color="red", width=4),
                name="camera path",
            )
        )
        for at, colour, symbol in ((0, "green", "diamond"), (-1, "red", "cross")):
            fig.add_trace(
                go.Scatter3d(
                    x=[path[at, 0]],
                    y=[path[at, 1]],
                    z=[path[at, 2]],
                    mode="markers",
                    marker=dict(size=6, color=colour, symbol=symbol),
                    showlegend=False,
                )
            )
    fig.update_layout(
        title=title,
        scene=dict(aspectmode="data"),
        margin=dict(l=0, r=0, t=40, b=0),
        legend=dict(font=dict(size=10)),
    )
    return fig


def _decimate_mesh(
    xyz: NDArray[np.floating], faces: NDArray[np.int64], points: int
) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
    """Keep every n-th triangle and only the vertices it uses (index remap)."""
    if len(xyz) <= points:
        return np.asarray(xyz, np.float32), faces
    stride = max(1, len(faces) // max(1, points // 2))
    kept = np.unique(faces[::stride])
    remap = np.full(len(xyz), -1, np.int64)
    remap[kept] = np.arange(len(kept))
    return np.asarray(xyz[kept], np.float32), remap[faces[::stride]]


def serve(page: Path, port: int = 8080) -> int:
    """Serve one HTML file on localhost until Ctrl-C; print how to reach it over SSH."""
    from functools import partial
    from http.server import HTTPServer, SimpleHTTPRequestHandler

    handler = partial(SimpleHTTPRequestHandler, directory=str(page.parent))
    print(
        f"serving {page.name} on http://localhost:{port}\n"
        f"  from your machine:  ssh -L {port}:localhost:{port} <user>@<this host>\n"
        f"  then open           http://localhost:{port}/{page.name}\n"
        "Ctrl-C stops it."
    )
    with HTTPServer(("127.0.0.1", port), handler) as httpd, contextlib.suppress(KeyboardInterrupt):
        httpd.serve_forever()
    return 0


def flat(
    surface: dict[str, Any],
    path: NDArray[np.float64] | None,
    *,
    view: str = "top",
    bins: int = 500,
    title: str = "",
) -> Any:
    """A 2D density projection (``top`` or ``oblique``): where the surface actually is."""
    import matplotlib.pyplot as plt

    x, y, z = surface["xyz"][:, 0], surface["xyz"][:, 1], surface["xyz"][:, 2]
    finite = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    x, y, z = x[finite], y[finite], z[finite]
    if view == "oblique":
        c, s = np.cos(np.radians(35)), np.sin(np.radians(35))
        x, y = c * x - s * y, s * x + c * y
        z = z * np.cos(np.radians(25)) - y * np.sin(np.radians(25))
    fig, ax = plt.subplots(figsize=(11, 8.5))
    lo = (np.percentile(x, 0.2), np.percentile(x, 99.8))
    hi = (np.percentile(y, 0.2), np.percentile(y, 99.8))
    ax.hist2d(x, y, bins=bins, range=[lo, hi], cmap="inferno", cmin=1)
    if path is not None and len(path):
        px, py = path[:, 0], path[:, 1]
        if view == "oblique":
            c, s = np.cos(np.radians(35)), np.sin(np.radians(35))
            px, py = c * px - s * py, s * px + c * py
            py = path[:, 2] * np.cos(np.radians(25)) - py * np.sin(np.radians(25))
        ax.plot(px, py, "c-", lw=1.5, label="camera path")
        ax.legend()
    ax.set_aspect("equal")
    ax.set_title(title or f"{len(surface['xyz']):,} vertices, {view}")
    return fig


# ------------------------------------------------------------------------------- cli
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="sightline explore",
        description="explore a run's dense surface interactively (drag rotates, scroll zooms)",
    )
    parser.add_argument("run", help="run directory (or a .ply path)")
    parser.add_argument("--view", default="orbit", choices=("orbit", "top", "oblique"))
    parser.add_argument(
        "--points",
        type=int,
        default=400_000,
        help="interactive vertex budget; more is slower to drag (default 400k)",
    )
    parser.add_argument("--color", default="texture", choices=("texture", "height"))
    parser.add_argument("--save", type=Path, help="write a png instead of (or before) opening")
    parser.add_argument(
        "--html",
        type=Path,
        help="write a self-contained interactive 3D web page (rotate/zoom in any browser)",
    )
    parser.add_argument(
        "--serve",
        nargs="?",
        const=8080,
        type=int,
        metavar="PORT",
        help="write the web page and serve it on localhost for an ssh -L tunnel",
    )
    parser.add_argument("--no-path", action="store_true", help="hide the camera path")
    parser.add_argument("--segment", help="one segment's field: 10 or seg10")
    parser.add_argument(
        "--all",
        action="store_true",
        dest="every",
        help="every segment's field, one colour each (where the meshes actually are)",
    )
    args = parser.parse_args(argv)
    try:
        meshes = find_surfaces(args.run, segment=args.segment, every=args.every)
    except (FileNotFoundError, ValueError) as error:
        print(error)
        return 1
    path = None if args.no_path else read_path(args.run)
    if len(meshes) == 1:
        total = _segment_count(args.run)
        if total > 1:
            print(
                f"note: this run has {total} segments; surface.ply is the first segment's "
                "field.  Use --all to see every segment (their frames are not aligned yet)."
            )
    if args.html or args.serve:
        if len(meshes) > 1:
            surfaces = [(label, read_ply(mesh)) for label, mesh in meshes]
            local = any(label.startswith("seg") for label, _ in meshes)
            note = " (segment-local frames, not aligned)" if local else ""
            fig = web(
                surfaces,
                None if local else path,
                points=max(args.points, 600_000),
                title=f"{args.run}  {len(surfaces)} segment surfaces{note}",
            )
        else:
            _, mesh = meshes[0]
            fig = web(
                [(mesh.stem, read_ply(mesh))],
                path,
                points=max(args.points, 600_000),
                title=f"{args.run}",
            )
        page = (
            args.html
            or Path(args.run if Path(args.run).is_dir() else args.run.parent) / "explore.html"
        )
        fig.write_html(page, include_plotlyjs="inline")
        size = page.stat().st_size / 2**20
        print(f"wrote {page} ({size:.0f} MB; self-contained, works offline)")
        if not args.serve:
            return 0
        return serve(page, args.serve)
    if len(meshes) > 1:
        surfaces = [(label, read_ply(mesh)) for label, mesh in meshes]
        # Per-segment files are in each segment's own frame; the run writes no placements,
        # so overlaying them with the world-frame path would be a lie.  Show them as they
        # are, without the path, and say so.
        local = any(label.startswith("seg") for label, _ in meshes)
        shown = None if local else path
        note = " (segment-local frames, not aligned)" if local else ""
        title = f"{args.run}  {len(surfaces)} segment surfaces{note}"
        fig = overview(surfaces, shown, view=args.view, points=args.points, title=title)
    else:
        label, mesh = meshes[0]
        surface = read_ply(mesh)
        title = f"{args.run}  {label}  {len(surface['xyz']):,} vertices"
        if args.view == "orbit":
            fig = orbit(surface, path, points=args.points, color=args.color, title=title)
        else:
            fig = flat(surface, path, view=args.view, title=title)
    if args.save:
        fig.savefig(args.save, dpi=130, bbox_inches="tight")
        print(f"wrote {args.save}")
        if args.view != "orbit":
            return 0
    import matplotlib.pyplot as plt

    plt.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
