"""Matplotlib inspection of a result archive (``sightline view``).

The viewer reads only the NPZ archive.  Two different quantities are shown and
must not be confused:

* **voxels** — cells whose occupancy probability P(O_v = 1 | evidence, poses)
  exceeds the threshold (default 0.5: net positive evidence, OctoMap's convention)
  and that were touched by at least ``min_support`` keyframe batches.  Unobserved
  space is never drawn (it is unknown, not free).  Voxels are shaded by the mean
  grey level of the surface samples that hit them.
* **landmarks** — conditional Gaussians N(mu, Sigma) drawn as nominal 95 %
  ellipsoids (squared Mahalanobis radius 7.815 in 3D).  A landmark density is
  not the probability that a voxel contains any surface.

Display axes: map coordinates are the first camera's frame (x right, y down, z
forward).  For readability the plot shows (x, z, -y) so that the first camera's
"up" points up; the axis labels state this.  Rendering is decimated, data never is.
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.stats import chi2

from .. import occupancy
from .archive import ResultArchive, archive_path, load_result

FloatArray = npt.NDArray[np.float64]
CHI2_3DOF_95 = float(chi2.ppf(0.95, 3))  # 7.815: the 95 % ellipsoid


def upright(points: npt.ArrayLike, quarter_turns: int = 0) -> FloatArray:
    """Coordinates turned about the optical axis so x is right and y is down for a viewer.

    L is the first camera's *sensor* frame.  A phone held in portrait records a rotated
    image, and the container says how many clockwise quarter turns display it upright
    (``video.probe_rotation``); the same turns make the map's x right and y down.  The
    estimate is untouched: this is applied when drawing only.
    """
    p = np.asarray(points, np.float64).reshape(-1, 3)
    x, y = p[:, 0], p[:, 1]
    for _ in range(quarter_turns % 4):
        x, y = -y, x
    return np.column_stack((x, y, p[:, 2]))


def to_display(
    points: npt.ArrayLike, quarter_turns: int = 0, plane: FloatArray | None = None
) -> FloatArray:
    """Map coordinates -> display (right, forward, up).

    Without ``plane`` the display frame is the first camera's upright sensor frame.  With
    ``plane`` (the orthonormal rows right/forward/up from :func:`path_plane`) the display
    is the floor-aligned frame: the path lies in the display plane and the vertical axis
    is the path's smallest-variance direction - a handheld camera's own frame is tilted,
    which made every 3D view read as a leaning slab.
    """
    if plane is not None:
        p = np.asarray(points, np.float64).reshape(-1, 3)
        return p @ plane.T
    p = upright(points, quarter_turns)
    return np.column_stack((p[:, 0], p[:, 2], -p[:, 1]))


def segment_runs(segments: npt.ArrayLike) -> list[tuple[int, slice]]:
    """``(label, slice)`` of every maximal run of consecutive keyframes with one segment label.

    A label can recur along the path (a relocalisation returns to an earlier segment), so a
    segment is drawn run by run: one polyline per label would join its passes with a line
    the camera never travelled.
    """
    labels = np.asarray(segments, np.int64).reshape(-1)
    if labels.size == 0:
        return []
    starts = np.concatenate(([0], np.flatnonzero(np.diff(labels)) + 1, [labels.size]))
    return [(int(labels[a]), slice(int(a), int(b))) for a, b in itertools.pairwise(starts)]


def path_plane(centres: npt.ArrayLike) -> FloatArray | None:
    """The floor-aligned display frame from the keyframe path, or None if undefined.

    The path of a walk-through lies in the floor-parallel plane, so the smallest
    principal direction of the keyframe centres is the vertical and the largest is the
    main walking direction.  The vertical's sign is chosen against the first camera's
    own up (map ``-y``): the camera is held roughly upright, so this only flips a
    ~90-degree convention, never produces an upside-down world.  None when the path is
    too straight or too short to define all three directions.
    """
    c = np.asarray(centres, np.float64).reshape(-1, 3)
    if c.shape[0] < 8:
        return None
    _, sigma, vt = np.linalg.svd(c - c.mean(axis=0))
    if sigma[1] < 1e-9 * max(sigma[0], 1e-300):  # a straight line has no plane
        return None
    forward, up = vt[0], vt[2]
    if up[1] > 0.0:  # map -y is the first camera's up; keep the same hemisphere
        up = -up
    right = np.cross(forward, up)
    return np.asarray(np.stack((right, forward, up)), np.float64)


def select_voxels(
    result: ResultArchive,
    threshold: float,
    min_support: int,
    max_cells: int,
) -> tuple[npt.NDArray[np.int64], FloatArray, npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Selected voxel rows, centres, probabilities and grey levels (decimated for drawing only).

    The row indices are returned so callers can index any per-voxel quantity of the
    same archive (e.g. the posterior sigma) on exactly the drawn cells.
    """
    probability = result.voxel_probability
    keep = np.flatnonzero(
        (probability > threshold) & (result.voxel_seen >= max(1, int(min_support)))
    )
    if keep.size > max_cells:
        keep = keep[np.unique(np.linspace(0, keep.size - 1, max_cells).astype(np.int64))]
    grey = result.voxel_intensity[keep]
    return (
        keep.astype(np.int64),
        result.voxel_centres[keep],
        probability[keep],
        np.where(np.isfinite(grey), grey, 0.5).astype(np.float32),
    )


def surface_zero_crossings(
    indices: npt.NDArray[np.int64],
    distance: npt.NDArray[np.float32],
    weight: npt.NDArray[np.float32],
    grey_level: npt.NDArray[np.float32],
    resolution: float,
    max_points: int,
    max_sigma_voxels: float,
    vertices: bool = True,
) -> tuple[FloatArray, FloatArray, npt.NDArray[np.float32]]:
    """Estimated surface points from a fused signed-distance field.

    The fused field stores each surface cell's signed range residual with a
    posterior ``N(distance, h/sqrt(weight))``, so the map's own surface estimate
    lies at the zero crossings of ``distance`` between neighbouring cells - a
    sub-voxel position.  A P(threshold) voxel count is therefore not the surface:
    with a posterior sigma of several voxel edges most surface cells have
    P < 0.5.  This returns the linear interpolation of ``distance`` across every
    pair of 6-neighbours with opposite signs, with the crossing's posterior
    sigma (mean weight) and interpolated grey level.  ``max_sigma_voxels`` drops
    crossings whose position is not resolved; decimation is for drawing only.

    Edge crossings lie on the segments joining voxel centres, so drawn as points
    they cluster on that lattice.  With ``vertices`` (default) the crossings are
    merged into one point per dual cell - the cube spanned by eight neighbouring
    voxel centres - at the mean of the crossings on its edges (surface nets): the
    point may lie anywhere inside the cube, which removes the lattice pattern.
    Its sigma and grey are the means over the same crossings (their errors share
    cells, so averaging the sigmas, not dividing by sqrt(n), is the honest choice).
    ``vertices=False`` returns the raw edge crossings.
    """
    parts = _edge_crossings(indices, distance, weight, grey_level, resolution)
    if parts is None:
        return np.zeros((0, 3)), np.zeros(0), np.zeros(0, np.float32)
    pts, sig, gry, lower, axes = parts
    if vertices:
        pts, sig, gry, _ = _dual_cell_vertices(pts, sig, gry, lower, axes)
    keep = np.flatnonzero(sig <= max_sigma_voxels)
    if keep.size > max_points:
        keep = keep[np.unique(np.linspace(0, keep.size - 1, max_points).astype(np.int64))]
    return (
        pts[keep],
        sig[keep],
        np.clip(np.nan_to_num(gry[keep], nan=0.5), 0.0, 1.0).astype(np.float32),
    )


def surface_mesh(
    indices: npt.NDArray[np.int64],
    distance: npt.NDArray[np.float32],
    weight: npt.NDArray[np.float32],
    grey_level: npt.NDArray[np.float32],
    resolution: float,
    max_sigma_voxels: float,
) -> tuple[FloatArray, npt.NDArray[np.int64], FloatArray, npt.NDArray[np.float32]]:
    """The fused field's surface as a quad mesh: (vertices, quads (F, 4), sigma, grey).

    Surface nets (Gibson 1998): the vertices are those of :func:`surface_zero_crossings`
    and every sign-changing edge contributes one quad joining the four dual cells around
    it, so the drawn surface is continuous.  One vertex per cell samples a surface on the
    grid's own lattice; drawn as points that lattice shows as stripes, drawn as faces it is
    the tessellation.  A quad is kept when all four of its vertices pass the sigma cap.
    """
    parts = _edge_crossings(indices, distance, weight, grey_level, resolution)
    if parts is None:
        return np.zeros((0, 3)), np.zeros((0, 4), np.int64), np.zeros(0), np.zeros(0, np.float32)
    pts, sig, gry, faces = _dual_cell_vertices(*parts)
    faces = faces[np.all(sig[faces] <= max_sigma_voxels, axis=1)]
    return pts, faces, sig, np.clip(np.nan_to_num(gry, nan=0.5), 0.0, 1.0).astype(np.float32)


def _edge_crossings(
    indices: npt.NDArray[np.int64],
    distance: npt.NDArray[np.float32],
    weight: npt.NDArray[np.float32],
    grey_level: npt.NDArray[np.float32],
    resolution: float,
) -> tuple[FloatArray, FloatArray, FloatArray, npt.NDArray[np.int64], npt.NDArray[np.int64]] | None:
    """Linear zero crossings on 6-neighbour edges: (point, sigma, grey, lower cell, axis)."""
    idx = np.asarray(indices, np.int64).reshape(-1, 3)
    distance = np.asarray(distance, np.float64)
    weight = np.asarray(weight, np.float64)
    grey = np.asarray(grey_level, np.float64)
    if idx.shape[0] == 0:
        return None
    lo = idx.min(axis=0)
    # A crossing needs surface evidence on *both* cells of an edge (``hit`` below), so a
    # cell with zero weight can never contribute one: it is free-space carving only.
    # Dropping those cells before the sort is exact, and it is most of the grid - 91.5 %
    # of the cells on one test run (11.7 M of 13.5 M) carry no surface evidence, and sorting
    # them dominated every map panel (13 s and 2.1 GB per pass).
    keep = np.flatnonzero(np.isfinite(distance) & (weight > 0.0))
    idx, distance, weight, grey = (
        idx[keep],
        distance[keep],
        weight[keep],
        grey[keep],
    )
    # One spare slot per axis: the +axis neighbour of a cell at the maximum index
    # must not alias the first cell of the next row in the flattened code.
    span = idx.max(axis=0) - lo + 2
    code = ((idx[:, 0] - lo[0]) * span[1] + (idx[:, 1] - lo[1])) * span[2] + (idx[:, 2] - lo[2])
    order = np.argsort(code, kind="stable")
    code_sorted, back = code[order], order
    points: list[FloatArray] = []
    sigmas: list[FloatArray] = []
    greys: list[FloatArray] = []
    lower: list[npt.NDArray[np.int64]] = []  # lower cell of each crossing's edge
    axes: list[npt.NDArray[np.int64]] = []
    centres = float(resolution) * (idx.astype(np.float64) + 0.5)
    for axis in range(3):
        step = int(np.prod(span[axis + 1 :])) if axis < 2 else 1
        # a + step is the +axis neighbour in the encoded grid
        pos = np.searchsorted(code_sorted, code + step)
        pos = np.clip(pos, 0, code_sorted.size - 1)
        neighbour = np.where(code_sorted[pos] == code + step, back[pos], -1)
        pair = np.flatnonzero(neighbour >= 0)
        if pair.size == 0:
            continue
        other = neighbour[pair]
        da, db = distance[pair], distance[other]
        hit = (da * db < 0.0) & (weight[pair] > 0.0) & (weight[other] > 0.0)
        if not hit.any():
            continue
        a, b = pair[hit], other[hit]
        t = (da[hit] / (da[hit] - db[hit]))[:, None]
        points.append(centres[a] + t * (centres[b] - centres[a]))
        sigmas.append(occupancy.posterior_sigma_voxels(0.5 * (weight[a] + weight[b])))
        greys.append(grey[a] + (t[:, 0]) * (grey[b] - grey[a]))
        lower.append(idx[a])
        axes.append(np.full(a.size, axis, np.int64))
    if not points:
        return None
    return (
        np.concatenate(points),
        np.concatenate(sigmas),
        np.concatenate(greys),
        np.concatenate(lower),
        np.concatenate(axes),
    )


def _dual_cell_vertices(
    points: FloatArray,
    sigma: FloatArray,
    grey: FloatArray,
    lower: npt.NDArray[np.int64],
    axis: npt.NDArray[np.int64],
) -> tuple[FloatArray, FloatArray, FloatArray, npt.NDArray[np.int64]]:
    """Mean crossing per dual cell (surface nets).

    An edge along ``axis`` starting at cell ``lower`` belongs to the four dual cells
    whose minimum corner is ``lower - (i, j)`` over the two other axes, ``i, j`` in
    {0, 1}.  Each crossing is assigned to its four cells and averaged per cell.
    A cell holding a single crossing has nothing to average and would only repeat
    it; such cells emit nothing, and a crossing none of whose cells holds a second
    one (an isolated sample at the edge of the observed region) is passed through
    once, unchanged.
    """
    corner = np.repeat(lower, 4, axis=0)
    owner_axis = np.repeat(axis, 4)
    shift = np.tile(np.array([[0, 0], [0, 1], [1, 0], [1, 1]], np.int64), (lower.shape[0], 1))
    others = np.array([[1, 2], [0, 2], [0, 1]], np.int64)[owner_axis]
    rows = np.arange(corner.shape[0])
    corner[rows, others[:, 0]] -= shift[:, 0]
    corner[rows, others[:, 1]] -= shift[:, 1]
    low = corner.min(axis=0)
    span = corner.max(axis=0) - low + 1
    code = ((corner[:, 0] - low[0]) * span[1] + (corner[:, 1] - low[1])) * span[2] + (
        corner[:, 2] - low[2]
    )
    _, cell = np.unique(code, return_inverse=True)
    count = np.bincount(cell).astype(np.float64)
    source = np.repeat(np.arange(points.shape[0]), 4)
    merged = np.column_stack(
        [np.bincount(cell, weights=points[source, k]) / count for k in range(3)]
    )
    finite = np.isfinite(grey[source])
    grey_count = np.bincount(cell, weights=finite.astype(np.float64), minlength=count.size)
    grey_sum = np.bincount(cell, weights=np.where(finite, grey[source], 0.0), minlength=count.size)
    with np.errstate(invalid="ignore", divide="ignore"):
        merged_grey = np.where(grey_count > 0, grey_sum / grey_count, np.nan)
    merged_sigma = np.bincount(cell, weights=sigma[source]) / count
    shared = count >= 2.0
    isolated = np.bincount(source, weights=shared[cell].astype(np.float64)) == 0
    # Quads: the four cells of each crossing, in cyclic order around its edge (shifts
    # (0,0), (0,1), (1,1), (1,0)), where all four emit a vertex; indices into the
    # returned vertices, whose shared block comes first.
    vertex = np.cumsum(shared) - 1
    around = cell.reshape(-1, 4)[:, [0, 1, 3, 2]]
    faces = vertex[around[np.all(shared[around], axis=1)]].astype(np.int64)
    return (
        np.concatenate((merged[shared], points[isolated])),
        np.concatenate((merged_sigma[shared], sigma[isolated])),
        np.concatenate((merged_grey[shared], grey[isolated])),
        faces,
    )


def ellipsoid(mean: FloatArray, covariance: FloatArray, max_axis: float) -> FloatArray | None:
    """Surface points of the 95 % ellipsoid of N(mean, covariance), or None if degenerate."""
    cov = 0.5 * (covariance + covariance.T)
    if cov.shape != (3, 3) or not np.all(np.isfinite(cov)):
        return None
    values, vectors = np.linalg.eigh(cov)
    if values[0] <= 0.0:
        return None
    radii = np.sqrt(CHI2_3DOF_95 * values)
    if radii.max() > max_axis:
        return None
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 12), np.linspace(0, np.pi, 7))
    sphere = np.stack((np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v)), axis=-1).reshape(
        -1, 3
    )
    return np.asarray(mean + (sphere * radii) @ vectors.T)


def _finish_axes(
    ax: Any,
    result: ResultArchive,
    shown: list[FloatArray],
    threshold: float,
    n_landmarks: int,
    elevation: float,
    azimuth: float,
    zoom: float,
    extra: str = "",
) -> None:
    """Common equal-aspect framing, labels and title (shared by all colour modes)."""
    if shown:
        pts = np.concatenate(shown)
        low, high = np.percentile(pts, 1, axis=0), np.percentile(pts, 99, axis=0)
    else:
        low, high = -np.ones(3), np.ones(3)
    centre, half = 0.5 * (low + high), max(float(np.max(high - low)) * 0.55, 1e-3) / max(zoom, 0.05)
    ax.set_xlim(centre[0] - half, centre[0] + half)
    ax.set_ylim(centre[1] - half, centre[1] + half)
    ax.set_zlim(centre[2] - half, centre[2] + half)
    ax.set_box_aspect((1.0, 1.0, 1.0))
    ax.set_xlabel("x right [map units]")
    ax.set_ylabel("z forward [map units]")
    ax.set_zlabel("-y up [map units]")
    ax.set_title(
        f"local map rev {result.map_revision} | voxel {result.voxel_size:.3g} u | "
        f"{result.keyframe_ids.size} keyframes\nmap unit = first baseline; "
        f"unknown space not drawn{extra}",
        fontsize=8,
    )
    ax.view_init(elev=elevation, azim=azimuth)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="upper left", fontsize=6)


def plt_cmap(name: str) -> Any:
    from matplotlib import colormaps

    return colormaps[name]


def draw_scene(
    ax: Any,
    result: ResultArchive,
    *,
    threshold: float = 0.5,
    min_support: int = 1,
    show_voxels: bool = True,
    show_landmarks: bool = False,
    colour: str = "surface",
    max_cells: int = 60000,
    max_landmarks: int = 300,
    elevation: float = 25.0,
    azimuth: float = -60.0,
    zoom: float = 1.0,
    upto_keyframe: int | None = None,
    colorbar: bool = False,
    plane: FloatArray | None = None,
) -> dict[str, int]:
    """Draw the map on a 3D axis; shared by the GUI and the headless PNG export.

    ``colour`` selects what the occupied voxels encode: ``"intensity"`` (mean observed
    grey level, default), ``"probability"`` (P(surface in voxel)) or ``"uncertainty"``
    (posterior sigma in voxel edges, blue = well localized, red = vague).
    """
    ax.clear()
    turns = int(result.metadata.get("display_quarter_turns", 0))
    if colour in ("surface", "surface-sigma", "surface-mix"):
        from matplotlib.cm import ScalarMappable
        from matplotlib.colors import LogNorm
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection

        sig_cap = 8.0
        vertices, quads, sig, grey2 = surface_mesh(
            result.voxel_indices,
            result.voxel_distance,
            result.voxel_weight,
            result.voxel_intensity,
            result.voxel_size,
            sig_cap,
        )
        if quads.shape[0] > max_cells:  # decimation is for drawing only
            quads = quads[np.unique(np.linspace(0, quads.shape[0] - 1, max_cells).astype(np.int64))]
        shown: list[FloatArray] = []
        if quads.size:
            d = to_display(vertices, turns, plane)
            face_sigma = sig[quads].mean(axis=1)
            face_grey = np.clip(grey2[quads].mean(axis=1), 0.0, 1.0)
            norm = LogNorm(vmin=0.05, vmax=sig_cap)
            if colour == "surface-sigma":
                rgba = plt_cmap("turbo")(norm(face_sigma))
            else:
                # Lambert shading from the face normal (diagonal of the quad cross product)
                # times the observed grey: orientation makes the surface legible.
                q = d[quads]
                normal = np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1])
                normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
                light = np.array([0.4, -0.5, 0.77]) / np.linalg.norm([0.4, -0.5, 0.77])
                lambert = 0.25 + 0.75 * np.abs(normal @ light)
                shade = lambert * (0.35 + 0.65 * face_grey**0.5)
                rgba = np.column_stack((np.repeat(shade[:, None], 3, axis=1), np.ones(shade.size)))
                if colour == "surface-mix":  # opacity ~ certainty: a vague surface fades
                    rgba[:, 3] = 0.08 + 0.92 * np.exp(-((face_sigma / 4.0) ** 2))
            ax.add_collection3d(
                Poly3DCollection(d[quads], facecolors=rgba, edgecolors="none", linewidths=0)
            )
            if colour == "surface-sigma" and colorbar:
                ax.figure.colorbar(
                    ScalarMappable(norm=norm, cmap="turbo"),
                    ax=ax,
                    shrink=0.55,
                    pad=0.08,
                    label="posterior sigma [voxel edges]",
                )
            shown.append(d[np.unique(quads)])
        else:
            ax.text2D(0.02, 0.95, "no surface within the sigma cap", transform=ax.transAxes)
        _finish_axes(
            ax,
            result,
            shown,
            threshold,
            0,
            elevation,
            azimuth,
            zoom,
            f" | surface mesh of the fused distance field ({quads.shape[0]:,} faces)",
        )
        return {"voxels": int(shown[0].shape[0]) if shown else 0, "landmarks": 0}
    rows, centres, probability, grey = select_voxels(result, threshold, min_support, max_cells)
    shown2: list[FloatArray] = []
    if show_voxels and centres.size:
        d = to_display(centres, turns, plane)
        if colour == "uncertainty":
            from matplotlib.colors import LogNorm

            sigma = occupancy.posterior_sigma_voxels(result.voxel_weight)[rows]
            values = np.clip(np.where(np.isfinite(sigma), sigma, 1e3), 0.02, 4.0)
            scatter_kwargs: dict[str, Any] = {
                "c": values,
                "cmap": "turbo",
                "norm": LogNorm(vmin=0.05, vmax=2.0),
            }
            label = f"voxels P>{threshold:.2f}, colour = sigma_D/h"
        elif colour == "probability":
            scatter_kwargs = {"c": probability, "cmap": "viridis", "vmin": 0.5, "vmax": 1.0}
            label = f"voxels P>{threshold:.2f}, colour = P"
        else:
            scatter_kwargs = {"c": np.repeat(grey[:, None], 3, axis=1)}
            label = f"voxels P>{threshold:.2f}"
        mappable = ax.scatter(
            d[:, 0],
            d[:, 1],
            d[:, 2],
            s=1.6 if colour != "intensity" else 1.2,
            marker="s",
            depthshade=False,
            linewidths=0,
            label=label,
            **scatter_kwargs,
        )
        if colorbar and colour != "intensity":
            ax.figure.colorbar(
                mappable,
                ax=ax,
                shrink=0.55,
                pad=0.08,
                label="P(surface)" if colour == "probability" else "posterior sigma [voxel edges]",
            )
        shown2.append(d)
    elif show_voxels:
        ax.text2D(
            0.02,
            0.95,
            "no voxel passes the probability/support filters",
            transform=ax.transAxes,
            fontsize=8,
        )

    n_landmarks = 0
    if show_landmarks and result.landmark_ids.size:
        keep = np.flatnonzero(result.landmark_support >= max(2, int(min_support)))
        if keep.size > max_landmarks:
            keep = keep[np.unique(np.linspace(0, keep.size - 1, max_landmarks).astype(np.int64))]
        means = result.landmark_means[keep]
        d = to_display(means, turns, plane)
        ax.scatter(
            d[:, 0],
            d[:, 1],
            d[:, 2],
            c="tab:red",
            s=4,
            depthshade=False,
            label="landmarks (95% ellipsoids)",
        )
        span = float(np.ptp(d, axis=0).max()) if d.shape[0] > 1 else 1.0
        for mean, cov in zip(means, result.landmark_covariances[keep], strict=True):
            pts_e = ellipsoid(mean, cov, max_axis=0.1 * span)
            if pts_e is not None:
                e = to_display(pts_e, turns, plane)
                ax.plot_wireframe(
                    e[:, 0].reshape(7, 12),
                    e[:, 1].reshape(7, 12),
                    e[:, 2].reshape(7, 12),
                    color="tab:red",
                    linewidth=0.3,
                    alpha=0.3,
                )
        shown2.append(d)
        n_landmarks = int(keep.size)

    k = (
        result.keyframe_ids.size
        if upto_keyframe is None
        else min(upto_keyframe, result.keyframe_ids.size)
    )
    if k:
        path = to_display(result.keyframe_centres[:k], turns, plane)
        segments = result.keyframe_segments[:k]
        colors = ["tab:orange", "tab:cyan", "tab:pink", "tab:olive", "tab:purple"]
        drawn: set[int] = set()
        for seg, m in segment_runs(segments):
            ax.plot(
                path[m, 0],
                path[m, 1],
                path[m, 2],
                color=colors[seg % len(colors)],
                linewidth=1.8,
                label=None if seg in drawn else f"keyframe path, segment {seg}",
            )
            drawn.add(seg)
        for i in np.flatnonzero(np.diff(segments) != 0):
            ax.plot(
                path[i : i + 2, 0], path[i : i + 2, 1], path[i : i + 2, 2], "k--", linewidth=1.0
            )
        ax.scatter(
            [0],
            [0],
            [0],
            color="black",
            marker="^",
            s=40,
            depthshade=False,
            label="origin (first camera)",
        )
        shown2.append(path)

    _finish_axes(ax, result, shown2, threshold, n_landmarks, elevation, azimuth, zoom)
    return {"voxels": int(centres.shape[0]), "landmarks": n_landmarks}


def build_figure(
    result: ResultArchive, *, figure_size: tuple[float, float] = (11.0, 9.0), **kwargs: Any
) -> tuple[Any, Any]:
    import matplotlib.pyplot as plt

    figure = plt.figure(figsize=figure_size)
    axis = figure.add_subplot(111, projection="3d")
    draw_scene(axis, result, colorbar=True, **kwargs)
    figure.tight_layout()
    return figure, axis


def _interactive(result: ResultArchive, args: argparse.Namespace) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.widgets import CheckButtons, Slider

    figure = plt.figure(figsize=(12.0, 9.5))
    axis = figure.add_subplot(111, projection="3d")
    figure.subplots_adjust(left=0.04, right=0.80, top=0.95, bottom=0.18)
    state: dict[str, Any] = {
        "threshold": args.threshold,
        "support": args.min_support,
        "landmarks": args.landmarks,
        "voxels": True,
        "zoom": 1.0,
    }
    # Only controls with effect are shown: in the surface modes the mesh is the whole
    # fused field, so threshold/support/voxels/landmarks would be silent no-ops.
    surface_mode = args.colour in ("surface", "surface-sigma", "surface-mix")

    def redraw() -> None:
        elev, azim = axis.elev, axis.azim
        draw_scene(
            axis,
            result,
            threshold=state["threshold"],
            min_support=state["support"],
            show_voxels=state["voxels"],
            show_landmarks=state["landmarks"],
            zoom=state["zoom"],
            elevation=elev,
            azimuth=azim,
            colour=args.colour,
            max_cells=args.max_cells,
        )
        figure.canvas.draw_idle()

    draw_scene(
        axis,
        result,
        threshold=args.threshold,
        min_support=args.min_support,
        show_landmarks=args.landmarks,
        colour=args.colour,
        max_cells=args.max_cells,
        elevation=args.elevation,
        azimuth=args.azimuth,
    )
    max_seen = int(result.voxel_seen.max()) if result.voxel_seen.size else 1
    sliders = {}
    if not surface_mode:
        sliders["threshold"] = Slider(
            figure.add_axes((0.10, 0.10, 0.55, 0.025)),
            "P(occupied) >",
            0.5,
            0.99,
            valinit=args.threshold,
        )
        sliders["support"] = Slider(
            figure.add_axes((0.10, 0.06, 0.55, 0.025)),
            "seen >=",
            1,
            max(2, max_seen),
            valinit=min(args.min_support, max(2, max_seen)),
            valstep=1,
        )
    sliders["zoom"] = Slider(
        figure.add_axes((0.10, 0.02, 0.55, 0.025)), "zoom", 0.5, 8.0, valinit=1.0
    )
    if not surface_mode:
        checks = CheckButtons(
            figure.add_axes((0.82, 0.70, 0.16, 0.10)),
            ["voxels", "landmarks"],
            [True, args.landmarks],
        )
    else:
        checks = None

    def on_slider(name: str) -> Any:
        def update(value: float) -> None:
            state[name] = round(value) if name == "support" else float(value)
            redraw()

        return update

    for name, slider in sliders.items():
        slider.on_changed(on_slider(name))

    def toggle(label: str | None) -> None:
        if label in ("voxels", "landmarks"):
            state[label] = not state[label]
            redraw()

    if checks is not None:
        checks.on_clicked(toggle)
    figure.text(
        0.82,
        0.62,
        "drag: rotate\nscroll/zoom slider: zoom\nunknown space is not drawn",
        fontsize=8,
        va="top",
    )
    plt.show()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="sightline view", description="Inspect a Sightline result archive."
    )
    parser.add_argument("archive", type=Path, help="a run directory, or its map.npz")
    parser.add_argument(
        "--save", type=Path, default=None, help="write a headless PNG instead of opening a window"
    )
    parser.add_argument(
        "--threshold", type=float, default=0.5, help="show voxels with P(occupied) above this"
    )
    parser.add_argument(
        "--min-support", type=int, default=1, help="minimum keyframe batches per voxel"
    )
    parser.add_argument(
        "--landmarks", action="store_true", help="show landmarks with 95%% ellipsoids"
    )
    parser.add_argument(
        "--colour",
        choices=(
            "intensity",
            "probability",
            "uncertainty",
            "surface",
            "surface-sigma",
            "surface-mix",
        ),
        default="surface",
        help="what the map shows: the surface zero crossings of the fused distance field "
        "(default; by grey or by sigma), or occupied voxels by grey/P/sigma - voxel modes "
        "draw cell centres, a lattice by construction, not measured geometry",
    )
    parser.add_argument(
        "--max-cells",
        type=int,
        default=60000,
        help="decimation limit for drawn points (rendering only, never data)",
    )
    parser.add_argument("--elevation", type=float, default=25.0)
    parser.add_argument("--azimuth", type=float, default=-60.0)
    args = parser.parse_args(argv)
    try:
        result = load_result(archive_path(args.archive))
    except (OSError, ValueError) as error:
        print(f"sightline view: {error}", file=sys.stderr)
        return 2
    if args.save is not None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        figure, _ = build_figure(
            result,
            threshold=args.threshold,
            min_support=args.min_support,
            show_landmarks=args.landmarks,
            colour=args.colour,
            max_cells=args.max_cells,
            elevation=args.elevation,
            azimuth=args.azimuth,
        )
        args.save.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(args.save, dpi=150)
        plt.close(figure)
        print(f"wrote {args.save}")
        return 0
    _interactive(result, args)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
