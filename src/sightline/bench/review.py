"""Live and post-run review artifacts (bench only; never imported by the estimator).

While a video is processed (inspect them mid-run):

* ``live_frame.jpg`` — the latest frame with its associations (green: landmark
  inlier of the accepted pose; red: landmark the pose did not support; yellow:
  track without a landmark yet).
* ``live.png`` — the latest map update: video frame, PRIOR map (state before the
  update), POSTERIOR map (state after) with changes coloured, and the numbers.
* ``frames.jsonl`` — one JSON line per frame: status, reason, every diagnostic.
* ``updates.jsonl`` — one line per map revision: occupied voxels before/after,
  newly occupied and lost occupancy (the stability of the prior -> posterior step).

After the run:

* ``frames/frame_XXXXX.jpg`` and ``frames.mp4`` — every frame's associations.
* ``updates/rev_XXXXX.png`` and ``map_updates.mp4`` — one prior/posterior panel
  per map revision (keyframe): the frame-by-frame growth of the 3D map.
* ``diagnostics.png`` and ``final_*.png`` — time series and final views.

Prior/posterior semantics: each voxel's state is P(O_v = 1 | evidence so far).
A revision adds the new keyframe's ray batch and re-derives the batches of
keyframes whose poses the window adjustment moved.  In the posterior panel,
green voxels crossed P > 0.5 in this update, red voxels dropped to P <= 0.5,
grey voxels were already occupied (shade = observed grey level).
"""

from __future__ import annotations

import json
import multiprocessing
import os
import pickle
from collections import deque
from collections.abc import Collection
from concurrent.futures import Future, ProcessPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt

from ..camera import Camera
from ..frames import MapState, Snapshot, unpack_voxel_keys
from ..rigid import Rigid
from .archive import FORMAT_VERSION, ResultArchive, StepHistory


def result_from_map(map_state: MapState, history: StepHistory | None = None) -> ResultArchive:
    """In-memory archive view of a published map (same arrays the NPZ would hold)."""
    voxels, landmarks, poses = map_state.occupancy, map_state.landmarks, map_state.keyframe_poses
    empty = StepHistory(
        np.empty(0, np.int64),
        np.empty(0),
        (),
        (),
        np.empty((0, 3)),
        np.empty(0),
        np.empty(0, bool),
    )
    return ResultArchive(
        map_revision=map_state.revision,
        scale=map_state.scale,
        landmark_ids=landmarks.ids,
        landmark_means=landmarks.means,
        landmark_covariances=landmarks.covariances,
        landmark_support=landmarks.support,
        voxel_size=voxels.resolution,
        voxel_indices=voxels.indices(),
        voxel_distance=voxels.distance,
        voxel_weight=voxels.weight,
        voxel_log_odds=voxels.log_odds,
        voxel_seen=voxels.seen,
        voxel_hits=voxels.hits,
        voxel_intensity=voxels.intensity,
        keyframe_ids=np.asarray(map_state.keyframe_ids, np.int64),
        keyframe_rotations=np.array([p.R for p in poses]).reshape(-1, 3, 3),
        keyframe_translations=np.array([p.t for p in poses]).reshape(-1, 3),
        keyframe_segments=np.asarray(map_state.keyframe_segments, np.int64),
        history=history or empty,
        metadata={"format_version": FORMAT_VERSION, "in_memory": True},
    )


def update_counts(update: dict[str, Any]) -> tuple[int, int, int, int]:
    """(prior, posterior, new, removed) surface counts of one ``updates.jsonl`` row."""
    keys = ("surface_prior", "surface_posterior", "surface_new", "surface_removed")
    prior, posterior, new, removed = (int(update.get(key) or 0) for key in keys)
    return prior, posterior, new, removed


def _decimate(n: int, limit: int) -> npt.NDArray[np.int64]:
    return np.arange(n) if n <= limit else np.unique(np.linspace(0, n - 1, limit).astype(np.int64))


# Unit disc splat offsets: a surface vertex stands for a whole dual cell, so it is
# painted with the footprint of its cell, not as a single pixel.
_SPLAT = np.array(
    [
        (i, j)
        for i in (-1.0, -0.5, 0.0, 0.5, 1.0)
        for j in (-1.0, -0.5, 0.0, 0.5, 1.0)
        if i * i + j * j <= 1.0 + 1e-9
    ],
    np.float64,
)


def render_depth(
    points: npt.NDArray[np.float64],
    pose: Rigid,
    camera: Camera,
    width: int,
    edge: float,
) -> npt.NDArray[np.float64]:
    """Z-buffer depth image of points seen by ``camera`` at ``pose``, ``width`` pixels wide.

    Each point covers the pixel footprint of the cell it stands for: with ``edge``
    (the voxel size) a vertex is splatted over a disc whose radius is the projected
    half edge, bounded to [0.5, 4] px, so a sparse point set still reads as the
    continuous surface it represents.  Empty pixels are NaN.  The image is a view
    of the map, not a measurement: it shows what the map predicts this camera sees.
    """
    small = camera.rescaled(width / camera.width, width / camera.width)
    depth = np.full(small.height * small.width, np.inf)
    if points.shape[0]:
        cam = points @ pose.R.T + pose.t
        front = cam[:, 2] > 1e-9
        cam = cam[front]
        u = small.fx * cam[:, 0] / cam[:, 2] + small.cx
        v = small.fy * cam[:, 1] / cam[:, 2] + small.cy
        radius = np.clip(0.5 * edge * small.fx / cam[:, 2], 0.5, 4.0)
        for du, dv in _SPLAT:
            uu = np.rint(u + du * radius).astype(np.int64)
            vv = np.rint(v + dv * radius).astype(np.int64)
            ok = (uu >= 0) & (uu < small.width) & (vv >= 0) & (vv < small.height)
            np.minimum.at(depth, vv[ok] * small.width + uu[ok], cam[ok, 2])
    depth[~np.isfinite(depth)] = np.nan
    return depth.reshape(small.height, small.width)


def birdseye(
    ax: Any,
    occupied: npt.NDArray[np.float64],
    path: npt.NDArray[np.float64],
    segments: npt.NDArray[np.int64] | tuple[int, ...],
    bins: int = 400,
    quarter_turns: int = 0,
    plane: npt.NDArray[np.float64] | None = None,
) -> None:
    """Top view (right, forward of the upright L) of occupied voxels as a log-density image.

    With ``plane`` (from :func:`sightline.bench.view.path_plane`) the view is
    floor-aligned instead of first-camera-upright.
    """
    from .view import segment_runs, upright

    seg = np.asarray(segments, np.int64)
    if plane is None:
        occupied, path = upright(occupied, quarter_turns), upright(path, quarter_turns)
        occupied, path = occupied[:, [0, 2]], path[:, [0, 2]]
    else:
        occupied, path = occupied @ plane[[0, 1]].T, path @ plane[[0, 1]].T
    pts = np.concatenate((occupied, path)) if occupied.size else path
    if pts.shape[0] == 0:
        return
    lo, hi = np.percentile(pts, 0.5, axis=0), np.percentile(pts, 99.5, axis=0)
    span = float(max(np.max(hi - lo), 1e-6)) * 1.08
    centre = 0.5 * (lo + hi)
    x_edges = np.linspace(centre[0] - span / 2, centre[0] + span / 2, bins + 1)
    z_edges = np.linspace(centre[1] - span / 2, centre[1] + span / 2, bins + 1)
    if occupied.size:
        counts, _, _ = np.histogram2d(occupied[:, 0], occupied[:, 1], bins=(x_edges, z_edges))
        ax.imshow(
            np.log1p(counts.T),
            origin="lower",
            cmap="Greys",
            extent=(x_edges[0], x_edges[-1], z_edges[0], z_edges[-1]),
        )
    colors = ["tab:orange", "tab:cyan", "tab:pink", "tab:olive", "tab:purple"]
    for label, run in segment_runs(seg):
        ax.plot(path[run, 0], path[run, 1], color=colors[label % len(colors)], lw=1.4)
    ax.plot([0], [0], "ks", ms=5)
    ax.set_xlim(x_edges[0], x_edges[-1])
    ax.set_ylim(z_edges[0], z_edges[-1])
    ax.set_aspect("equal")
    ax.set_xlabel("right [map units]", fontsize=7)
    ax.set_ylabel("forward [map units]", fontsize=7)
    ax.tick_params(labelsize=6)


LIVE_PAGE = """<!doctype html>
<meta charset="utf-8"><meta http-equiv="refresh" content="3">
<title>Sightline live review</title>
<style>body{font:14px sans-serif;margin:12px;background:#111;color:#ddd}
img{max-width:100%;display:block;margin:6px 0 18px}h3{margin:4px 0}</style>
<h3>Latest map update: prior &rarr; posterior (redrawn at every keyframe)</h3>
<img src="live.png">
<h3>Run health so far</h3>
<img src="live_health.png">
<h3>Latest frame: green = pose inlier, red = rejected landmark, yellow = unmapped track;
cyan = to the prior prediction, magenta = to the posterior reprojection (magnified)</h3>
<img src="live_frame.jpg">
<p>Per-frame records: frames.jsonl &middot; per-revision records: updates.jsonl &middot;
every frame: frames/ &middot; every revision: updates/</p>
"""


FRAME_PAGE = """<!doctype html>
<meta charset="utf-8">
<title>Sightline frame browser</title>
<style>
body{font:13px/1.45 system-ui,sans-serif;margin:0;background:#0d0d10;color:#d8d8e0}
#wrap{display:grid;grid-template-columns:minmax(0,1fr) 340px;gap:14px;padding:14px}
img{max-width:100%;border-radius:4px}
#side{background:#16161c;padding:12px;border-radius:6px;height:fit-content}
input[type=range]{width:100%}
b{color:#fff} .k{color:#8fb7ff} .r{color:#ff9a9a}
#bar{display:flex;gap:10px;align-items:center;margin-bottom:8px}
button{background:#262632;color:#ddd;border:0;border-radius:4px;padding:4px 10px;cursor:pointer}
table{border-collapse:collapse} td{padding:1px 6px 1px 0;vertical-align:top}
</style>
<div id="wrap">
  <div>
    <div id="bar">
      <button onclick="step(-1)">&larr;</button>
      <input id="slider" type="range" min="0" max="0" value="0" oninput="show(+this.value)">
      <button onclick="step(1)">&rarr;</button>
      <label><input id="kfonly" type="checkbox" onchange="jumpToNearest()"> keyframes only</label>
    </div>
    <img id="frame" alt="frame">
    <div id="caption" style="color:#8a8a99;margin-top:4px">
      frame image: association colours (green inlier, red rejected, yellow unmapped);
      cyan = to the prior, magenta = to the posterior reprojection, magnified
    </div>
    <h3 style="margin-top:14px">Map update this frame caused (prior &rarr; posterior)</h3>
    <img id="update" alt="map update">
  </div>
  <div id="side">
    <h3 style="margin-top:0">Frame <span id="fid"></span></h3>
    <div id="state"></div>
    <table id="diag"></table>
    <p style="color:#8a8a99">Use the slider, arrow buttons or keyboard &larr; &rarr;.
    Records: frames.jsonl / updates.jsonl.</p>
  </div>
</div>
<script>
const ROWS = __ROWS__;
const slider = document.getElementById('slider');
slider.max = ROWS.length - 1;
const KEYS = [
  ['status','status'],['reason','reason'],['segment','segment'],['provisional','provisional pose'],
  ['tracks','live tracks'],['associations','mapped associations'],['landmarks','landmarks'],
  ['tracked','tracked this frame'],['pnp_inliers','pose inliers'],
  ['pnp_median_px','pose residual [px]'],['pose_image_sigma_px','pose image sigma [px]'],
  ['pixel_sigma_px','pixel sigma [px]'],['prior_median_px','prior error [px]'],
  ['prior_error_px','prior->posterior p50 [px]'],['posterior_error_px','posterior p50 [px]'],
  ['update_improved_share','landmarks improved'],['rejected_landmarks','landmarks dropped'],
  ['kf_trigger','keyframe bits'],['kf_vetoed','keyframe vetoed'],
  ['pose_prior_share','pose from prior'],['relocalized','relocalised'],
  ['bridge_scale','bridge scale'],['median_depth','median depth [u]'],['revision','map revision'],
  ['centre','centre [u]']
];
function step(d){ let i = +slider.value + d; i = Math.max(0, Math.min(ROWS.length-1, i)); slider.value = i; show(i); }
function jumpToNearest(){
  if(!document.getElementById('kfonly').checked) return;
  let i=+slider.value;
  while(i>0 && !ROWS[i].keyframe) i--;
  slider.value=i; show(i);
}
function show(i){
  const r = ROWS[i];
  document.getElementById('fid').textContent = r.frame;
  const img = document.getElementById('frame');
  img.src = 'frames/frame_' + String(r.frame).padStart(5,'0') + '.jpg';
  const upd = document.getElementById('update');
  if (r.revision > 0) { upd.style.display='block'; upd.src = 'updates/rev_' + String(r.revision).padStart(5,'0') + '.png'; }
  else upd.style.display='none';
  const code = Number(r.kf_trigger||0);
  const bits = ['flow-trans','flow-total','support','coverage'];
  const why = bits.filter((_,b)=> code & (1<<b)).join(', ');
  document.getElementById('state').innerHTML =
    '<b class="' + (r.status==='tracking' ? 'k' : 'r') + '">' + r.status + '</b> &middot; ' + r.reason +
    (r.keyframe ? ' &middot; <b>keyframe</b> (' + why + ')' : '');
  let html='';
  for (const [k,label] of KEYS){
    let v = r[k];
    if (v === undefined || v === null) continue;
    if (k === 'centre') v = v.map(x=>x.toFixed(2)).join(', ');
    else if (typeof v === 'number') v = Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(3);
    html += '<tr><td class="k">' + label + '</td><td>' + v + '</td></tr>';
  }
  document.getElementById('diag').innerHTML = html;
}
document.addEventListener('keydown', e=>{ if(e.key==='ArrowLeft') step(-1); if(e.key==='ArrowRight') step(1); });
show(0);
</script>
"""


FRAME_RECORD_KEYS = (
    "frame",
    "status",
    "reason",
    "segment",
    "keyframe",
    "provisional",
    "path_interpolated",
    "path_derived",
    "revision",
    "tracks",
    "associations",
    "landmarks",
    "tracked",
    "track_survival",
    "pnp_inliers",
    "pnp_median_px",
    "pose_image_sigma_px",
    "pixel_sigma_px",
    "prior_median_px",
    "prior_error_px",
    "posterior_error_px",
    "update_improved_share",
    "rejected_landmarks",
    "ba_scale_ratio",
    "ba_free_anchored_share",
    "ba_median_px",
    "coast_increment",
    "step_length",
    "kf_trigger",
    "kf_vetoed",
    "pose_prior_share",
    "relocalized",
    "reloc_best_inliers",
    "reloc_features",
    "reloc_candidates",
    "bridge_scale",
    "median_depth",
    "centre",
)


def frame_records(
    root: Path, keys: Collection[str] | None = FRAME_RECORD_KEYS
) -> list[dict[str, Any]]:
    """The per-frame records of a run, read back from ``root / "frames.jsonl"``.

    ``root`` is the review directory.  One record per logged frame, in logging order;
    ``keys`` selects the fields kept (default: the frame browser's), ``None`` keeps every
    field.  Blank lines are skipped, so a log that is still being written can be read.
    """
    rows: list[dict[str, Any]] = []
    with (root / "frames.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            rows.append(record if keys is None else {k: record[k] for k in keys if k in record})
    return rows


def write_frame_page(root: Path) -> Path:
    """Rebuild ``index.html`` of a finished run (see :meth:`ReviewWriter._frame_browser`)."""
    page = root / "index.html"
    page.write_text(build_frame_page(frame_records(root)), encoding="utf-8")
    return page


def build_frame_page(rows: list[dict[str, Any]]) -> str:
    """The frame browser page with ``rows`` inlined (see ReviewWriter._frame_browser)."""
    return FRAME_PAGE.replace("__ROWS__", json.dumps(rows))


def _available_gb() -> float:
    """Memory the kernel says is still available to a new allocation, in GB."""
    try:
        with open("/proc/meminfo", encoding="ascii") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1e6
    except OSError:
        pass
    return float("inf")


def _render(figure: bytes, path: str, options: dict[str, Any], live: str | None) -> None:
    """Draw a pickled Matplotlib figure to ``path`` (worker process), then publish it.

    Rendering is 60 % of review time (20.0 of 33.4 s over 300 frames of a test recording) and
    pickling the same figures 3.4 s, so drawing in workers keeps it off the frame loop.
    """
    import matplotlib
    import matplotlib.pyplot as plt

    matplotlib.use("Agg")
    fig = pickle.loads(figure)
    target = Path(path)
    # Both names must be unique per worker: consecutive tasks render to the same live
    # chart (or the same live staging file), and a shared temp name lost the file to the
    # sibling's rename (FileNotFoundError: it killed two A/B arms after their work was
    # done and the first full run at frame ~4,000 before the map was saved).
    tmp = target.with_name(f"{target.stem}.{os.getpid()}.tmp{target.suffix}")
    try:
        fig.savefig(tmp, **options)
        os.replace(tmp, target)
        if live is not None:
            published = Path(live)
            staging = published.with_name(f"{published.stem}.{os.getpid()}.tmp{published.suffix}")
            staging.write_bytes(target.read_bytes())
            os.replace(staging, published)
    finally:
        # Workers are long-lived: an unclosed figure keeps its axes, artists and point
        # arrays alive for the rest of the run (8 GB RSS per worker after two hours).
        plt.close(fig)


class ReviewWriter:
    """Writes review artifacts while a video is processed (see module docstring)."""

    def __init__(
        self,
        directory: str | Path,
        *,
        camera: Camera | None = None,
        view_width: int = 1280,
        render_width: int = 640,
        max_points: int = 40000,
        growth_points: int = 20000,
        vector_gain: float = 20.0,
        quarter_turns: int = 0,
    ) -> None:
        import matplotlib

        matplotlib.use("Agg")
        self.root = Path(directory)
        for sub, pattern in (
            ("frames", "frame_*.jpg"),
            ("updates", "rev_*.png"),
            ("surface", "rev_*.npz"),
        ):
            (self.root / sub).mkdir(parents=True, exist_ok=True)
            # A shorter run must not inherit panels of an earlier one (they would be
            # spliced into the animations and counted as revisions).
            for stale in (self.root / sub).glob(pattern):
                stale.unlink()
        self.view_width = int(view_width)
        self.render_width = int(render_width)
        self.max_points = int(max_points)
        self.growth_points = int(growth_points)
        self.vector_gain = float(vector_gain)  # display magnification of residual vectors
        self.quarter_turns = int(quarter_turns)  # clockwise, to show the image upright
        # Spawned (not forked) workers: the parent holds OpenCV and BLAS thread pools.
        # A worker holds a rendered figure's artists (~2.5 GB peak on a dense growth
        # panel), so the pool is bounded by memory as well as cores.
        workers = max(1, min(4, (os.cpu_count() or 2) // 8))
        self._pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"))
        self._pending: deque[Future[None]] = deque()
        self._max_pending = workers  # each pickled panel is ~9 MB
        self.camera = camera
        self.hfov_rad = 2.0 * float(np.arctan(camera.width / (2.0 * camera.fx))) if camera else None
        self._prior = MapState.empty()
        # Surface points of ``self._prior``: computed once per revision and reused as the
        # next revision's PRIOR set instead of recomputing the whole map twice.
        self._prior_surface: tuple[npt.NDArray[np.float64], npt.NDArray[np.float32]] | None = None
        self._review_skips = 0
        self._log = (self.root / "frames.jsonl").open("w", encoding="utf-8")
        self._updates = (self.root / "updates.jsonl").open("w", encoding="utf-8")
        # rolling per-frame and per-revision series for the live health chart
        self._frame_series: list[tuple[float, ...]] = []
        self._revision_series: list[tuple[float, ...]] = []
        (self.root / "live.html").write_text(LIVE_PAGE, encoding="utf-8")

    def rewrite_centres(
        self, centres: dict[int, npt.NDArray[np.float64]], *, flag: str = "path_interpolated"
    ) -> None:
        """Correct the recorded centre of frames whose pose is known only later.

        Two cases, both a matter of *when* the record was written rather than of what was
        measured: a provisional frame's centre is written before the gap it belongs to has
        closed (:func:`sightline.bench.video.continuous_path`), and every accepted frame's
        centre is written before the keyframe it hangs off has been adjusted for the last
        time (``Estimator.final_path``).  Only ``centre`` and ``flag`` change: status,
        diagnostics and the panels stay as the estimator produced them.
        """
        self._log.flush()
        path = self.root / "frames.jsonl"
        patched: list[str] = []
        for record in frame_records(self.root, keys=None):
            centre = centres.get(int(record["frame"]))
            if centre is not None:
                record["centre"] = [round(float(value), 5) for value in centre]
                record[flag] = 1.0
            patched.append(json.dumps(record))
        path.write_text("\n".join(patched) + "\n", encoding="utf-8")

    def _submit(self, fig: Any, path: Path, live: Path | None = None, **options: Any) -> None:
        """Hand a finished figure to a worker; bounded so memory stays flat."""
        import matplotlib.pyplot as plt

        blob = pickle.dumps(fig)
        plt.close(fig)
        while len(self._pending) >= self._max_pending:
            self._pending.popleft().result()
        self._pending.append(
            self._pool.submit(_render, blob, str(path), options, str(live) if live else None)
        )

    def _drain(self) -> None:
        while self._pending:
            self._pending.popleft().result()

    def _upright(self, points: npt.ArrayLike) -> npt.NDArray[np.float64]:
        from .view import upright

        return upright(points, self.quarter_turns)

    def _display(
        self, points: npt.ArrayLike, plane: npt.NDArray[np.float64] | None = None
    ) -> npt.NDArray[np.float64]:
        from .view import to_display

        return to_display(points, self.quarter_turns, plane)

    # ------------------------------------------------------------- per frame
    def frame(self, snapshot: Snapshot, image: npt.NDArray[np.uint8], step_seconds: float) -> None:
        record: dict[str, Any] = {
            "frame": snapshot.frame_id,
            "t": snapshot.timestamp_s,
            "status": snapshot.status.value,
            "reason": snapshot.reason,
            "keyframe": snapshot.keyframe,
            "provisional": snapshot.provisional,
            "revision": snapshot.map.revision,
            "step_s": round(step_seconds, 4),
            "centre": snapshot.pose.origin_in_target().round(5).tolist()
            if snapshot.pose is not None
            else None,
        }
        record.update(
            {k: (round(v, 5) if np.isfinite(v) else None) for k, v in snapshot.diagnostics}
        )
        # Did the pose update help?  Per landmark track, the residual after the fit
        # against the prediction error before it; the share that improved is a direct
        # frame-by-frame check on whether the update earned its change.
        tracks_view = snapshot.tracks
        if (
            tracks_view is not None
            and tracks_view.predicted is not None
            and tracks_view.reprojected is not None
        ):
            both = np.all(np.isfinite(tracks_view.predicted), axis=1) & np.all(
                np.isfinite(tracks_view.reprojected), axis=1
            )
            if both.any():
                pixels = tracks_view.pixels[both].astype(np.float64)
                before = np.linalg.norm(pixels - tracks_view.predicted[both], axis=1)
                after = np.linalg.norm(pixels - tracks_view.reprojected[both], axis=1)
                record["prior_error_px"] = round(float(np.median(before)), 4)
                record["posterior_error_px"] = round(float(np.median(after)), 4)
                record["update_improved_share"] = round(float(np.mean(after < before)), 4)
        self._log.write(json.dumps(record) + "\n")
        self._log.flush()
        d = dict(snapshot.diagnostics)
        self._frame_series.append(
            (
                float(snapshot.frame_id),
                1.0 if snapshot.accepted else 0.0,
                d.get("tracks", np.nan),
                d.get("pnp_inliers", np.nan),
                d.get("pnp_median_px", np.nan),
                d.get("pixel_sigma_px", np.nan),
                d.get("pnp_coverage", np.nan),
                float(step_seconds),
                d.get("prior_median_px", np.nan),
            )
        )
        view = self._tracks_view(snapshot, image)
        cv2.imwrite(
            str(self.root / "frames" / f"frame_{snapshot.frame_id:05d}.jpg"),
            view,
            [cv2.IMWRITE_JPEG_QUALITY, 88],
        )
        self._atomic_image(self.root / "live_frame.jpg", view)
        if snapshot.map.revision != self._prior.revision:
            if _available_gb() > 4.0:
                self._update_panel(snapshot, view)
            else:
                # Resource guard, not a modelling choice: the map and its records are the
                # product, the pictures are not worth an out-of-memory kill.  The skipped
                # revisions are counted and reported in the run summary.
                self._review_skips += 1
            self._prior = snapshot.map

    def _surface(self, occupancy: Any) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float32]]:
        """Zero crossings of a grid's fused distance field: the map's surface estimate."""
        from .view import surface_zero_crossings

        points, _sigma, grey_out = surface_zero_crossings(
            unpack_voxel_keys(occupancy.keys),
            occupancy.distance.astype(np.float32),
            occupancy.weight.astype(np.float32),
            occupancy.intensity.astype(np.float32),
            occupancy.resolution,
            max_points=8 * self.max_points,
            max_sigma_voxels=6.0,
        )
        return np.asarray(points, np.float64), grey_out

    def _tracks_view(
        self, snapshot: Snapshot, image: npt.NDArray[np.uint8]
    ) -> npt.NDArray[np.uint8]:
        scale = self.view_width / image.shape[1]
        small = cv2.resize(
            image,
            (self.view_width, round(image.shape[0] * scale)),
            interpolation=cv2.INTER_AREA,
        )
        code = cv2.COLOR_RGB2BGR if small.ndim == 3 else cv2.COLOR_GRAY2BGR
        view: npt.NDArray[np.uint8] = np.asarray(cv2.cvtColor(small, code), np.uint8)
        if snapshot.tracks is not None:
            t = snapshot.tracks
            colors = np.where(
                t.inlier[:, None],
                (60, 220, 60),
                np.where(t.mapped[:, None], (40, 40, 235), (0, 215, 235)),
            )
            # Pose update of this frame, per landmark track: from the measured pixel to
            # where the prior pose predicted it (cyan) and to where the posterior pose
            # puts it (magenta).  Sub-pixel at this size, so vectors are magnified.
            base = (t.pixels.astype(np.float64) + 0.5) * scale - 0.5
            for target, colour in ((t.predicted, (235, 200, 0)), (t.reprojected, (220, 0, 220))):
                assert target is not None
                ok = np.all(np.isfinite(target), axis=1)
                if ok.any():
                    tips = base[ok] + self.vector_gain * scale * (
                        target[ok].astype(np.float64) - t.pixels[ok]
                    )
                    segments = np.rint(np.stack((base[ok], tips), axis=1)).astype(np.int32)
                    cv2.polylines(view, list(segments), False, colour, 1, cv2.LINE_AA)
            for (u, v), color in zip(base, colors, strict=True):
                cv2.circle(
                    view,
                    (round(u), round(v)),
                    2,
                    tuple(int(c) for c in color),
                    -1,
                    cv2.LINE_AA,
                )
        d = dict(snapshot.diagnostics)
        lines = [
            f"frame {snapshot.frame_id}  t={snapshot.timestamp_s:.3f}s  "
            f"{snapshot.status.value}  {snapshot.reason}",
            f"tracks {d.get('tracks', 0):.0f}  "
            f"landmark assoc {d.get('associations', float('nan')):.0f}  "
            f"PnP inliers {d.get('pnp_inliers', float('nan')):.0f}  "
            f"reacquired {d.get('reacquired', 0):.0f}  "
            f"segment {d.get('segment', 0):.0f}  revision {snapshot.map.revision}",
            f"pose update: prior off by {d.get('prior_median_px', float('nan')):.2f} px (median)"
            f" -> posterior residual {d.get('pnp_median_px', float('nan')):.2f} px   "
            f"vectors x{self.vector_gain:g}: cyan = to prior, magenta = to posterior",
        ]
        view = np.ascontiguousarray(np.rot90(view, -self.quarter_turns))
        # Wrap to the image width (a portrait frame is narrow), at field boundaries.
        wrapped: list[str] = []
        for line in lines:
            current = ""
            for field in line.split("  "):
                candidate = f"{current}  {field}" if current else field
                width = cv2.getTextSize(candidate, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0]
                if current and width > view.shape[1] - 20:
                    wrapped.append(current)
                    current = field.strip()
                else:
                    current = candidate
            wrapped.append(current)
        # A dark band behind thin text stays legible on sky and on foliage alike.
        band = 12 + 22 * len(wrapped)
        view[:band] = (0.35 * view[:band]).astype(np.uint8)
        for i, text in enumerate(wrapped):
            cv2.putText(
                view,
                text,
                (10, 22 + 22 * i),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
        return view

    def _update_panel(self, snapshot: Snapshot, view: npt.NDArray[np.uint8]) -> None:
        """One prior -> posterior panel, framed around the camera that caused the update.

        Every view shows the same three sets of *surface points* (zero crossings of
        the fused field): kept (in both maps), new (posterior only) and removed
        (prior only).  A point counts as kept when the other map has a surface point
        within one voxel edge.  The 3D and top views are local - their extent is the
        depth reached by the surface this camera sees - so the panel stays readable
        when the map has grown to hundreds of units; an inset locates the window in
        the whole map.
        """
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle
        from scipy.spatial import cKDTree

        prior, post = self._prior.occupancy, snapshot.map.occupancy
        pose = snapshot.pose if snapshot.pose is not None else snapshot.map.keyframe_poses[-1]
        empty3 = np.empty((0, 3))
        if self._prior_surface is not None:
            prior_pts, _ = self._prior_surface
        else:
            prior_pts = self._surface(prior)[0] if prior.keys.size else empty3
        post_pts, post_grey = self._surface(post) if post.keys.size else (empty3, np.empty(0))
        self._prior_surface = (post_pts, np.asarray(post_grey, np.float32))
        edge = float(post.resolution)
        if prior_pts.shape[0] and post_pts.shape[0]:
            is_new = cKDTree(prior_pts).query(post_pts, distance_upper_bound=edge)[0] > edge
            gone = cKDTree(post_pts).query(prior_pts, distance_upper_bound=edge)[0] > edge
        else:
            is_new = np.ones(post_pts.shape[0], bool)
            gone = np.ones(prior_pts.shape[0], bool)
        removed_pts = prior_pts[gone]

        # Local extent: the 90th percentile depth of the surface inside this view.
        cam_post = post_pts @ pose.R.T + pose.t
        cam_removed = removed_pts @ pose.R.T + pose.t
        tan_half = np.tan(0.5 * (self.hfov_rad if self.hfov_rad is not None else np.radians(100.0)))

        def in_view(cam: npt.NDArray[np.float64], limit: float) -> npt.NDArray[np.bool_]:
            z = cam[:, 2]
            ok = (z > 0) & (z < limit) & (np.abs(cam[:, 0]) < tan_half * z)
            return np.asarray(ok & (np.abs(cam[:, 1]) < tan_half * z), dtype=np.bool_)

        seen = in_view(cam_post, np.inf)
        reach = float(np.percentile(cam_post[seen, 2], 90)) if seen.any() else 1.0
        local = in_view(cam_post, reach)
        local_removed = in_view(cam_removed, reach)

        fig = plt.figure(figsize=(18, 10))
        grid = fig.add_gridspec(2, 3, hspace=0.18, wspace=0.08)
        ax = fig.add_subplot(grid[0, 0])
        ax.imshow(view[:, :, ::-1])
        ax.set_axis_off()
        ax.set_title(
            "frame: green = pose inlier, red = rejected landmark, yellow = unmapped track",
            fontsize=8,
        )

        # Image space: the map as this camera would see it, before and after the update.
        record: dict[str, Any] = {}
        if self.camera is not None:
            depth_prior, depth_post = (
                np.rot90(
                    render_depth(
                        pts, pose, self.camera, self.render_width, float(grid_.resolution)
                    ),
                    -self.quarter_turns,
                )
                for pts, grid_ in ((prior_pts, prior), (post_pts, post))
            )
            finite = depth_post[np.isfinite(depth_post)]
            lo, hi = np.percentile(finite, [2, 98]) if finite.size else (1.0, 2.0)
            for column, (depth, name) in enumerate(
                ((depth_prior, "PRIOR"), (depth_post, "POSTERIOR"))
            ):
                axd = fig.add_subplot(grid[0, 1 + column])
                axd.imshow(
                    view[:, :, ::-1].mean(axis=2),
                    cmap="gray",
                    alpha=0.35,
                    extent=(0, depth.shape[1], depth.shape[0], 0),
                )
                shown = axd.imshow(depth, cmap="turbo_r", vmin=lo, vmax=hi, interpolation="nearest")
                axd.set_axis_off()
                cover = float(np.mean(np.isfinite(depth)))
                axd.set_title(
                    f"{name} surface seen from this camera (depth; {100 * cover:.1f} % of pixels)",
                    fontsize=8,
                )
                record[f"{name.lower()}_view_cover"] = round(cover, 4)
            fig.colorbar(shown, ax=axd, fraction=0.025, pad=0.01, label="depth [map units]")

        # Local 3D in the camera frame: kept in observed grey, new green, removed red.
        ax3 = fig.add_subplot(grid[1, 0], projection="3d")
        for mask, colour, size in (
            (local & ~is_new, None, 2.0),
            (local & is_new, "limegreen", 5.0),
        ):
            idx = np.flatnonzero(mask)
            idx = idx[_decimate(idx.size, self.max_points)]
            if idx.size:
                d = self._display(cam_post[idx])
                c = (
                    np.repeat(np.nan_to_num(post_grey[idx], nan=0.5)[:, None], 3, axis=1)
                    if colour is None
                    else colour
                )
                ax3.scatter(d[:, 0], d[:, 1], d[:, 2], s=size, c=c, depthshade=False, linewidths=0)
        if local_removed.any():
            d = self._display(
                cam_removed[local_removed][_decimate(int(local_removed.sum()), self.max_points)]
            )
            ax3.scatter(d[:, 0], d[:, 1], d[:, 2], s=5.0, c="red", depthshade=False, linewidths=0)
        ax3.scatter([0], [0], [0], s=60, c="black", marker="^", depthshade=False)
        half = 0.5 * reach
        ax3.set_xlim(-half, half)
        ax3.set_ylim(0, reach)
        ax3.set_zlim(-half, half)
        ax3.set_box_aspect((1, 1, 1))
        ax3.view_init(elev=18, azim=-62)
        ax3.set_xlabel("right", fontsize=7)
        ax3.set_ylabel("forward", fontsize=7)
        ax3.set_zlabel("up", fontsize=7)
        ax3.tick_params(labelsize=6)
        ax3.set_title(
            f"surface in view (camera frame, to depth {reach:.3g} u)\n"
            "grey kept, green new, red removed",
            fontsize=8,
        )

        # Local top view (x-z of L) around the camera, same three sets, plus the path.
        axb = fig.add_subplot(grid[1, 1])
        centre = self._upright(pose.origin_in_target())[0]
        forward = self._upright(pose.R[2])[0]
        middle = centre[[0, 2]] + 0.5 * reach * forward[[0, 2]]
        window = 0.75 * reach
        top_post = self._upright(post_pts)
        for pts, colour, size in (
            (top_post[~is_new], "0.35", 1.0),
            (top_post[is_new], "limegreen", 3.0),
            (self._upright(removed_pts), "red", 3.0),
        ):
            near = np.all(np.abs(pts[:, [0, 2]] - middle) < window, axis=1)
            idx = np.flatnonzero(near)
            idx = idx[_decimate(idx.size, self.max_points)]
            axb.scatter(pts[idx, 0], pts[idx, 2], s=size, c=colour, linewidths=0)
        path = snapshot.map.keyframe_centres
        top_path = self._upright(path)
        axb.plot(top_path[:, 0], top_path[:, 2], color="tab:orange", lw=1.4)
        axb.plot([centre[0]], [centre[2]], "k^", ms=7)
        axb.arrow(
            centre[0],
            centre[2],
            0.25 * window * forward[0],
            0.25 * window * forward[2],
            color="black",
            width=0.01 * window,
            length_includes_head=True,
        )
        axb.set_xlim(middle[0] - window, middle[0] + window)
        axb.set_ylim(middle[1] - window, middle[1] + window)
        axb.set_aspect("equal")
        axb.set_xlabel("right [map units]", fontsize=7)
        axb.set_ylabel("forward [map units]", fontsize=7)
        axb.tick_params(labelsize=6)
        axb.set_title("local top view (upright L); inset: whole map", fontsize=8)
        inset = axb.inset_axes((0.68, 0.66, 0.31, 0.33))
        birdseye(
            inset,
            post_pts,
            path,
            snapshot.map.keyframe_segments,
            bins=120,
            quarter_turns=self.quarter_turns,
        )
        # Opaque so the inset locates the window instead of being read as map data.
        inset.set_facecolor("white")
        inset.patch.set_alpha(1.0)
        for spine in inset.spines.values():
            spine.set_edgecolor("0.2")
        inset.add_patch(
            Rectangle(
                (middle[0] - window, middle[1] - window),
                2 * window,
                2 * window,
                fill=False,
                edgecolor="red",
                linewidth=1.2,
            )
        )
        inset.set_xlabel("")
        inset.set_ylabel("")
        inset.set_xticks([])
        inset.set_yticks([])

        axt = fig.add_subplot(grid[1, 2])
        axt.set_axis_off()
        dd = dict(snapshot.diagnostics)

        def g(name: str) -> float:
            return float(dd.get(name, np.nan))

        occupied_prior = int((prior.log_odds > 0).sum()) if prior.keys.size else 0
        occupied_post = int((post.log_odds > 0).sum())
        lines = [
            f"frame {snapshot.frame_id}  t={snapshot.timestamp_s:.2f}s  {snapshot.reason}",
            f"segment {g('segment'):.0f}  keyframes {len(snapshot.map.keyframe_ids)}  "
            f"revision {self._prior.revision} -> {snapshot.map.revision}",
            "",
            f"pose    PnP {g('pnp_inliers'):.0f}/{g('associations'):.0f} inliers, "
            f"coverage {g('pnp_coverage'):.2f}",
            f"        median residual {g('pnp_median_px'):.2f} px, "
            f"pixel sigma {g('pixel_sigma_px'):.2f} px",
            f"tracks  {g('tracks'):.0f} live, {g('associations'):.0f} mapped, "
            f"{g('detected'):.0f} new, {g('reacquired'):.0f} re-acquired",
            f"struct  +{g('new_landmarks'):.0f} landmarks, {g('removed_landmarks'):.0f} removed, "
            f"total {snapshot.map.landmarks.count:,}",
            f"BA      accepted {g('ba_accepted'):.0f}, median {g('ba_median_px'):.2f} px, "
            f"cost ratio {g('ba_cost_ratio'):.3f}",
            f"dense   {g('dense_pairs'):.0f} pixel pairs, "
            f"partner {g('dense_partner_age'):.0f} frames back "
            f"({g('dense_partner_count'):.0f} partners fused)",
            f"        range sigma scale {g('range_sigma_scale'):.2f} (measured), "
            f"{g('dense_unconfirmed'):.0f} unconfirmed, "
            f"{g('dense_fusion_contradicted'):.0f} dropped by fusion",
            "",
            f"surface {prior_pts.shape[0]:,} -> {post_pts.shape[0]:,} points",
            f"        +{int(is_new.sum()):,} new, -{int(gone.sum()):,} removed",
            f"        in view: {int(local.sum()):,} (+{int((local & is_new).sum()):,} "
            f"/ -{int(local_removed.sum()):,})",
            f"voxels  edge {edge:.4g} u, observed {post.keys.size:,}",
            f"        P>0.5: {occupied_prior:,} -> {occupied_post:,}",
            "",
            "surface = zero crossings of the fused distance field",
            "unknown space is not drawn; map unit = first baseline",
        ]
        axt.text(0.0, 1.0, "\n".join(lines), va="top", ha="left", family="monospace", fontsize=9)
        path_png = self.root / "updates" / f"rev_{snapshot.map.revision:05d}.png"
        self._submit(fig, path_png, self.root / "live.png", dpi=80, bbox_inches="tight")
        record.update(
            {
                "revision": snapshot.map.revision,
                "frame": snapshot.frame_id,
                "observed": int(post.keys.size),
                "surface_prior": int(prior_pts.shape[0]),
                "surface_posterior": int(post_pts.shape[0]),
                "surface_new": int(is_new.sum()),
                "surface_removed": int(gone.sum()),
                "local_surface": int(local.sum()),
                "local_reach": round(reach, 4),
                "occupied_prior": occupied_prior,
                "occupied_posterior": occupied_post,
                "landmarks": snapshot.map.landmarks.count,
                "keyframes": len(snapshot.map.keyframe_ids),
            }
        )
        self._updates.write(json.dumps(record) + "\n")
        self._updates.flush()
        # This revision's surface mesh (decimated faces): the frames of the 3D growth
        # animation.  A face is new when its centroid is more than one voxel edge from
        # every prior surface point - the same test as for the points above.
        from .view import surface_mesh

        vertices, quads, _, vertex_grey = (
            surface_mesh(
                unpack_voxel_keys(post.keys),
                post.distance.astype(np.float32),
                post.weight.astype(np.float32),
                post.intensity.astype(np.float32),
                post.resolution,
                6.0,
            )
            if post.keys.size
            else (np.zeros((0, 3)), np.zeros((0, 4), np.int64), None, np.zeros(0, np.float32))
        )
        quads = quads[_decimate(quads.shape[0], self.growth_points)]
        centroid = vertices[quads].mean(axis=1) if quads.size else np.zeros((0, 3))
        face_new = (
            cKDTree(prior_pts).query(centroid, distance_upper_bound=edge)[0] > edge
            if prior_pts.shape[0] and quads.size
            else np.ones(quads.shape[0], bool)
        )
        np.savez_compressed(
            self.root / "surface" / f"rev_{snapshot.map.revision:05d}.npz",
            corners=vertices[quads].astype(np.float32),  # (F, 4, 3) quad corners in L
            face_grey=vertex_grey[quads].mean(axis=1).astype(np.float32),
            face_new=face_new,
            rotation=pose.R,
            translation=pose.t,
            frame=np.int64(snapshot.frame_id),
            path=np.asarray(snapshot.map.keyframe_centres, np.float32),
        )
        self._revision_series.append(
            (
                float(snapshot.frame_id),
                float(post_pts.shape[0]),
                float(is_new.sum()),
                float(gone.sum()),
                g("range_sigma_scale"),
                float(snapshot.map.landmarks.count),
            )
        )
        self._health_chart()

    def _health_chart(self) -> None:
        """Rolling run health (``live_health.png``), redrawn at every map revision.

        Six time series over the frame index, so the quality of a run can be judged
        while it is working: acceptance and track count, pose support, innovation
        against the measured pixel sigma, image coverage, the surface and its
        per-revision change, and step time.
        """
        import matplotlib.pyplot as plt

        f = np.array(self._frame_series, float)
        r = np.array(self._revision_series, float)
        fig, axes = plt.subplots(3, 2, figsize=(14, 8), sharex=True)
        x = f[:, 0]
        ax = axes[0, 0]
        ax.plot(x, f[:, 2], lw=0.9, label="live tracks")
        ax.plot(x, f[:, 3], lw=0.9, label="pose inliers")
        rejected = f[:, 1] == 0
        if rejected.any():
            ax.plot(x[rejected], np.zeros(int(rejected.sum())), "rx", ms=5, label="no pose")
        ax.set_title(f"tracks and pose support  (accepted {int(f[:, 1].sum())}/{f.shape[0]})")
        ax.legend(fontsize=7)
        ax = axes[0, 1]
        ax.plot(x, f[:, 8], lw=0.7, color="tab:cyan", label="prior prediction error [px]")
        ax.plot(x, f[:, 4], lw=0.9, color="tab:purple", label="posterior residual [px]")
        ax.plot(x, f[:, 5], lw=1.2, color="tab:orange", label="measured pixel sigma [px]")
        ax.set_yscale("log")
        ax.set_title("pose update per frame: prior error -> posterior residual, vs gate sigma")
        ax.legend(fontsize=7)
        ax = axes[1, 0]
        ax.plot(x, f[:, 6], lw=0.9)
        ax.set_ylim(0, 1)
        ax.set_title("image coverage of pose inliers (share of grid cells)")
        ax = axes[1, 1]
        ax.plot(r[:, 0], r[:, 1], lw=1.2, color="k", label="surface points")
        ax.plot(r[:, 0], r[:, 5], lw=0.9, color="tab:red", label="landmarks")
        ax.set_yscale("log")
        ax.set_title("map size")
        ax.legend(fontsize=7)
        ax = axes[2, 0]
        ax.bar(r[:, 0], r[:, 2], width=2.0, color="limegreen", label="new")
        ax.bar(r[:, 0], -r[:, 3], width=2.0, color="red", label="removed")
        twin = ax.twinx()
        twin.plot(r[:, 0], r[:, 4], color="tab:blue", lw=1.0)
        twin.set_ylabel("range sigma scale (blue)", fontsize=7)
        ax.set_title("surface change per revision; measured dense range-sigma scale")
        ax.legend(fontsize=7, loc="upper left")
        ax.set_xlabel("frame")
        ax = axes[2, 1]
        ax.semilogy(x, f[:, 7], lw=0.8)
        ax.set_title(f"step time [s]  (total {f[:, 7].sum():.0f} s)")
        ax.set_xlabel("frame")
        fig.tight_layout()
        self._submit(fig, self.root / "live_health.png", dpi=80)

    def _growth_animation(self) -> Path | None:
        """``map_growth.mp4``: the whole 3D surface after every revision, fixed axes.

        Kept surface is drawn in its observed grey, the points added by that revision
        in green; the keyframe path so far and the current camera (with its optical
        axis) are overlaid and the view rotates slowly.  The extents are those of the
        final map so that growth and corrections are seen in one frame of reference.
        """
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection

        files = sorted((self.root / "surface").glob("rev_*.npz"))
        if not files:
            return None
        with np.load(files[-1]) as last:
            final = np.concatenate(
                (self._display(last["corners"].reshape(-1, 3)), self._display(last["path"]))
            )
        low, high = np.percentile(final, 1, axis=0), np.percentile(final, 99, axis=0)
        centre, half = 0.5 * (low + high), 0.55 * float(np.max(high - low))
        out_dir = self.root / "growth"
        out_dir.mkdir(exist_ok=True)
        for stale in out_dir.glob("growth_*.png"):
            stale.unlink()
        images: list[Path] = []
        for k, file in enumerate(files):
            with np.load(file) as data:
                corners, face_grey, face_new = data["corners"], data["face_grey"], data["face_new"]
                rotation, translation = data["rotation"], data["translation"]
                path, frame_id = data["path"], int(data["frame"])
            fig = plt.figure(figsize=(11, 8))
            ax = fig.add_subplot(111, projection="3d")
            if corners.shape[0]:
                quad = self._display(corners.reshape(-1, 3)).reshape(-1, 4, 3)
                normal = np.cross(quad[:, 2] - quad[:, 0], quad[:, 3] - quad[:, 1])
                normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
                lambert = 0.3 + 0.7 * np.abs(normal @ np.array([0.39, -0.48, 0.78]))
                shade = lambert * (0.35 + 0.65 * np.clip(face_grey, 0.0, 1.0) ** 0.5)
                rgba = np.column_stack((np.repeat(shade[:, None], 3, axis=1), np.ones(shade.size)))
                rgba[face_new, :3] = np.array([0.2, 0.8, 0.2]) * lambert[face_new, None]
                ax.add_collection3d(
                    Poly3DCollection(quad, facecolors=rgba, edgecolors="none", linewidths=0)
                )
            track = self._display(path)
            ax.plot(*track.T, color="tab:orange", lw=1.6)
            cam_centre = -rotation.T @ translation
            tip = cam_centre + 0.08 * half * rotation[2]
            both = self._display(np.vstack((cam_centre, tip)))
            ax.plot(*both.T, color="k", lw=2.0)
            ax.scatter(*both[:1].T, s=40, c="k", marker="^", depthshade=False)
            ax.set_xlim(centre[0] - half, centre[0] + half)
            ax.set_ylim(centre[1] - half, centre[1] + half)
            ax.set_zlim(centre[2] - half, centre[2] + half)
            ax.set_box_aspect((1, 1, 1))
            ax.set_xlabel("right [map units]")
            ax.set_ylabel("forward [map units]")
            ax.set_zlabel("up [map units]")
            ax.view_init(elev=28, azim=-70 + 60.0 * k / max(len(files) - 1, 1))
            ax.set_title(
                f"revision {k + 1}/{len(files)}  frame {frame_id}  "
                f"{corners.shape[0]:,} surface faces drawn, {int(face_new.sum()):,} new (green)",
                fontsize=9,
            )
            image = out_dir / f"growth_{k:05d}.png"
            fig.savefig(image, dpi=80)
            plt.close(fig)
            images.append(image)
        return encode_images(images, self.root / "map_growth.mp4", fps=6)

    @staticmethod
    def _atomic_image(path: Path, image: npt.NDArray[np.uint8]) -> None:
        tmp = path.with_name(path.stem + ".tmp" + path.suffix)
        cv2.imwrite(str(tmp), image, [cv2.IMWRITE_JPEG_QUALITY, 88])
        os.replace(tmp, path)

    # ------------------------------------------------------------- after run
    def finish(self, history: StepHistory, final_map: MapState) -> dict[str, str]:
        import matplotlib.pyplot as plt

        from .view import build_figure

        self._log.close()
        self._updates.close()
        self._drain()  # every panel exists before the animations are encoded
        self._pool.shutdown()
        outputs: dict[str, str] = {}
        result = result_from_map(final_map, history)
        # The final views are floor-aligned: the walk-through's path defines the ground
        # plane, so the vertical axis is vertical and the plan is the plan (the map's own
        # frame is the tilted first camera's, which made every 3D view read as a slab).
        from .view import path_plane

        plane = path_plane(final_map.keyframe_centres)
        # Every final view draws the same quantity as the panels: the
        # surface vertices of the fused field (P > 0.5 cells are a small, sigma-
        # dependent subset of it).  The top view is a 2D density image: a 3D axis
        # seen from straight above collapses its vertical labels into one stack.
        for name, elev, azim in (
            ("perspective", 30.0, -70.0),
            ("side", 0.0, -90.0),
            ("front", 0.0, 0.0),
        ):
            figure, _ = build_figure(
                result,
                elevation=elev,
                azimuth=azim,
                max_cells=150000,
                colour="surface",
                plane=plane,
            )
            path = self.root / f"final_{name}.png"
            figure.savefig(path, dpi=140)
            plt.close(figure)
            outputs[f"final_{name}"] = str(path)
        surface = self._surface(final_map.occupancy)[0] if final_map.occupancy.keys.size else None
        figure, axis = plt.subplots(figsize=(11.0, 9.0))
        birdseye(
            axis,
            surface if surface is not None else np.empty((0, 3)),
            final_map.keyframe_centres,
            final_map.keyframe_segments,
            bins=600,
            quarter_turns=self.quarter_turns,
            plane=plane,
        )
        axis.set_aspect("equal")
        axis.set_xlabel("right [map units]")
        axis.set_ylabel("forward [map units]")
        axis.set_title(
            f"top view: surface vertex density (log), revision {final_map.revision}; "
            "orange = keyframe path; map unit = first baseline"
        )
        path = self.root / "final_top.png"
        figure.savefig(path, dpi=140)
        plt.close(figure)
        outputs["final_top"] = str(path)
        outputs["diagnostics"] = str(self._diagnostics(history))
        outputs["frame_browser"] = str(self._frame_browser())
        updates = sorted((self.root / "updates").glob("rev_*.png"))
        if updates:
            outputs["map_updates"] = str(
                encode_images(updates, self.root / "map_updates.mp4", fps=4)
            )
        frames = sorted((self.root / "frames").glob("frame_*.jpg"))
        if frames:
            outputs["frames"] = str(encode_images(frames, self.root / "frames.mp4", fps=10))
        growth = self._growth_animation()
        if growth is not None:
            outputs["map_growth"] = str(growth)
        if self._review_skips:
            outputs["review_skipped_revisions"] = str(self._review_skips)
        return outputs

    def _frame_browser(self) -> Path:
        """``index.html``: every frame's record and panels, scrubbable offline.

        The records are inlined (a ``file://`` page cannot fetch), so the run can be
        inspected frame by frame - status and reason, pose inliers and sigma, prior and
        posterior error, keyframe triggers, the association image and the prior ->
        posterior map panel the frame caused - without a server or a notebook.
        """
        return write_frame_page(self.root)

    def _diagnostics(self, history: StepHistory) -> Path:
        import matplotlib.pyplot as plt

        f = history.frame_ids
        fig, axes = plt.subplots(6, 1, figsize=(14, 16), sharex=True)
        code = {"tracking": 2, "initializing": 1, "rejected": 0, "no_features": -1}
        axes[0].plot(f, [code[s] for s in history.statuses], drawstyle="steps-mid")
        axes[0].plot(
            f[history.keyframe],
            np.full(int(history.keyframe.sum()), 2.25),
            "|",
            color="tab:orange",
            ms=10,
        )
        bridged = f[history.column("bridged") == 1.0]
        axes[0].plot(
            bridged,
            np.full(bridged.size, 2.5),
            "v",
            color="tab:red",
            label="bridged re-initialisation",
        )
        axes[0].set_yticks([-1, 0, 1, 2], ["no features", "rejected", "init", "tracking"])
        axes[0].set_title("status per frame (orange ticks: keyframes)")
        axes[0].legend(fontsize=7, loc="lower left")
        for name in ("tracks", "associations", "pnp_inliers", "reacquired", "detected"):
            axes[1].plot(f, history.column(name), lw=0.9, label=name)
        axes[1].legend(fontsize=7)
        axes[1].set_title("front end: live tracks, landmark associations, pose inliers")
        for name in ("pnp_inlier_ratio", "pnp_coverage", "kf_support", "kf_flow_translational"):
            axes[2].plot(f, history.column(name), lw=0.9, label=name)
        axes[2].legend(fontsize=7)
        axes[2].set_ylim(0, 1.05)
        axes[2].set_title("pose support and keyframe criteria (fractions)")
        for name in ("pnp_median_px", "ba_median_px", "intensity_sigma_grey"):
            axes[3].plot(f, history.column(name), ".", ms=3, label=name)
        axes[3].legend(fontsize=7)
        axes[3].set_title("residuals [px] and photometric noise [grey levels]")
        for name in ("new_landmarks", "removed_landmarks", "rejected_landmarks"):
            axes[4].plot(f, history.column(name), ".", ms=3, label=name)
        axes[4].plot(f, history.column("landmarks") / 50.0, lw=0.9, label="landmarks / 50")
        axes[4].legend(fontsize=7)
        axes[4].set_title("structure updates")
        axes[5].plot(f, history.wall_time_s, ".", ms=3, label="step wall time [s]")
        axes[5].plot(
            f, history.column("observed_cells") / 1e6, lw=0.9, label="observed voxels / 1e6"
        )
        axes[5].legend(fontsize=7)
        axes[5].set_xlabel("frame")
        fig.tight_layout()
        path = self.root / "diagnostics.png"
        fig.savefig(path, dpi=100)
        plt.close(fig)
        return path


def _read_image(path: Path) -> npt.NDArray[np.uint8]:
    image = cv2.imread(str(path))
    if image is None:
        raise OSError(f"cannot read image {path}")
    return np.asarray(image, np.uint8)


def encode_images(images: list[Path], path: Path, fps: int) -> Path:
    """Encode a list of image files into an H.264 MP4 (bench helper)."""
    import av

    first = _read_image(images[0])
    height, width = (first.shape[0] // 2) * 2, (first.shape[1] // 2) * 2
    container: Any = av.open(str(path), mode="w")
    try:
        stream = container.add_stream("libx264", rate=fps)
        stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
        stream.options = {"crf": "20"}
        for image_path in images:
            image = _read_image(image_path)
            if image.shape[:2] != first.shape[:2]:
                image = np.asarray(cv2.resize(image, (first.shape[1], first.shape[0])), np.uint8)
            frame = av.VideoFrame.from_ndarray(
                np.ascontiguousarray(image[:height, :width, ::-1]), format="rgb24"
            )
            for packet in stream.encode(frame.reformat(format="yuv420p")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    finally:
        container.close()
    return path


__all__ = [
    "ReviewWriter",
    "encode_images",
    "result_from_map",
    "update_counts",
]
