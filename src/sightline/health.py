"""A run's health: what its log and the external check say, in one page.

The judgement rests on the external check (:mod:`sightline.verify`: the trajectory against
SIFT matches of the video's own frames), because it does not come from the run's map.  The
run's own numbers are reported beside it as what they are - the estimator's account of
itself: how much of what it predicted the image confirmed, how its measurements fit its
noise model, how often it had no pose.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np

SPEED_WINDOW_S = 2.0


def _frames(folder: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    frames: list[dict[str, Any]] = []
    other: dict[str, Any] = {"stages": {}, "errors": [], "notes": []}
    with (folder / "log.jsonl").open(encoding="utf-8") as log:
        for line in log:
            if line.startswith('{"f"'):
                frames.append(json.loads(line))
                continue
            record = json.loads(line)
            kind = record.get("type")
            if kind == "stage":
                other["stages"][record["name"]] = record.get("s")
            elif kind == "error":
                other["errors"].append(f"{record.get('stage')}: {record.get('error')}")
            elif kind == "note":
                other["notes"].append(record.get("text"))
            elif kind == "loops":
                other["loops"] = {k: v for k, v in record.items() if k not in ("type", "pairs")}
    return frames, other


def _median(frames: list[dict[str, Any]], key: str) -> float:
    values = [f["m"][key] for f in frames if key in f.get("m", {})]
    return float(np.median(values)) if values else float("nan")


def _losses(frames: list[dict[str, Any]]) -> dict[str, float]:
    """Stretches of frames without a pose: how many, the longest and the total [s]."""
    spans: list[float] = []
    start = None
    for a, b in itertools.pairwise(frames):
        if "c" not in a and start is None:
            start = a["t"]
        if "c" in b and start is not None:
            spans.append(b["t"] - start)
            start = None
    if start is not None:
        spans.append(frames[-1]["t"] - start)
    return {
        "count": float(len(spans)),
        "longest_s": float(max(spans, default=0.0)),
        "total_s": float(sum(spans)),
    }


def _speed(folder: Path) -> dict[str, float]:
    """The camera's speed along the final path, per window: a hand-held or flying camera does
    not change speed tenfold from one stretch to the next, a map whose unit changes does."""
    path = folder / "trajectory.tum"
    if not path.exists():
        return {}
    rows = np.loadtxt(path, ndmin=2)
    if len(rows) < 10:
        return {}
    times, centres = rows[:, 0], rows[:, 1:4]
    step = np.linalg.norm(np.diff(centres, axis=0), axis=1) / np.maximum(np.diff(times), 1e-9)
    window = np.floor((times[1:] - times[0]) / SPEED_WINDOW_S).astype(int)
    speeds = np.array([np.median(step[window == w]) for w in np.unique(window)])
    speeds = speeds[speeds > 0]
    if speeds.size < 5:
        return {}
    low, mid, high = np.percentile(speeds, [5, 50, 95])
    return {"p5": float(low), "p50": float(mid), "p95": float(high), "spread": float(high / low)}


def _quaternion_matrices(q: np.ndarray) -> np.ndarray:
    """Rotation matrices (camera -> map) of TUM quaternions (x, y, z, w)."""
    x, y, z, w = (q / np.linalg.norm(q, axis=1, keepdims=True)).T
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
            np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
            np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
        ],
        axis=1,
    )


def _space(folder: Path, window_s: float = 10.0) -> dict[str, Any]:
    """Whether the map is a real space: the room's height, in map units, along the path.

    A building's floor-to-ceiling height is the same everywhere, so in map units it must be
    constant along the path; a map whose unit drifts shows it here first (apartment video, field of
    view 4 deg off: 15 -> 113 units in 100 s, while the check against the video's own matches
    barely moved).  Up is the image's vertical axis averaged over the path (a hand-held
    camera is held upright); around each keyframe the floor and the ceiling are the lowest
    and highest of the landmarks near it.  Outdoors (no ceiling) there is nothing to measure.
    """
    from scipy.spatial import cKDTree

    path, ply = folder / "keyframes.tum", folder / "landmarks.ply"
    if not (path.exists() and ply.exists()):
        return {}
    rows = np.loadtxt(path, ndmin=2)
    if len(rows) < 10:
        return {}
    times, centres = rows[:, 0], rows[:, 1:4]
    axes = _quaternion_matrices(rows[:, 4:8])
    means = [axes[:, :, k].mean(0) for k in (0, 1)]
    k = int(np.argmax([np.linalg.norm(v) for v in means]))
    consistency = float(np.linalg.norm(means[k]))
    up = -means[k] / max(consistency, 1e-12)
    from .ply import read_ply

    points = np.asarray(read_ply(ply)["xyz"], np.float64)
    if len(points) < 1000:
        return {}
    flat = np.linalg.svd(np.eye(3) - np.outer(up, up))[0][:, :2]
    tree = cKDTree(points @ flat)
    reach = float(np.median(cKDTree(centres @ flat).query(points @ flat)[0]))
    heights = []
    for centre in centres:
        near = tree.query_ball_point(centre @ flat, 2.0 * reach)
        if len(near) < 50:
            heights.append((np.nan, np.nan))
            continue
        h = (points[near] - centre) @ up
        heights.append((float(np.percentile(h, 5)), float(np.percentile(h, 95))))
    h = np.asarray(heights)
    has_ceiling = np.isfinite(h[:, 1]) & (h[:, 1] > 0) & (h[:, 0] < 0)
    window = np.floor((times - times[0]) / window_s).astype(int)
    series = []
    for w in np.unique(window):
        mine = (window == w) & has_ceiling
        if np.count_nonzero(mine) >= 3:
            series.append(float(np.median(h[mine, 1] - h[mine, 0])))
    out: dict[str, Any] = {
        "gravity_consistency": consistency,
        "room_height": series,
        # per keyframe: time, camera -> floor, camera -> ceiling (map units; NaN: not seen)
        "keyframes": [[float(t), float(-a), float(b)] for t, (a, b) in zip(times, h, strict=True)],
    }
    if len(series) >= 3 and consistency > 0.5:
        low, high = np.percentile(series, [10, 90])
        out["room_height_spread"] = float(high / max(low, 1e-12))
    return out


def _external(folder: Path) -> dict[str, float]:
    path, trajectory = folder / "verify.json", folder / "trajectory.tum"
    if not path.exists() or (
        trajectory.exists() and path.stat().st_mtime < trajectory.stat().st_mtime
    ):
        return {}  # none, or of an older trajectory
    result = json.loads(path.read_text())
    near = (result.get("by_gap_s") or {}).get("0.5") or {}
    triples = result.get("triples") or {}
    transfer = result.get("revisit_transfer") or {}
    nan = float("nan")
    return {
        "frames_sampled": float(result.get("frames_sampled", 0)),
        "local_px": near.get("trajectory_px_p50", nan),
        "local_px_p90": near.get("trajectory_px_p90", nan),
        "images_own_px": near.get("images_px_p50", nan),
        "images_own_px_p90": near.get("images_px_p90", nan),
        "three_view_px": triples.get("px_p50", nan),
        "three_view_px_p90": triples.get("px_p90", nan),
        "revisits": float(transfer.get("count", 0)),
        "revisit_transfer_px": transfer.get("px_p50", nan),
        "revisit_transfer_px_p90": transfer.get("px_p90", nan),
    }


def report(folder: str | Path) -> dict[str, Any]:
    """Every indicator of a run, and the verdict with its reasons."""
    folder = Path(folder)
    frames, other = _frames(folder)
    meta = json.loads((folder / "run.json").read_text()) if (folder / "run.json").exists() else {}
    summary = meta.get("summary") or {}
    posed = [f for f in frames if "c" in f]
    width = float((meta.get("processed") or [0, 0])[0])
    values: dict[str, Any] = {
        "frames": len(frames),
        "posed_share": len(posed) / max(len(frames), 1),
        "segments": len({f["seg"] for f in posed}),
        "keyframes": sum(f["kf"] for f in frames),
        "losses": _losses(frames),
        "measurement": {
            "pixel_sigma_px": _median(frames, "sigma_px"),
            "explained_share": _median(frames, "inlier_ratio"),
            "residual_scale": _median(frames, "noise_scale"),
            "adjustment_rms_px": _median(frames, "ba_rms_px"),
        },
        "prior": {
            "miss_per_depth": _median(frames, "innovation_shift"),
            "miss_turn_deg": _median(frames, "innovation_turn_deg"),
            "share_of_posterior": _median(frames, "prior_share"),
        },
        "loops": other.get("loops", {}),
        "unmeasured_links": summary.get("unmeasured_links", []),
        "speed": _speed(folder),
        "space": _space(folder),
        "external": _external(folder),
        "stages_s": other["stages"],
        "errors": other["errors"],
        "notes": other["notes"],
    }
    bad: list[str] = []
    watch: list[str] = []
    ext, graph = values["external"], (values["loops"].get("graph") or {})
    if not posed:
        bad.append("no frame has a pose")
    if summary.get("surface_error"):
        bad.append(f"no dense surface: {summary['surface_error']}")
    if other["errors"]:
        bad.append("a stage failed: " + "; ".join(other["errors"])[:160])
    if ext and not np.isfinite(ext["local_px"]):
        # Every pair failed to score (a zero or non-finite translation, or no posed pairs):
        # a comparison with NaN is False, and would have passed the run.
        bad.append("the external check could not score the trajectory on any pair")
    elif ext:
        # The floor is what the images themselves support for the same pairs; a trajectory
        # that explains them reads at it.
        if ext["local_px"] > 2.0 * ext["images_own_px"] + 0.5:
            bad.append(
                f"the trajectory does not explain the video's own matches half a second apart "
                f"({ext['local_px']:.2f} px against the images' own {ext['images_own_px']:.2f})"
            )
        if ext["revisits"] and width and ext["revisit_transfer_px"] > 0.02 * width:
            bad.append(
                "revisited places are mapped twice: a point of the first visit lands "
                f"{ext['revisit_transfer_px']:.0f} px from where the second visit sees it"
            )
    else:
        watch.append("the external check did not run")
    if graph and graph.get("applied") and not graph.get("converged", True):
        bad.append("the loop correction did not converge")
    groups = graph.get("segment_groups")
    if groups is None:  # a run from before the groups were recorded
        joined = set(graph.get("segments_joined") or [])
        groups = [[0, *sorted(joined)]] + [
            [s] for s in range(1, values["segments"]) if s not in joined
        ]
    if len(groups) > 1:
        watch.append(
            f"the map is {len(groups)} pieces no loop link ties together (segments "
            + ", ".join("-".join(str(s) for s in g) for g in groups)
            + "): each is placed against the others only by the guess across a loss"
        )
    # The room's height is reported, not judged: it cannot yet tell a room from the
    # outdoors (hills above a drone and the sea below read as ceiling and floor), and a
    # check that condemns a sound run misleads as much as one that passes a broken one.
    if values["speed"].get("spread", 1.0) > 10.0:
        watch.append(
            f"the camera's speed along the path spans x{values['speed']['spread']:.0f} "
            "(a map whose unit changes reads like this)"
        )
    if values["posed_share"] < 0.9:
        watch.append(f"{100 * (1 - values['posed_share']):.0f} % of the frames have no pose")
    values["verdict"] = {
        "level": "bad" if bad else ("watch" if watch else "ok"),
        "reasons": (bad + watch)[:4],
    }
    return values


def render(values: dict[str, Any], title: str = "") -> str:
    """The report as text."""
    m, p, ext, losses, speed = (
        values["measurement"],
        values["prior"],
        values["external"],
        values["losses"],
        values["speed"],
    )
    graph = values["loops"].get("graph") or {}
    lines = [
        f"sightline health  {title}".rstrip(),
        f"verdict: {values['verdict']['level'].upper()}"
        + "".join(f"\n  - {reason}" for reason in values["verdict"]["reasons"]),
        "",
        f"frames {values['frames']}, posed {100 * values['posed_share']:.1f} %, "
        f"keyframes {values['keyframes']}, segments {values['segments']}",
        f"without a pose: {losses['count']:.0f} stretches, longest {losses['longest_s']:.1f} s, "
        f"{losses['total_s']:.1f} s in all",
        "",
        "the estimator's account of itself",
        f"  pixel noise it measures            {m['pixel_sigma_px']:.2f} px",
        f"  matches its pose explains          {100 * m['explained_share']:.0f} %",
        f"  residuals against its noise model  x{m['residual_scale']:.1f}  (1 = the model holds)",
        f"  window adjustment residual (rms)   {m['adjustment_rms_px']:.2f} px",
        f"  prior -> posterior per frame       {p['miss_per_depth']:.5f} of the scene depth, "
        f"{p['miss_turn_deg']:.3f} deg",
        f"  the prior's share of the posterior {100 * p['share_of_posterior']:.1f} %",
    ]
    if values["loops"]:
        lines += [
            "",
            f"loops: {values['loops'].get('links', 0)} links, converged "
            f"{graph.get('converged')}; pieces tied by links: "
            + "  ".join("-".join(str(s) for s in g) for g in graph.get("segment_groups", [])),
        ]
    if speed:
        lines += [
            "",
            f"camera speed along the path: p5 {speed['p5']:.3g}, p50 {speed['p50']:.3g}, "
            f"p95 {speed['p95']:.3g} map units/s (x{speed['spread']:.1f})",
        ]
    space = values["space"]
    if space.get("room_height"):
        lines += [
            "",
            "the space against reality (indoors a room's height is the same everywhere; read it "
            "with plan.png and replay.mp4 - outdoors it measures the terrain)",
            "  floor -> ceiling per 10 s, map units: "
            + " ".join(f"{h:.3g}" for h in space["room_height"][:40])
            + (
                f"   spread x{space['room_height_spread']:.2f}"
                if "room_height_spread" in space
                else ""
            ),
        ]
    lines.append("")
    if ext:
        lines += [
            "the external check (the trajectory against the video's own SIFT matches)",
            f"  half a second apart   {ext['local_px']:.2f} px (p90 {ext['local_px_p90']:.2f})   "
            f"the images' own: {ext['images_own_px']:.2f} (p90 {ext['images_own_px_p90']:.2f})",
            f"  three views (scale)   {ext['three_view_px']:.1f} px "
            f"(p90 {ext['three_view_px_p90']:.1f})",
            f"  revisits              {ext['revisits']:.0f}: transfer "
            f"{ext['revisit_transfer_px']:.0f} px (p90 {ext['revisit_transfer_px_p90']:.0f})",
        ]
    else:
        lines.append("the external check did not run (sightline verify RUN)")
    if values["stages_s"]:
        lines += ["", "stages [s]: " + ", ".join(f"{k} {v}" for k, v in values["stages_s"].items())]
    for note in values["notes"]:
        lines.append(f"note: {note}")
    return "\n".join(lines) + "\n"


def write_report(folder: str | Path) -> dict[str, Any]:
    """Write ``health.json`` and ``health.txt``; returns the report."""
    folder = Path(folder)
    values = report(folder)
    (folder / "health.json").write_text(json.dumps(values, indent=1, default=float) + "\n")
    (folder / "health.txt").write_text(render(values, str(folder)))
    return values


__all__ = ["render", "report", "write_report"]
