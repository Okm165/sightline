"""Step-by-step run report from an archive and its review directory (``sightline report``).

The report documents what happened frame by frame: the status timeline with its
reasons, every re-initialisation bridge, per-stage health statistics, the
stability of each prior -> posterior map update, and an automatically detected
list of gaps (intervals that deserve manual review), each linked to the frame
overlay and the update panel written by :class:`~sightline.bench.review.ReviewWriter`.
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from .archive import ResultArchive, archive_path, load_result
from .review import frame_records, update_counts

FloatArray = npt.NDArray[np.float64]

STAGES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "front end",
        (
            "tracks",
            "tracked",
            "detected",
            "lost_round_trip",
            "lost_status",
            "reacquired",
            "template_realigned",
            "intensity_sigma_grey",
        ),
    ),
    (
        "pose",
        (
            "associations",
            "pnp_inliers",
            "pnp_inlier_ratio",
            "pnp_coverage",
            "pnp_median_px",
            "pnp_median_mahalanobis",
            "rejected_landmarks",
            "prediction_shift_ratio",
            "prediction_turn_deg",
        ),
    ),
    (
        "keyframe decision",
        ("kf_flow_translational", "kf_flow_total", "kf_support", "kf_coverage"),
    ),
    ("structure", ("new_landmarks", "refit_landmarks", "removed_landmarks", "landmarks")),
    ("window adjustment", ("ba_accepted", "ba_median_px", "ba_cost_ratio", "ba_observations")),
    ("dense evidence", ("dense_pairs", "dense_partner_age")),
    ("map", ("observed_cells", "committed_keyframes")),
)


PROCESS = """\
Each frame moves the estimator from a **prior** state (tracks, landmark Gaussians N(μ, Σ),
keyframe poses, fused voxel signed-distance field) to a **posterior** state:

1. *Association.* Every live track is followed with pyramidal LK ({lk_window_px} px window,
   {lk_levels} levels) seeded by its landmark projected through the constant-velocity pose (or
   its last image velocity), re-measured against its keyframe template, and kept only if the
   unseeded forward/backward round trip closes within sqrt(2*chi2_2dof)*sigma px. Landmarks
   of recent
   keyframes that lost their track are searched for at their predicted pixel (re-acquisition).
   New corners fill empty grid cells when their predicted LK precision σ_I/√λ_min is better
   than {feature_max_sigma_px} px.
2. *Pose.* Covariance-aware PnP on the tracked landmarks: residuals are whitened by
   S = J Σ Jᵀ + σ²I and inliers pass χ²₂ ≤ {chi2_2dof}. The pose is accepted with
   ≥ {pnp_min_inliers} inliers, a pose whose own uncertainty predicts every part of the
   image to within one pixel sigma, and a plausible
   deviation from the motion model; associations with χ²₂ > {chi2_2dof_reject} lose their
   landmark.
3. *Keyframe decision.* A keyframe is inserted when rotation-compensated flow since the last
   keyframe exceeds {keyframe_translation_flow} of the image diagonal, total flow exceeds
   {keyframe_total_flow}, landmark support falls below {keyframe_min_support}, coverage falls
   below {keyframe_coverage_drop} of the last keyframe's, or tracking is weak.
4. *Map revision (keyframe only).* New landmarks are triangulated from all accepted-frame
   views of unmapped tracks (≥ {min_landmark_views} views, χ² tested); the newest
   {ba_window} keyframes are bundle-adjusted with older ones fixed; every landmark in the
   horizon is refit from its original pixels; dense DIS flow to the best-conditioned older
   keyframe gives surface samples; each ray contributes a truncated signed range residual
   (clamped at 3σ, inverse-variance weighted) that is fused into the voxel field, and the
   batches of still-adjustable keyframes are re-derived. The *update panel* shows exactly
   this prior → posterior step: green surface points are new, red ones were removed
   (surfaces moved by the adjustment, or evidence was re-derived at a coarser grid edge when
   the measured depth resolution demanded it).
5. *Loss.* A rejected frame keeps the prior map byte-for-byte. After {reinit_after_lost}
   consecutive rejections the estimator re-initialises a new segment from two-view geometry
   and joins it to the local frame with the motion model (a *bridge*: not a measurement).
"""

CAVEATS = """\
- Without an independent reference accuracy is unmeasured: residuals, inlier shares and map
  stability are self-consistency evidence only (`sightline score` scores a run against a
  COLMAP reconstruction of the same video; `sightline passes` checks whether the run's parts
  agree where they saw the same space). Scale is the first baseline (map units), not metres.
- **Local accuracy and global placement are different claims.** The surface is the zero level
  set of the fused distance field; its posterior sigma is reported per voxel. Over a long path
  monocular odometry drifts in scale and heading. Revisits close loops and register segments
  onto each other; a stretch that no revisit reaches keeps its drift.
- Landmark covariances are conditional on fixed poses (optimistic); voxel probabilities follow
  an inverse sensor model whose calibration is unmeasured.
- A segment started after a loss has the unit its two-view start was given until a revisit
  measures it; one that no revisit reaches keeps it.
"""


def _process_text(config: dict[str, Any]) -> str:
    """The per-frame description, with the run's own parameter values (defaults if absent)."""
    from ..frames import Config

    values = {name: getattr(Config(), name) for name in Config.__dataclass_fields__}
    values.update(config)
    return PROCESS.format(**values)


def _runs(values: list[str]) -> list[tuple[int, int, str]]:
    out: list[tuple[int, int, str]] = []
    start = 0
    for i in range(1, len(values) + 1):
        if i == len(values) or values[i] != values[start]:
            out.append((start, i - 1, values[start]))
            start = i
    return out


def _fmt(value: float) -> str:
    if not np.isfinite(value):
        return "–"
    return f"{value:.3g}" if abs(value) < 1000 else f"{value:,.0f}"


def quantile_text(
    values: npt.ArrayLike,
    percents: Sequence[int],
    *,
    spec: str = ".2f",
    unit: str = "",
    sep: str = ", ",
) -> str:
    """``"p50 1.23 s, p95 4.56 s"``: percentiles (0-100) formatted with ``spec``; ``–`` if empty.

    Linear-interpolation quantiles.  Also the per-column spread of ``sightline inspect``.
    """
    array = np.asarray(values, np.float64)
    if array.size == 0:
        return "–"
    found = [float(v) for v in np.quantile(array, [p / 100 for p in percents])]
    return sep.join(f"p{p} {value:{spec}}{unit}" for p, value in zip(percents, found, strict=True))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def build_report(
    result: ResultArchive,
    review: Path | None,
    log: dict[str, Any] | None,
    link_prefix: str,
) -> str:
    """Markdown report; review artifacts are linked as ``link_prefix/<artifact>``."""
    h = result.history
    f = h.frame_ids
    n = f.size
    accepted = h.accepted

    def review_rel(name: str) -> str:
        return f"{link_prefix}/{name}"

    updates = _read_jsonl(review / "updates.jsonl") if review is not None else []
    md: list[str] = []
    meta = result.metadata
    md += ["# Sightline run report", ""]
    md += ["## 1. Input and set-up", ""]
    md += [
        f"- video: `{meta.get('source_video')}`, decoded {meta.get('decoded_size')} px, "
        f"{n} frames, {h.timestamps_s[-1] - h.timestamps_s[0]:.2f} s of presentation time"
        if n
        else "- no frames"
    ]
    k = np.asarray(meta.get("K", np.eye(3)))
    md += [
        f"- intrinsics: fx = fy = {k[0, 0]:.2f} px, principal point "
        f"({k[0, 2]:.1f}, {k[1, 2]:.1f}); distortion {meta.get('distortion') or 'none'}; "
        f"calibration assumed: {meta.get('calibration_assumed')}"
    ]
    config = meta.get("config", {})
    keys = (
        "pixel_sigma_px",
        "max_features",
        "feature_max_sigma_px",
        "lk_window_px",
        "lk_levels",
        "pnp_min_inliers",
        "keyframe_translation_flow",
        "ba_window",
        "observation_window",
        "max_relative_sigma",
        "voxel_size_ratio",
        "dense",
        "dense_stride_px",
        "dense_baseline_ratio",
        "reinit_after_lost",
    )
    md += [
        "- configuration: " + ", ".join(f"`{key}={config[key]}`" for key in keys if key in config),
        "",
    ]

    md += ["## 2. Outcome", ""]
    first = int(f[accepted][0]) if accepted.any() else None
    segments = int(result.keyframe_segments.max()) + 1 if result.keyframe_segments.size else 0
    prob = result.voxel_probability
    times = h.wall_time_s
    kf = h.keyframe
    ordinary_step = quantile_text(times[~kf], (50, 95), unit=" s")
    keyframe_step = quantile_text(times[kf], (50, 95), unit=" s")
    rows = [
        (
            "frames accepted",
            f"{int(accepted.sum())} / {n} ({100 * accepted.mean():.1f} %)" if n else "0",
        ),
        ("first accepted frame", str(first)),
        ("keyframes / map revisions", f"{result.keyframe_ids.size} / {result.map_revision}"),
        ("map segments (bridged re-initialisations)", f"{segments} ({max(segments - 1, 0)})"),
        ("landmarks", f"{result.landmark_ids.size:,}"),
        ("voxel edge", f"{result.voxel_size:.4g} map units"),
        (
            "observed voxels / occupied (P>0.5) / free (P<0.5)",
            f"{prob.size:,} / {int((prob > 0.5).sum()):,} / {int((prob < 0.5).sum()):,}",
        ),
        (
            "estimator time",
            f"{times.sum():.0f} s; ordinary step {ordinary_step}; keyframe step {keyframe_step}",
        ),
    ]
    if log:
        rows.append(("decode time", f"{log.get('decode_seconds', float('nan')):.0f} s"))
    md += ["| quantity | value |", "|---|---|"] + [f"| {a} | {b} |" for a, b in rows] + [""]
    if review is not None:
        md += [
            f"![final map]({review_rel('final_perspective.png')})",
            "",
            f"Other views: [top]({review_rel('final_top.png')}), "
            f"[side]({review_rel('final_side.png')}), [front]({review_rel('final_front.png')}). "
            f"Animations: [3D surface after every revision]({review_rel('map_growth.mp4')}), "
            f"[map updates, prior → posterior per revision]({review_rel('map_updates.mp4')}), "
            f"[frame-by-frame associations]({review_rel('frames.mp4')}). "
            f"Every frame and revision in writing: [FRAMES.md]({review_rel('FRAMES.md')}). "
            "Interactive: `sightline view <archive>`.",
            "",
        ]

    md += ["## 3. How a frame is processed (what the panels show)", ""]
    md += [_process_text(config), ""]

    md += ["## 4. Timeline", ""]
    md += ["| frames | status | dominant reason |", "|---|---|---|"]
    for start, end, status in _runs(list(h.statuses)):
        reasons = [h.reasons[i] for i in range(start, end + 1)]
        top = max(sorted(set(reasons)), key=reasons.count)  # ties: first in sorted order
        link = (
            f"[{f[start]}–{f[end]}]({review_rel(f'frames/frame_{f[start]:05d}.jpg')})"
            if review is not None
            else f"{f[start]}–{f[end]}"
        )
        md += [f"| {link} | {status} | {top} |"]
    bridges = f[h.column("bridged") == 1.0]
    md += [
        "",
        "Bridged re-initialisations at frames: "
        f"{', '.join(str(int(b)) for b in bridges) or 'none'}.",
        "",
    ]

    md += ["## 5. Stage health (per accepted frame unless stated)", ""]
    md += [
        "| stage | quantity | p5 | median | p95 | frames with value |",
        "|---|---|---|---|---|---|",
    ]
    for stage, names in STAGES:
        for name in names:
            col = h.column(name)
            ok = np.isfinite(col)
            if not ok.any():
                continue
            p5, p50, p95 = np.percentile(col[ok], [5, 50, 95])
            md += [
                f"| {stage} | `{name}` | {_fmt(p5)} | {_fmt(p50)} | {_fmt(p95)} | {int(ok.sum())} |"
            ]
    if updates:
        counts = np.array([update_counts(u) for u in updates], float)
        prior, newly, lost = counts[:, 0], counts[:, 2], counts[:, 3]
        churn = np.where(prior > 0, lost / np.maximum(prior, 1), np.nan)
        for name, values in (
            ("new surface points per revision", newly),
            ("removed surface points per revision", lost),
            ("churn = removed / prior surface", churn),
        ):
            ok = np.isfinite(values)
            if ok.any():
                p5, p50, p95 = np.percentile(values[ok], [5, 50, 95])
                md += [
                    f"| map stability | {name} | {_fmt(p5)} | {_fmt(p50)} | {_fmt(p95)} "
                    f"| {int(ok.sum())} revisions |"
                ]
    md += ["", f"![diagnostics]({review_rel('diagnostics.png')})" if review is not None else "", ""]

    md += ["## 6. Gaps and anomalies found automatically", ""]
    gaps: list[tuple[int, str]] = []
    for start, end, status in _runs(list(h.statuses)):
        if status != "tracking" and f[start] > (first or 0):
            gaps.append(
                (int(f[start]), f"frames {f[start]}–{f[end]}: {status} ({h.reasons[start]})")
            )
    for name, below, limit, text in (
        ("pnp_inlier_ratio", True, 0.5, "PnP inlier share below 0.5"),
        ("pnp_median_px", False, 3.0, "median PnP residual above 3 px"),
        ("pnp_coverage", True, 0.12, "pose inliers cover < 12 % of the image grid"),
        ("ba_accepted", True, 0.5, "window adjustment rejected"),
        ("removed_landmarks", False, 50.0, "refit removed > 50 landmarks"),
    ):
        col = h.column(name)  # NaN (value absent on that frame) compares False
        flagged = np.less(col, limit) if below else np.greater(col, limit)
        for start, end, state in _runs(["y" if v else "n" for v in flagged]):
            if state == "y":
                gaps.append((int(f[start]), f"frames {f[start]}–{f[end]}: {text}"))
    slow = np.flatnonzero(times > max(10.0, 5 * np.median(times)))
    for i in slow:
        gaps.append((int(f[i]), f"frame {f[i]}: slow step ({times[i]:.1f} s)"))
    for u in updates:
        before, _, _, removed = update_counts(u)
        if before > 1000 and removed > 0.3 * before:
            gaps.append(
                (
                    int(u["frame"]),
                    f"revision {u['revision']} (frame {u['frame']}): {removed:,} of "
                    f"{before:,} surface points removed (unstable update)",
                )
            )
    for frame, text in sorted(gaps):
        if review is not None:
            md += [f"- {text} — [frame]({review_rel(f'frames/frame_{frame:05d}.jpg')})"]
        else:
            md += [f"- {text}"]
    if not gaps:
        md += ["- none detected by the automatic checks"]
    md += [""]

    if updates and review is not None:
        md += ["## 7. Selected prior → posterior updates", ""]
        last = len(updates) - 1
        picks = {0, last // 4, last // 2, 3 * last // 4, last}
        for b in bridges:
            later = [i for i, u in enumerate(updates) if u["frame"] >= b]
            if later:
                picks.add(later[0])
        for pick in sorted(picks):
            u = updates[pick]
            panel = review_rel(f"updates/rev_{u['revision']:05d}.png")
            before, after, added, removed = update_counts(u)
            md += [
                f"**revision {u['revision']}, frame {u['frame']}**: surface "
                f"{before:,} → {after:,} points (+{added:,} / −{removed:,}), "
                f"{u['landmarks']:,} landmarks, {u['keyframes']} keyframes",
                "",
                f"![revision {u['revision']}]({panel})",
                "",
            ]
    md += ["## 8. What the numbers do and do not show", "", CAVEATS]
    return "\n".join(md)


FRAMES_INTRO = """\
# Frame-by-frame account

Generated from `frames.jsonl` (one record per frame) and `updates.jsonl` (one record per map
revision); every number below was written by the run itself.  Open `live.html` in a browser
while a run is working for the same information live.

## How one frame is processed

1. **Association.** Each live track is followed into the new image with pyramidal LK and kept
   if its forward/backward round trip closes within `sqrt(2*chi2_2dof)*sigma_px`.  Columns
   `tracks` (live after replenishing) and `lost` (round-trip failures / LK status failures).
2. **Pose.** The tracks that already have a landmark (`mapped`) vote for the camera pose by
   covariance-aware PnP; `inliers` pass the chi-square gate, `cover` is the share of image grid
   cells holding an inlier.  `prior` is the median distance between where the motion-model pose
   predicted the landmarks and where they were tracked (the frame's **prior** error), `resid`
   the same distance after the pose was estimated (the **posterior** residual), and `sigma` the
   pixel sigma measured from those residuals (it scales every gate).  In each frame image the
   cyan vectors point to the prior prediction and the magenta ones to the posterior
   reprojection, magnified.  A frame without enough support gets no pose and leaves the map
   untouched.
3. **Keyframe decision.** `flow` is the rotation-compensated / total median track flow since
   the last keyframe as a share of the image diagonal.  A keyframe is inserted when one of the
   criteria in the `keyframe because` column fires.
`centre` is the camera centre of the pose this frame produced.  An ordinary frame keeps its
measured pose; a keyframe's row records the pose after that keyframe's insertion adjustment,
so a step at a keyframe row contains the adjustment itself (reported as `ba shift`/`ba turn`
in the table).  The definitive adjusted trajectory is the one in `map.npz`.

4. **Map revision (keyframes only).** New landmarks are triangulated, the newest keyframes are
   bundle-adjusted, landmarks are refit, dense flow to an older keyframe adds surface samples,
   and every still-adjustable keyframe's rays are re-fused.  The revision's panel shows the
   **prior** surface, the **posterior** surface and their difference (grey kept, green new,
   red removed) as seen from that camera, in local 3D and from above.

Each section below is one map revision: its panel, what it changed, and the frames that led
to it.  Animations of the same material: `map_growth.mp4` (the 3D surface after every
revision), `map_updates.mp4` (these panels) and `frames.mp4` (every frame with its tracks).
"""


def _cell(row: dict[str, Any], key: str, fmt: str = "{:.0f}") -> str:
    value = row.get(key)
    return "" if value is None else fmt.format(value)


def build_frames_document(review: Path) -> str:
    """Markdown account of every frame, grouped by the map revision it led to."""
    from ..frames import KEYFRAME_TRIGGERS

    frames = frame_records(review, keys=None) if (review / "frames.jsonl").exists() else []
    updates = {int(u["revision"]): u for u in _read_jsonl(review / "updates.jsonl")}
    md = [FRAMES_INTRO]
    header = (
        "| frame | t [s] | result | tracks | lost | mapped | inliers | cover | prior [px] "
        "| resid [px] | improved | sigma [px] | flow | keyframe because | step [s] |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"
    )
    group: list[str] = []
    first = 0

    def flush(title: str, body: list[str]) -> None:
        nonlocal group
        if group:
            md.extend([title, "", *body, header, *group, ""])
        group = []

    for row in frames:
        frame = int(row["frame"])
        if not group:
            first = frame
        trigger = int(row.get("kf_trigger") or 0)
        why = ", ".join(n for bit, n in enumerate(KEYFRAME_TRIGGERS) if trigger >> bit & 1)
        if row.get("keyframe") and not why:
            why = "bootstrap" if row.get("reason", "").startswith("bootstrap") else "(not recorded)"
        flow = (
            f"{row['kf_flow_translational']:.3f} / {row['kf_flow_total']:.3f}"
            if row.get("kf_flow_total") is not None
            else ""
        )
        lost = (
            f"{row['lost_round_trip']:.0f} / {row['lost_status']:.0f}"
            if row.get("lost_round_trip") is not None
            else ""
        )
        result = row.get("reason") or row.get("status", "")
        if row.get("keyframe"):
            result = f"**{result}**"
        group.append(
            f"| [{frame}](frames/frame_{frame:05d}.jpg) | {row['t']:.3f} | {result} "
            f"| {_cell(row, 'tracks')} | {lost} | {_cell(row, 'associations')} "
            f"| {_cell(row, 'pnp_inliers')} | {_cell(row, 'pnp_coverage', '{:.2f}')} "
            f"| {_cell(row, 'prior_median_px', '{:.2f}')} "
            f"| {_cell(row, 'pnp_median_px', '{:.2f}')} "
            f"| {_cell(row, 'update_improved_share', '{:.0%}')} "
            f"| {_cell(row, 'pixel_sigma_px', '{:.2f}')} "
            f"| {flow} | {why} | {row['step_s']:.2f} |"
        )
        if not row.get("keyframe"):
            continue
        revision = int(row["revision"])
        update = updates.get(revision)
        body = []
        if update is not None:
            before, after, added, removed = update_counts(update)
            body += [
                f"![revision {revision}](updates/rev_{revision:05d}.png)",
                "",
                f"- surface {before:,} → {after:,} points (+{added:,} new, −{removed:,} removed); "
                f"{update.get('landmarks', 0):,} landmarks, {update.get('keyframes', 0)} keyframes",
            ]
        if row.get("init_parallax_deg") is not None:
            body.append(
                f"- two-view bootstrap: {_cell(row, 'init_essential_inliers')} essential inliers "
                f"of {_cell(row, 'init_correspondences')} correspondences, parallax "
                f"{_cell(row, 'init_parallax_deg', '{:.2f}')} deg, homography share "
                f"{_cell(row, 'init_homography_ratio', '{:.2f}')}; first baseline = 1 map unit"
            )
        if row.get("new_landmarks") is not None:
            body.append(
                f"- structure: +{_cell(row, 'new_landmarks')} landmarks, "
                f"{_cell(row, 'refit_landmarks')} refit, {_cell(row, 'removed_landmarks')} removed"
            )
        if row.get("ba_accepted") is not None:
            body.append(
                f"- window adjustment: accepted {_cell(row, 'ba_accepted')}, median residual "
                f"{_cell(row, 'ba_median_px', '{:.2f}')} px over {_cell(row, 'ba_observations')} "
                f"observations, cost ratio {_cell(row, 'ba_cost_ratio', '{:.3f}')}"
            )
        if row.get("dense_pairs") is not None:
            body.append(
                f"- dense: {_cell(row, 'dense_pairs')} pixel pairs with the keyframe "
                f"{_cell(row, 'dense_partner_age')} frames back "
                f"({_cell(row, 'dense_partner_count') or '1'} partners fused); "
                f"range sigma scale {_cell(row, 'range_sigma_scale', '{:.2f}')}, "
                f"{_cell(row, 'dense_unconfirmed') or '0'} confirmed by no independent view, "
                f"{_cell(row, 'dense_fusion_contradicted') or '0'} dropped by partner fusion"
            )
        body.append("")
        flush(f"## Revision {revision} — frames {first}–{frame}", body)
    flush("## Frames after the last revision", [])
    return "\n".join(md)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="sightline report",
        description="Write a step-by-step markdown report for a processed run.",
    )
    parser.add_argument("archive", type=Path, help="a run directory, or its map.npz")
    parser.add_argument(
        "--review",
        type=Path,
        default=None,
        help="review directory written by sightline map (default: the run's review/, if any)",
    )
    parser.add_argument(
        "--output", type=Path, default=None, help="markdown file (default: next to the archive)"
    )
    args = parser.parse_args(argv)
    args.archive = archive_path(args.archive)
    if args.review is None and (args.archive.parent / "review").is_dir():
        args.review = args.archive.parent / "review"
    result = load_result(args.archive)
    log_path = args.archive.with_suffix(".log.json")
    log = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else None
    output = args.output or args.archive.with_name("REPORT.md")
    prefix = (
        os.path.relpath(args.review.resolve(), output.parent.resolve())
        if args.review is not None
        else ""
    )
    text = build_report(result, args.review, log, link_prefix=Path(prefix).as_posix())
    output.write_text(text + "\n", encoding="utf-8")
    print(f"wrote {output}")
    if args.review is not None and (args.review / "frames.jsonl").exists():
        frames_path = args.review / "FRAMES.md"
        frames_path.write_text(build_frames_document(args.review) + "\n", encoding="utf-8")
        print(f"wrote {frames_path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
