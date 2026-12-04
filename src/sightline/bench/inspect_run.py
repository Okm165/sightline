"""Per-frame health of a run, from the review logs - works while the run is still writing.

    sightline inspect RUN_DIR [--frames TOTAL]

Reads ``review/frames.jsonl`` (one line per frame, flushed as it is written) and
``review/updates.jsonl`` (one line per map revision) and prints:

* progress and per-frame cost,
* the status breakdown (tracking / rejected / initialising) and segment count,
* quantiles of every measured per-frame quantity,
* why tracks end (round-trip vs status), the keyframe-trigger histogram,
* a quarter-by-quarter trend, the place where late-stage degradation would show,
* the map's growth per revision,
* explicit flags: each is a name and the frames that tripped it.

Every number is a column of the log; nothing is recomputed from the map.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from ..frames import KEYFRAME_TRIGGERS
from .review import frame_records, update_counts

MATCHING = ("pnp_median_px", "prior_error_px", "posterior_error_px", "update_improved_share")
LOAD = ("pnp_inliers", "pnp_coverage", "tracks", "associations", "step_s")


def quantile_text(
    values: npt.ArrayLike,
    percents: Sequence[int],
    *,
    spec: str = ".2f",
    unit: str = "",
    sep: str = ", ",
) -> str:
    """``"p50 1.23 s, p95 4.56 s"``: percentiles (0-100) formatted with ``spec``; ``–`` if empty.

    Linear-interpolation quantiles.
    """
    array = np.asarray(values, np.float64)
    if array.size == 0:
        return "–"
    found = [float(v) for v in np.quantile(array, [p / 100 for p in percents])]
    return sep.join(f"p{p} {value:{spec}}{unit}" for p, value in zip(percents, found, strict=True))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="sightline inspect", description=(__doc__ or "").splitlines()[0]
    )
    parser.add_argument("run", type=Path)
    parser.add_argument("--frames", type=int, default=None, help="total frames, for an ETA")
    args = parser.parse_args(argv)

    rows = frame_records(args.run / "review", keys=None)
    updates = (
        [json.loads(line) for line in (args.run / "review" / "updates.jsonl").open()]
        if (args.run / "review" / "updates.jsonl").exists()
        else []
    )
    if not rows:
        print("no frames logged yet")
        return 0

    ids = np.array([r["frame"] for r in rows])
    steps = np.array([r.get("step_s", np.nan) for r in rows])
    step = np.nanmedian(steps[-50:])
    eta = ""
    if args.frames and args.frames > ids[-1]:
        left = (args.frames - int(ids[-1])) * step / 60.0
        eta = f", ~{left:.0f} min left of {args.frames}"
    print(
        f"{ids.size:,} frames logged, {ids[0]}..{ids[-1]} ({ids[-1] - ids[0] + 1} span), "
        f"{step:.3f} s/frame recent{eta}"
    )

    status: dict[str, int] = {}
    for r in rows:
        status[r["status"]] = status.get(r["status"], 0) + 1
    share = ", ".join(f"{k} {v} ({v / ids.size:.1%})" for k, v in sorted(status.items()))
    print(f"status: {share}")

    segments = sorted({int(r["segment"]) for r in rows if r.get("segment") is not None})
    print(f"segments: {len(segments)} {segments}")
    tracking = [r for r in rows if r["status"] == "tracking"]
    print("\nmeasured per-frame quantities (tracking frames unless noted)")
    for key in LOAD + MATCHING:
        values = np.array([r[key] for r in rows if r.get(key) is not None], np.float64)
        if values.size:
            spread = quantile_text(values, (5, 50, 95), spec="8.3f", sep="  ")
            print(f"  {key:24s} n {values.size:6d}  {spread}  max {values.max():9.3f}")
    improved = np.array(
        [r["update_improved_share"] for r in rows if r.get("update_improved_share") is not None]
    )
    if improved.size:
        print(f"  share of frames where the pose update helped: {np.mean(improved > 0.5):.1%}")

    lost_rt = np.array([r.get("lost_round_trip", 0) for r in rows], np.float64).sum()
    lost_st = np.array([r.get("lost_status", 0) for r in rows], np.float64).sum()
    if lost_rt + lost_st:
        print(
            f"\ntrack losses: round-trip {lost_rt:,.0f} ({lost_rt / (lost_rt + lost_st):.1%})"
            f", status {lost_st:,.0f}"
        )

    triggers = np.array([r.get("kf_trigger", 0) for r in tracking], np.int64)
    keyframes = int(triggers.size and np.count_nonzero(triggers))
    if triggers.size:
        bits = [
            (n, int(np.count_nonzero(triggers & (1 << b)))) for b, n in enumerate(KEYFRAME_TRIGGERS)
        ]
        print(
            f"keyframes {keyframes} ({keyframes / triggers.size:.1%} of frames); triggers: "
            + ", ".join(f"{n} {c}" for n, c in bits if c)
        )

    quarter = max(ids.size // 4, 1)
    print("\nby quarter of the log: matching and load (p50)")
    print("  frames          pnp_px  improved  coverage  inliers  s/frame  vertices")
    for q in range(4):
        part = rows[q * quarter : (q + 1) * quarter]
        if not part:
            continue

        def med(key: str, rows: list[dict[str, Any]] = part) -> float:
            v = [r[key] for r in rows if r.get(key) is not None]
            return float(np.median(v)) if v else float("nan")

        before = [u for u in updates if u["frame"] <= part[0]["frame"]]
        after = [u for u in updates if u["frame"] <= part[-1]["frame"]]
        grow = ""
        if before and after:
            a, b = update_counts(before[-1])[1], update_counts(after[-1])[1]
            grow = f"{a:,.0f} -> {b:,.0f}"
        print(
            f"  {part[0]['frame']:5d}-{part[-1]['frame']:5d}  {med('pnp_median_px'):7.2f}"
            f"  {med('update_improved_share'):8.2f}  {med('pnp_coverage'):8.2f}"
            f"  {med('pnp_inliers'):7.0f}  {med('step_s'):7.2f}  {grow}"
        )

    print("\nflags (a frame listed here is where to look, not necessarily a fault)")

    def flag(name: str, mask: np.ndarray, note: str = "") -> None:
        hit = ids[mask]
        if hit.size:
            head = ", ".join(str(int(i)) for i in hit[:8])
            print(
                f"  {name:28s} {hit.size:5d} frames {note}: {head}"
                + (" ..." if hit.size > 8 else "")
            )

    track = np.array([r["status"] == "tracking" for r in rows])
    if tracking:
        typical = np.nanmedian([r.get("posterior_error_px", np.nan) for r in tracking])
        err = np.array([r.get("posterior_error_px", np.nan) for r in rows])
        flag("posterior error > 3x median", track & (err > 3 * typical))
        cov = np.array([r.get("pnp_coverage", np.nan) for r in rows])
        flag(
            "coverage < 5 % while tracking",
            track & (cov < 0.05),
            f"(median {np.nanmedian(cov[track]):.0%})" if track.any() else "",
        )
    flag("pose rejected", np.array([r["status"] == "rejected" for r in rows]))
    keyframe = np.array([bool(r.get("keyframe")) for r in rows])
    if keyframe.any():
        print(
            f"  keyframe step           median {np.nanmedian(steps[keyframe]):.2f} s, "
            f"ordinary {np.nanmedian(steps[~keyframe]):.3f} s"
        )
    flag("slow ordinary frame > 5x median", ~keyframe & (steps > 5 * np.nanmedian(steps)))
    seg = np.array([r.get("segment", 0) for r in rows])
    flag("segment start", np.r_[False, seg[1:] != seg[:-1]])
    if updates:
        last = updates[-1]
        print(
            f"\nrevisions {len(updates)} (one per {ids[-1] / max(len(updates), 1):.1f} frames); "
            f"last at frame {last['frame']}: surface "
            f"{last.get('surface_prior', 0):,} -> {last.get('surface_posterior', 0):,} "
            f"(+{last.get('surface_new', 0):,} new, -{last.get('surface_removed', 0):,} removed), "
            f"local reach {last.get('local_reach', float('nan')):.1f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
