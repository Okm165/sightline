"""Do the parts of a map agree where they saw the same space?  A check that needs no reference.

    sightline passes RUN_DIR... [--blocks 4] [--guard 300] [--json]

A reference judges the frames it registered into one model against each other; what a later
pass built in the same place, which no reference model happens to join, it cannot see.  The
map can be asked itself.  The run's keyframes are cut into ``--blocks`` stretches of time and
the surface is fused from each stretch alone.  Every other stretch's own surface samples (a
landmark or a dense sample the fusion takes as evidence: a ray from its keyframe to the range
it measured; keyframes within ``--guard`` frames of the surface's stretch are left out, they
are the same pass) are followed through that surface to the first crossing, exactly as
``sightline score`` follows COLMAP's keypoints:

* **at the sample** (within 25 % of its range): the two stretches agree;
* **before** it: the other stretch has a surface where this one saw through - one of the two
  is misplaced, and in the fused map this is a surface that is not there;
* **beyond**, or none: only this stretch mapped the place (no disagreement), or the other's
  surface lies behind where this one put it.

Shares are of the rays that meet the other stretch's surface at all.  The spread of
log(crossing / sample) among those at the sample is how far apart two passes put one surface.
The table of "before" by pair of stretches says which parts of the run disagree.

On a test recording, six runs of one version: 25-31 % of the rays meet another stretch's surface,
91-95 % of those at the sample, 1.0-2.9 % before it; two passes put one surface 3.3-3.9 % apart
in range, what two samples with a 2 % depth error (median) give.  By pair of stretches the
share before the sample is 1.4 % at the median and above 3 % for 8 pairs of 72: 10.6 % between
the first and the third quarter of one run, whose map the reference rated like the others (its
false surface there 1.1 %) because no reference model of a size it scores joins those parts.

Read from the run's ``online.pkl`` (a pickle executes code on load: only read your own); the
global stage is run on it first, as the run itself did.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import numpy.typing as npt

from .. import occupancy
from . import video
from .reference import RAY_REACH, SURFACE_SIGMA_VOXELS, first_crossing

FloatArray = npt.NDArray[np.float64]
AGREE = float(np.log(1.25))  # the reference judge's depth tolerance
RAYS_PER_KEYFRAME = 200  # a sampling density


def passes(path: Path, blocks: int, guard: int) -> dict[str, object]:
    """The report of one run: every stretch against every other, and pooled."""
    estimator = video.load_online(path).estimator
    estimator.global_refine()
    keyframes, store = estimator._trajectory.keyframes, estimator._landmarks
    camera, config, surface = estimator._cam(), estimator.config, estimator._surface
    resolution = surface.resolution
    assert resolution is not None
    frames = np.array([kf.frame_id for kf in keyframes], np.int64)
    edges = np.quantile(frames, np.linspace(0.0, 1.0, blocks + 1))
    block_of = np.minimum(np.searchsorted(edges, frames, side="right") - 1, blocks - 1)
    rng = np.random.default_rng(0)
    # Each keyframe's test rays: a sample of what the fusion takes as surface evidence (its
    # own bound on their sigma), as unit directions and ranges from the keyframe's centre.
    rays: list[tuple[FloatArray, FloatArray, FloatArray]] = []
    for index in range(len(keyframes)):
        origin, ends, sigmas, _ = surface._endpoints(keyframes, store, index, camera, config)
        ends = ends[sigmas <= config.occupancy_max_sigma_voxels * resolution]
        count = min(RAYS_PER_KEYFRAME, ends.shape[0])
        ray = ends[rng.choice(ends.shape[0], count, replace=False)] - origin
        sample = np.linalg.norm(ray, axis=1)
        ray, sample = ray[sample > 0.0], sample[sample > 0.0]
        rays.append((origin, ray / sample[:, None], sample))
    surface._revision_z.clear()  # ``_endpoints`` appends to the revision's statistics
    pairs: list[dict[str, float | int]] = []
    pooled: list[FloatArray] = []
    for builder in range(blocks):
        grid = occupancy.EvidenceGrid(resolution)
        for member in np.flatnonzero(block_of == builder):
            grid.add(surface._batch(keyframes, store, int(member), camera, config))
        surface._revision_z.clear()
        fused = grid.publish(config.occupancy_clamp, config.occupancy_batch_correlation)
        drawn = occupancy.posterior_sigma_voxels(fused.weight) <= SURFACE_SIGMA_VOXELS
        order = np.argsort(np.asarray(fused.keys)[drawn])
        keys = np.asarray(fused.keys)[drawn][order]
        values = np.asarray(fused.distance, np.float64)[drawn][order]
        low, high = float(edges[builder]), float(edges[builder + 1])
        apart = (frames < low - guard) | (frames > high + guard)
        for viewer in range(blocks):
            logs = [
                np.log(
                    first_crossing(
                        keys, values, resolution, rays[i][0], rays[i][1], RAY_REACH * rays[i][2]
                    )
                    / rays[i][2]
                )
                for i in np.flatnonzero((block_of == viewer) & apart)
                if rays[i][2].size
            ]
            if viewer == builder or not logs:
                continue
            log = np.concatenate(logs)
            pooled.append(log)
            pairs.append({"rays_of": viewer, "surface_of": builder, **_shares(log)})
        del grid, fused, keys, values
        gc.collect()
    stretches = [[int(edges[b]), int(edges[b + 1])] for b in range(blocks)]
    return {"stretches": stretches, "pairs": pairs, **_shares(np.concatenate(pooled))}


def _shares(log: FloatArray) -> dict[str, float | int]:
    """Verdicts of the rays ``log`` = log(crossing / sample), NaN where there is no crossing."""
    met = log[np.isfinite(log)]
    agree = met[np.abs(met) <= AGREE]
    spread = 1.4826 * float(np.median(np.abs(agree - np.median(agree)))) if agree.size else 0.0
    return {
        "rays": int(log.size),
        "meet": met.size / max(log.size, 1),
        "at_sample": agree.size / max(met.size, 1),
        "before": float(np.mean(met < -AGREE)) if met.size else 0.0,
        "beyond": float(np.mean(met > AGREE)) if met.size else 0.0,
        "bias": float(np.median(agree)) if agree.size else 0.0,
        "spread": spread,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="sightline passes", description=(__doc__ or "").split("\n\n")[0]
    )
    parser.add_argument("runs", nargs="+", help="run directories containing online.pkl")
    parser.add_argument("--blocks", type=int, default=4, help="stretches of time")
    parser.add_argument("--guard", type=int, default=300, help="frames kept out around one")
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    args = parser.parse_args(argv)
    for run in args.runs:
        report = passes(Path(run) / "online.pkl", args.blocks, args.guard)
        if args.json:
            print(json.dumps({"run": run, **report}, indent=1))
            continue
        stretches, pairs = report["stretches"], report["pairs"]
        assert isinstance(stretches, list) and isinstance(pairs, list)
        print(
            f"{run}: {report['rays']} rays, {report['meet']:.1%} meet another stretch's surface; "
            f"of those at the sample {report['at_sample']:.1%}, before it {report['before']:.2%}, "
            f"beyond {report['beyond']:.2%}; between passes: bias {report['bias']:+.2%}, "
            f"spread {report['spread']:.2%}"
        )
        print("  before the sample, rays of (rows) through the surface of (columns), % (met):")
        table = {(row["rays_of"], row["surface_of"]): row for row in pairs}
        names = [f"{first}-{last}" for first, last in stretches]
        print("  " + " " * 12 + "".join(f"{name:>16s}" for name in names))
        for viewer, name in enumerate(names):
            cells = [
                f"{100 * cell['before']:7.2f} ({cell['meet']:4.0%})" if cell else " " * 14
                for cell in (table.get((viewer, builder)) for builder in range(len(names)))
            ]
            print(f"  {name:>12s}" + "".join(f"{cell:>16s}" for cell in cells))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
