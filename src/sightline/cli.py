"""The ``sightline`` command.

    sightline run VIDEO [VIDEO ...] [-o RUN] [-c settings.toml] [--set SECTION.KEY=VALUE ...]
    sightline report RUN [RUN ...] the health report of runs
    sightline verify RUN [VIDEO]   the trajectory against the video itself (independent of the
                                   run's own map): local, loop and scale error in pixels
    sightline config [RUN]         every setting with its meaning (or a run's resolved settings)
    sightline devices              the GPUs this host offers (CUDA or ROCm) and what auto picks

Several videos run one after another, each into its own directory.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path


def _run(args: argparse.Namespace) -> int:
    from . import config

    settings = config.load(
        args.config, list(args.set) + ([f"dense.device={args.device}"] if args.device else [])
    )
    videos = [Path(v) for v in args.video]
    missing = [str(v) for v in videos if not v.exists()]
    if missing:
        print(f"sightline run: no such video: {', '.join(missing)}", file=sys.stderr)
        return 2
    # OpenMP/BLAS read their thread count when they load: set it before numpy does.
    if settings.device.threads > 0:
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ.setdefault(name, str(settings.device.threads))
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")  # idle threads sleep, not spin
    from .run import run

    stamp = time.strftime("%Y%m%d-%H%M%S")
    for video in videos:
        if len(videos) == 1:
            out = Path(args.output) if args.output else Path("runs") / f"{video.stem}-{stamp}"
        else:
            out = (
                Path(args.output) if args.output else Path("runs") / f"batch-{stamp}"
            ) / video.stem
        print(f"run {video} -> {out}", flush=True)
        summary = run(video, out, settings)
        print(
            f"done: {summary['frames']} frames, {100 * summary['tracked_share']:.1f} % posed, "
            f"{summary['keyframes']} keyframes, {summary['segments']} segment(s), "
            f"{summary['fps']:.1f} fps.  Report: {out}/health.txt"
        )
        verdict = summary.get("verdict") or {}
        if verdict.get("level") in ("bad", "watch"):
            reasons = "; ".join(str(r) for r in (verdict.get("reasons") or []))
            print(f"{verdict['level'].upper()}: {reasons}", file=sys.stderr)
    return 0


def _devices(args: argparse.Namespace) -> int:
    """Every GPU visible to PyTorch (CUDA or ROCm alike), and the choices ``auto`` makes."""
    from . import config
    from . import device as gpu_devices

    settings = config.load(args.config, [])
    allowed = gpu_devices.excluded(settings.device.exclude)
    torch = gpu_devices._torch()
    if torch is None or not torch.cuda.is_available():
        print("no GPU visible to PyTorch: the CPU path is used (install the rocm or cuda extra)")
        return 0
    backend = f"ROCm {torch.version.hip}" if torch.version.hip else f"CUDA {torch.version.cuda}"
    print(f"PyTorch {torch.__version__}, {backend}, {torch.cuda.device_count()} GPU(s)")
    every = {g["index"]: g for g in gpu_devices.gpus()}
    usable = {g["index"] for g in gpu_devices.gpus(allowed)}
    print(
        f"{'index':>5} {'bus':>4} {'free GB':>8} {'total':>6} {'busy %':>7} {'link err':>9}  name"
    )
    for index, gpu in sorted(every.items()):
        errors = gpu_devices.link_errors(gpu["bus"]) if gpu["bus"] >= 0 else None
        note = "" if index in usable else "  (excluded)"
        print(
            f"{index:>5} {gpu['bus']:>4x} {gpu['free'] / 2**30:>8.1f} {gpu['total'] / 2**30:>6.0f} "
            f"{gpu['busy']:>7.0f} {'-' if errors is None else errors:>9}  {gpu['name']}{note}"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sightline", description="Monocular visual odometry")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="map one or more videos")
    run.add_argument("video", nargs="+")
    run.add_argument("-o", "--output", help="run directory (a batch: the parent directory)")
    run.add_argument("-c", "--config", type=Path, help="TOML settings file")
    run.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE")
    run.add_argument("--device", help="the dense surface's GPU (--set dense.device=cuda:N)")
    report = commands.add_parser("report", help="health report of runs")
    report.add_argument("run", type=Path, nargs="+")
    gpus = commands.add_parser("devices", help="the GPUs this host offers and what auto picks")
    gpus.add_argument("-c", "--config", type=Path, help="TOML settings file ([device] exclude)")
    show = commands.add_parser("config", help="every setting with its meaning, as TOML")
    show.add_argument("run", type=Path, nargs="?")
    explore_cmd = commands.add_parser(
        "explore", help="explore a run's dense surface interactively (drag rotates, scroll zooms)"
    )
    explore_cmd.add_argument("run", help="run directory (or a .ply path)")
    explore_cmd.add_argument("--view", default="orbit", choices=("orbit", "top", "oblique"))
    explore_cmd.add_argument("--points", type=int, default=400_000)
    explore_cmd.add_argument("--color", default="texture", choices=("texture", "height"))
    explore_cmd.add_argument("--save", type=Path)
    explore_cmd.add_argument("--html", type=Path)
    explore_cmd.add_argument("--serve", nargs="?", const=8080, type=int, metavar="PORT")
    explore_cmd.add_argument("--no-path", action="store_true")
    explore_cmd.add_argument("--segment", help="one segment's field: 10 or seg10")
    explore_cmd.add_argument("--all", action="store_true", dest="every")
    verify_cmd = commands.add_parser(
        "verify", help="score a run's trajectory against its video (an external check)"
    )
    verify_cmd.add_argument("run", type=Path)
    verify_cmd.add_argument("video", type=Path, nargs="?")
    verify_cmd.add_argument("--every", type=float, default=0.5, help="sampling interval [s]")
    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            return _run(args)
        if args.command == "verify":
            from . import verify

            print(verify.report(verify.verify(args.run, args.video, every_s=args.every)))
            return 0
        if args.command == "report":
            from . import health

            for folder in args.run:
                print(health.render(health.write_report(folder), str(folder)))
            return 0
        if args.command == "devices":
            return _devices(args)
        if args.command == "config":
            if args.run is not None:
                print((args.run / "settings.toml").read_text())
            else:
                from .config import Settings

                print(Settings().to_toml())
            return 0
        if args.command == "explore":
            from . import explore

            argv2 = [
                str(args.run),
                "--view",
                args.view,
                "--points",
                str(args.points),
                "--color",
                args.color,
            ]
            if args.save:
                argv2 += ["--save", str(args.save)]
            if args.no_path:
                argv2 += ["--no-path"]
            if args.html:
                argv2 += ["--html", str(args.html)]
            if args.serve:
                argv2 += ["--serve", str(args.serve)]
            if args.segment:
                argv2 += ["--segment", args.segment]
            if args.every:
                argv2 += ["--all"]
            return explore.main(argv2)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"sightline {args.command}: {error}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
