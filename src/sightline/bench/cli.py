"""The ``sightline`` command: one entry point for every tool of the package.

    sightline COMMAND [options]        # `sightline COMMAND --help` for the options of each

Each command is a module of :mod:`sightline.bench` with its own ``main``; it is imported only
when it is run, so ``sightline settings`` does not load the video decoder or the plotting.
"""

from __future__ import annotations

import importlib
import sys

# name -> (module, what it does)
COMMANDS: dict[str, tuple[str, str]] = {
    "demo": ("demo", "try it without data: a synthetic scene, mapped and scored against its truth"),
    "settings": ("video", "print every setting with its default and its meaning, as TOML"),
    "map": ("video", "map a video (with its --camera calibration) into a run directory"),
    "view": ("view", "look at a map: rotate it, or --save a PNG"),
    "report": ("report", "REPORT.md and review/FRAMES.md of a run"),
    "inspect": ("inspect_run", "per-frame health of a run from its logs (works while it runs)"),
    "live-view": ("live_view", "a video of the estimator at work (a run made with --dump)"),
    "passes": ("passes", "do the parts of a run agree where they saw the same space? (--dump)"),
    "score": ("reference", "score a run against a COLMAP reconstruction of the same video"),
    "truth": ("score", "score a map against a known camera path (the demo's truth.npz)"),
}


def usage() -> str:
    width = max(len(name) for name in COMMANDS)
    lines = [f"  {name:<{width}}  {text}" for name, (_, text) in COMMANDS.items()]
    return (
        "usage: sightline COMMAND [options]\n\ncommands:\n"
        + "\n".join(lines)
        + ("\n\n`sightline COMMAND --help` lists the options of a command.")
    )


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else list(argv)
    if not args or args[0] in ("-h", "--help"):
        print(usage())
        return 0 if args else 2
    name, rest = args[0], args[1:]
    if name not in COMMANDS:
        print(f"sightline: unknown command {name!r}\n\n{usage()}", file=sys.stderr)
        return 2
    module = importlib.import_module(f"sightline.bench.{COMMANDS[name][0]}")
    if name == "settings":
        print(module.settings_toml())
        return 0
    return int(module.main(rest) or 0)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
