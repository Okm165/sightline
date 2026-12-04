# Sightline.  Each recipe is a `sightline` command; `uv run sightline` lists all of them.

set shell := ["bash", "-euo", "pipefail", "-c"]

# recipes of your own, kept out of version control
import? 'private/justfile'

# list recipes
default:
    @just --list --unsorted

# install the package with video, plots and the dev tools
setup:
    uv sync --all-extras

# lint, formatting, types and tests
check:
    uv run ruff check src tests
    uv run ruff format --check src tests
    uv run mypy src tests
    uv run pytest -q

# try it without data: a synthetic scene, mapped and scored against its truth (runs/demo)
demo:
    uv run sightline demo --dense

# map a video into a run directory: `just map VIDEO CAMERA [runs/NAME] [options of sightline map]`
map video camera run="runs/out" *options:
    uv run sightline map {{video}} --camera {{camera}} --run {{run}} {{options}}

# look at a run's map
view run="runs/demo":
    uv run sightline view {{run}}
