# Sightline development.  Everything a user runs is a `sightline` command (`uv run sightline`).

set shell := ["bash", "-euo", "pipefail", "-c"]

# recipes of your own, kept out of version control
import? 'private/justfile'

# list recipes
default:
    @just --list --unsorted

# install the package with video, plots and the dev tools
setup:
    uv sync --all-extras

# format and fix what ruff can
fmt:
    uv run ruff format src tests
    uv run ruff check --fix src tests

# lint, formatting, types and tests
check:
    uv run ruff check src tests
    uv run ruff format --check src tests
    uv run mypy src tests
    uv run pytest -q

# a synthetic scene, mapped and scored against its truth (runs/demo)
demo:
    uv run sightline demo
