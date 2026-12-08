# Sightline development.  A run is a `sightline` command (`uv run sightline`); tools/ renders its review video and floor plan.

set shell := ["bash", "-euo", "pipefail", "-c"]

# recipes of your own, kept out of version control
import? 'private/justfile'

# list recipes
default:
    @just --list --unsorted

# install with GPU support (GPU=cuda for NVIDIA, GPU=rocm for AMD), plots, the dev tools and
# the depth model:  just setup  |  just GPU=rocm setup
GPU := "cuda"
setup:
    uv sync --extra {{GPU}} --extra plot
    just depth-model

# the depth model (MoGe-2, MIT): its code without its demo's dependencies; weights download on first run
depth-model:
    uv pip install huggingface_hub
    uv pip install --no-deps \
        "moge @ git+https://github.com/microsoft/MoGe.git@74fbce054ebed49800de42d0ad0e83495065719a" \
        "utils3d_moge @ git+https://github.com/EasternJournalist/utils3d-moge.git@62f09d58509485564e24d5d9f6aac9ee9ebc0c37"

# format and fix what ruff can
fmt:
    uv run ruff format src tests tools
    uv run ruff check --fix src tests tools

# lint, formatting, types and tests
check:
    uv run ruff check src tests tools
    uv run ruff format --check src tests tools
    uv run mypy src tests
    uv run pytest -q

# explore a run's dense surface in a 3D window: drag = rotate, right-drag = pan, scroll = zoom
#   just explore runs/video                   # orbit with the camera path drawn through it
#   just explore runs/video --view top        # fast top-down density map
#   just explore runs/video --color height    # colour by height when texture is noisy
explore *args:
    uv run sightline explore {{args}}

# interactive 3D in your local browser while working over ssh (no X needed on the host):
#   just explore-serve runs/video
# then on your machine:  ssh -L 8090:localhost:8090 <user>@<host>   and open
#                        http://localhost:8090/explore.html
explore-serve RUN PORT="8090":
    uv run sightline explore {{RUN}} --serve {{PORT}} --points 800000

# the two static projections of a run's surface (for reports and quick checks)
mesh RUN OUT:
    uv run sightline explore {{RUN}} --view top --save {{OUT}}-top.png --no-path
    uv run sightline explore {{RUN}} --view oblique --save {{OUT}}-oblique.png --no-path

# the review video: every frame beside the map seen from its final pose, prior and posterior paths
replay RUN *args:
    uv run python tools/replay.py {{RUN}} {{args}}

# the floor plan: landmarks between floor and ceiling, seen from above, with the camera path
plan RUN *args:
    uv run python tools/plan.py {{RUN}} {{args}}
