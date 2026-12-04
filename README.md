# Sightline

Monocular visual odometry and probabilistic surface mapping from one calibrated camera, built
on NumPy, OpenCV and SciPy.  Each frame becomes a pose and an updated map: landmarks with
covariances, a fused signed-distance surface and the keyframe path.  After the last frame a
global stage adjusts every segment, closes loops over Sim(3) and registers segments onto each
other.  The numbers it uses are measured from the data (pixel noise, dense depth noise, loop
precision), statistical confidences, or settings that state their reason.

Research code: monocular, so the map is in the unit of its first baseline, not metres.

## Install

Python 3.11-3.13.

```sh
uv sync --all-extras            # in a clone, with uv: core + video and plots + dev tools
pip install ".[bench]"          # or into any environment
sightline                       # lists the commands
```

## Quick start

```sh
sightline demo --dense          # a synthetic scene: rendered, mapped and scored against its truth
sightline view runs/demo        # rotate the map, or --save map.png
```

The demo takes about three minutes: 67 of 72 frames get a pose (the first five initialise) and
the camera positions are within 0.1 % of the path after one similarity alignment.

For your own video you need a calibration for the size it decodes to (OpenCV ChArUco, or the
intrinsics COLMAP finds for its frames); pixel centres are integers, `distortion` is optional
and in OpenCV's order:

```json
{"width": 1920, "height": 1080, "fx": 1450.0, "fy": 1450.0, "cx": 959.5, "cy": 539.5,
 "distortion": [-0.01, 0.0, 0.0, 0.0, 0.0]}
```

```sh
sightline map video.mp4 --camera camera.json --run runs/myrun
sightline view runs/myrun
```

While it runs, `runs/myrun/review/live.html` shows the newest frame and map update, refreshed
every 3 s.  `--scale 0.5` maps half-size frames, `--max-frames N` stops early and still saves
the map, `--dump runs/myrun/online.pkl` keeps what `passes` and `live-view` need.

## Commands

| command | does |
|---|---|
| `demo` | a synthetic scene with withheld truth: video, map, score |
| `map` | map a video into a run directory (`map.npz`, `review/`, the log) |
| `settings` | every setting with its default and meaning, as TOML |
| `view` | look at a map, interactively or `--save` a PNG |
| `report` | `REPORT.md` and `review/FRAMES.md` of a run |
| `inspect` | per-frame health of a run from its logs, also while it runs |
| `live-view` | a video of the estimator at work (`--dump` run) |
| `passes` | do the run's parts agree where they saw the same space? (`--dump` run) |
| `score` | score a run against a COLMAP reconstruction of the same video |
| `truth` | score a map against a known camera path |

`sightline COMMAND --help` gives the options.  With [just](https://just.systems), `just` lists a
few shortcuts and `just check` runs ruff, mypy --strict and pytest.

## Settings

`sightline settings > settings.toml` writes every setting with its default and the comment that
explains it.  Pass the edited file with `sightline map ... --config settings.toml`, or single
values with `--set NAME=VALUE`.  Unknown names and wrong types are errors.

## Checking a result

A map's agreement with itself cannot show that it is globally wrong.  Two checks can:

* `sightline passes runs/myrun` needs no reference: the surface is fused from each stretch of the
  run alone and every other stretch's samples are followed through it; where two parts saw the
  same space they should agree, and a ray that meets another part's surface early is a surface
  that is not there.
* `sightline score runs/myrun --reference colmap.npz --depth-reference colmap_depth.npz` judges
  the path and every COLMAP keypoint, as a ray through the surface, against a COLMAP
  reconstruction of the same video (the file formats are in `sightline score --help`).
  `--against OTHER_RUN` compares two runs instead: two seeds show the run-to-run spread.

## Library

```python
from sightline import Camera, Config, Estimator, Frame

camera = Camera(fx=1450.0, fy=1450.0, cx=959.5, cy=539.5, width=1920, height=1080)
estimator = Estimator(Config())
for index, (timestamp, grey) in enumerate(frames):  # grey: uint8 H x W
    snapshot = estimator.step(Frame(frame_id=index, timestamp_s=timestamp, image=grey, camera=camera))
final_map = estimator.global_refine()
```

`docs/FRAME_LOOP.md` describes each step of a frame and the log column it writes.

## Limitations

* The map's unit drifts, most across fast pans with few tracks; a stretch no revisit reaches
  keeps its drift.
* A loss splits the run into segments; a segment is placed when a revisit measures its
  similarity to the rest.
* Texture-poor surfaces get no dense depth, and one voxel size serves every distance.
* Rectified pinhole camera; distortion is undone before estimation.
* `online.pkl` is a pickle: load only dumps you made.

## License

MIT
