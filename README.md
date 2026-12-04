# Sightline

Monocular visual odometry and probabilistic surface mapping from one calibrated camera, on
NumPy, OpenCV and SciPy.  Each frame becomes a pose and an updated map: landmarks with
covariances, a fused signed-distance surface and the keyframe path.  After the last frame a
global stage adjusts the map, closes loops over Sim(3) and joins its segments.  Every number it
uses is measured from the data, a statistical confidence, or a setting that states its reason.

## Install

```sh
pip install ".[bench]"        # Python 3.11-3.13; in a clone with uv: uv sync --all-extras
```

## Use

```sh
sightline demo                                             # a synthetic scene, mapped and scored against its truth
sightline map video.mp4 --camera camera.json --run runs/mine
sightline view runs/mine                                   # rotate the map, or --save map.png
sightline                                                  # every command; COMMAND --help for its options
```

The camera file describes the decoded image (an OpenCV calibration, or the intrinsics COLMAP
finds for the video's frames); `distortion` is optional, in OpenCV's order:

```json
{"width": 1920, "height": 1080, "fx": 1450.0, "fy": 1450.0, "cx": 959.5, "cy": 539.5}
```

A run directory holds `map.npz`, the log and `review/`: open `review/live.html` while it runs and
`review/index.html` afterwards.  `sightline settings > settings.toml` writes every setting with
its default and its reason; pass the file with `--config`, or single values with `--set NAME=VALUE`.

## Checking a result

A map's agreement with itself cannot show that it is globally wrong.  `sightline passes RUN` asks
whether the run's parts agree where they saw the same space (map with `--dump RUN/online.pkl`);
`sightline score RUN --reference ... --depth-reference ...` compares the path and the surface
with a COLMAP reconstruction of the same video.

## Library

```python
from sightline import Camera, Config, Estimator, Frame

camera = Camera(fx=1450.0, fy=1450.0, cx=959.5, cy=539.5, width=1920, height=1080)
estimator = Estimator(Config())
for index, (timestamp, grey) in enumerate(frames):  # grey: uint8 H x W
    snapshot = estimator.step(Frame(frame_id=index, timestamp_s=timestamp, image=grey, camera=camera))
final_map = estimator.global_refine()
```

`docs/FRAME_LOOP.md` describes each step of a frame and what it logs.

## Limitations

* Monocular: the map's unit is its first baseline and drifts, most across fast pans with few tracks.
* A loss splits the run into segments; they are joined where a revisit measures their similarity.
* Texture-poor surfaces get no dense depth, and one voxel size serves every distance.

## Development

`just check` runs ruff, mypy --strict and pytest.  MIT licensed.
