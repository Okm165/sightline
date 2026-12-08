# Sightline

Monocular visual odometry and dense mapping from a video.  Out come the camera path, the
sparse map, a dense surface, and a report that scores the path against the video itself.

## Install

```sh
uv sync --extra cuda --extra plot     # NVIDIA;  --extra rocm for AMD;  neither for CPU only
just depth-model                      # the single-image depth model (MoGe-2, MIT)
```

`just setup` does both.  MoGe is installed without its demo's dependencies, outside the lock
file, so a later `uv sync` removes it: run `just depth-model` again after one.

A GPU matches descriptors, runs the depth model and builds the dense surface.  Without one
the run maps without depth (`frontend.depth_model = ""`): its scale then drifts.

## Run

```sh
sightline run video.mp4                       # -> runs/video-<time>/
sightline report runs/video-<time>            # the health report (health.txt)
sightline verify runs/video-<time>            # the trajectory against the video's own SIFT matches
sightline explore runs/video-<time> --html map.html   # the map in 3D, one offline file
sightline explore runs/video-<time> --serve 8090      # ... or served (ssh -L 8090:localhost:8090)
sightline config > settings.toml              # every setting with its meaning
sightline run video.mp4 -c settings.toml --set dense.enabled=false --set video.hfov_deg=63
just replay runs/video-<time>                 # replay.mp4: every frame beside the map seen
                                              # from its final pose, prior and posterior paths
just plan runs/video-<time>                   # plan.png: the floor plan, walls and camera path
```

Without a calibration file (`--set video.camera=camera.json`: `fx, fy, cx, cy, width,
height[, distortion]` of the decoded image) and without `video.hfov_deg`, the field of view
and one radial distortion coefficient are **measured from the video**: the first keyframes are
mapped at a guess and the focal length and distortion that minimise the adjusted reprojection
cost are used for the run.

A run directory holds `trajectory.tum` (TUM: every posed frame's final pose), `keyframes.tum`,
`landmarks.ply`, `surface.ply` (the dense mesh, fused at the final poses), `log.jsonl` (one
line per frame: status, the **prior** pose predicted before the frame was seen and the
**posterior** pose measured from it, every measured quantity), `verify.json`, `health.txt` /
`health.json` and `run.json` (inputs, camera, settings, summary).

## How it works

The estimator is one Bayesian recursion over one kind of measurement, a SIFT keypoint:

* **Per frame** - the prior is the constant-velocity prediction, a Gaussian whose width is
  the model's own measured one-step miss.  The frame's keypoints are matched to the
  descriptors of the window's keyframes, and each window landmark not matched is looked for
  within its 99 % bound around its predicted projection.  The posterior is the maximum a
  posteriori pose: landmarks weighted by their covariances, keypoints without depth as
  *bearings* (a ray from their keyframe, the depth spread of the scene along it) and the
  prior.  A keypoint is located in each image on its own, so its error does not grow along a
  track, and the same descriptor finds a landmark again after a blur or a gap.
* **Per keyframe** - a single-image depth model (MoGe-2) gives each keypoint a depth: a
  measurement of scale, in one unit in every image (3 % within an image, 5 % between images,
  measured against the run's own triangulation).  The keypoints the posterior explains join
  their tracks; tracks with enough views become landmarks with a covariance; a window bundle
  adjustment re-estimates the newest keyframes and their landmarks from the pixels and the
  depths jointly, and its residuals measure the pixel noise.
* **Lost** - each frame of a loss (a fast blurred pan) is posed against the frame before:
  its keypoints at the model's depth, PnP with the motion prior.  With no pose in the map for
  `tracking.reinit_after_s` a new segment starts from two views, in the model's unit, placed
  where that chain carried the camera.
* **Given everything** - a sweep of window adjustments; links between keyframes that see the
  same place (their own descriptors, a bag of words to choose candidates, essential-matrix
  verification, a Sim(3) from shared depths); one Sim(3) pose graph over every keyframe of
  every segment with variance-component weights, each keyframe's scale as the depth model
  measured it and a level roll (a hand-held camera is held upright); the sweep again; the path of every frame,
  smoothed by its pose information; the dense surface fused at the final poses.
* **Judgement** - `verify` re-matches the video's frames with SIFT, independently of the
  map, and scores the trajectory against them: the epipolar error of frame pairs half a second
  to four seconds apart (beside the images' own), three-view reprojection (scale), and where
  a point mapped at one visit lands at the next.  `health.txt` puts the verdict on those
  numbers; the estimator's account of itself (explained share, residuals against its noise
  model, prior-to-posterior miss) is reported beside them, not as the judge.

Measured results on two home videos, and what was tried and reverted:
[docs/RESULTS.md](docs/RESULTS.md).  The data flow and modules:
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Library

```python
from sightline import Camera, Settings
from sightline.track import Tracker, extract

tracker = Tracker(Settings(), Camera(fx=1450, fy=1450, cx=959.5, cy=539.5, width=1920, height=1080))
for frame_id, (timestamp, grey) in enumerate(frames):        # grey: uint8 H x W
    result = tracker.step(frame_id, timestamp, extract(grey, 2000))   # prior, posterior, metrics
path = tracker.map.final_path()                                       # frame id -> T_CL
```

## Limitations

* The map's unit is the depth model's (close to metres; not checked against a tape here).
  Position and turn drift are corrected only where the camera returns to a place it saw.
* A loss the chain cannot follow (nothing matches between consecutive frames) leaves the new
  segment where the camera was last posed; only a loop link places it exactly.
* Untextured surfaces get no dense depth.

## Development

`just check` runs ruff, mypy --strict and pytest.  MIT licensed.
