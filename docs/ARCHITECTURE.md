# Architecture

One video in; a camera path, a sparse map, a dense surface and a judgement of both out.
Offline: the whole video is processed, and the final estimate uses all of it.

## Data flow

```
video.py  decode (PyAV), undistort, grey ──┐
                                           ├─ track.extract   SIFT keypoints (pool of processes)
                                           └─ depth.reduced   the image at the depth model's size
                                                    │
track.Tracker.step   per frame                      ▼
  prior      constant-velocity prediction, width = its own measured miss (track.Motion)
  measure    descriptors vs the window's keyframes + guided search (track._search)
  posterior  MAP pose: landmarks (covariance-weighted), bearings, prior (pnp.pnp_pose)
  lost       chain: PnP against the previous frame's keypoints at the model's depth (_chain);
             after tracking.reinit_after_s a new segment from two views (twoview), placed
             at the chained pose, in the depth model's unit
  keyframe   depth model (depth.DepthModel) -> each keypoint's log depth
             link tracks, triangulate (map.triangulate), window bundle adjustment of pixels
             and depths together (map.adjust -> adjust.solve_window)
                                                    │
run._finish   given everything                      ▼
  refine     a sweep of window adjustments (map.refine)
  loops      links between keyframes that see one place (loops.py); one Sim(3) pose graph
             (posegraph.optimise): chain + links, variance components, each keyframe's
             scale as the model measured it (posegraph.Scale), a level roll (Gravity)
  path       every frame from its keyframe, smoothed by its pose information (map.smooth_path)
  outputs    trajectory.tum, keyframes.tum, landmarks.ply (>= 3 views)
  surface    plane-sweep stereo + TSDF at the final poses, in a child process (dense, surface)
  judgement  verify.py: the path against the video's own SIFT matches; health.py: the verdict
```

## Measurements and their noise

| measurement | model | noise |
|---|---|---|
| keypoint pixel | pinhole projection of a landmark | `sigma_px`, measured from the window adjustment's residuals |
| keypoint depth | log depth of the landmark in the keyframe | 3 % within an image + 5 % per image (shared), measured against triangulation |
| motion | constant velocity | RMS of its own recent misses |
| loop link | Sim(3) between two keyframes | its fit's information, variance component per group |
| roll | the image's horizontal axis is level | the measured roll spread (robust) |

Everything is a Gaussian (robustified where outliers occur) in one of three solvers:
`pnp` (one pose), `adjust` (a window of poses and points, Schur complement), `posegraph`
(all keyframes).

## Modules

| module | role |
|---|---|
| `video`, `camera`, `rigid`, `noise`, `motion` | decoding, pinhole camera, SE(3)/SO(3), chi-square gates, motion helpers |
| `track` | the per-frame estimator |
| `depth` | the single-image depth model |
| `pnp`, `epipolar`, `twoview`, `triangulate`, `adjust` | the geometric estimators |
| `map` | keyframes, landmarks, segments, window adjustment, refine, path smoothing |
| `loops`, `posegraph` | loop links and the global pose graph |
| `dense`, `surface`, `ply` | dense surface and PLY files |
| `verify`, `health` | the external check and the report |
| `calibrate` | the field of view when none is given |
| `run`, `cli`, `config`, `device`, `explore` | pipeline, command line, settings, GPUs, viewer |

`docs/RESULTS.md` has the measured results and what was tried and reverted.
