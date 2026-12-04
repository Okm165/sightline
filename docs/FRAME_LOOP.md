# The frame loop, and the record each step leaves

`Estimator.step(frame)` consumes each frame once, in the order below.  Every step writes what it
measured into the frame's diagnostics; `sightline map --run DIR` logs them as one JSON line per
frame in `DIR/review/frames.jsonl`, flushed as it is written, so the file can be read while the
run is going (`sightline inspect DIR`, or `DIR/review/index.html`).

| # | step | what it does | log columns |
|---|---|---|---|
| 1 | association (`_associate`) | LK from the previous image; each mapped track is seeded at its landmark's projection through the predicted pose and re-measured against its keyframe's image; a track survives when the unseeded forward/backward round trip closes within the gate of the measured pixel noise.  The tracks also measure the rotation since the last frame, and while the pose is lost the direction of travel | `tracks`, `tracked`, `track_survival`, `lost_status`, `lost_round_trip`, `lost_outside`, `lost_duplicate`, `template_realigned`, `gyro_tracks`, `coast_increment` |
| 2 | relocalisation (only while lost) | the frame's ORB features against keyframes' triangulated keypoints, covariance-aware PnP | `reloc_candidates`, `reloc_best_inliers`, `relocalized`, `relocalize_inliers`, `relocalize_keyframe_age` |
| 3 | re-acquisition (`_reacquire`) | landmarks of recent keyframes the tracker lost, searched at their predicted pixel | `reacquire_considered`, `reacquire_in_view`, `reacquire_aligned`, `reacquired` |
| 4 | replenishment (`_replenish`) | new corners per grid cell where their predicted LK precision is good enough | `requested`, `detected` |
| 5 | initialisation (before a map, and after a loss that relocalisation did not end) | two-view bootstrap: essential matrix, parallax, planarity and point-quality tests; the pixel noise from its epipolar residuals | `status: initializing`, `reason` |
| 6 | pose (`_track`) | covariance-aware PnP with the motion model as a Gaussian prior; chi-square gates; acceptance asks whether image and prior together determine the pose | `associations`, `pnp_inliers`, `pnp_median_px`, `pnp_coverage`, `pose_image_sigma_px`, `pose_prior_share`, `pose_weakest_information` |
| 7 | the update's check | every landmark measured twice, through the predicted pose (prior) and the fitted one (posterior) | `prior_median_px`, `prior_error_px`, `posterior_error_px`, `update_improved_share`, `prediction_shift_ratio`, `prediction_turn_deg` |
| 8 | keyframe decision (`_accept`) | four triggers: translational flow, total flow, landmark support lost, coverage drop; a blurred frame (the detector found nothing it asked for) is vetoed | `kf_trigger` (one bit per trigger), `kf_vetoed`, `kf_flow_translational`, `kf_support`, `kf_coverage` |
| 9 | keyframe (`_add_keyframe`) | new landmarks from the keyframes that saw a track (chi-square tested); window bundle adjustment; a refit of every landmark from its original pixels; dense two-view depth to partner keyframes; revisits (placing a restarted segment, closing loops); a map revision | `new_landmarks`, `ba_median_px`, `ba_scale_ratio`, `registered_scale`, `loop_graph_applied`, `revision`, `landmarks` |

A rejected frame has no measured pose and changes no map.  The motion model's prediction is
recorded for it as a provisional pose (`provisional`), so the path continues through a loss;
after `reinit_after_lost` consecutive rejections without a relocalisation a new segment is
initialised (`segment` steps up).  After the last frame `Estimator.global_refine()` adjusts each
segment as one problem, measures every revisit again, registers segments onto each other, solves
the pose graph once more and rebuilds the surface from the original evidence.

## The pose is a maximum a posteriori estimate

The pose of a frame is the posterior mean under its image measurements and a Gaussian motion
prior (`coast.MotionModel`):

* the prior's mean carries the camera centre linearly and compounds the rotations the tracks
  measured frame to frame; while the pose is lost the centre follows the measured direction of
  travel with the last measured step length, scaled by how the image flow changed;
* its width is measured, not configured: every accepted frame records how far the one-step
  prediction missed it (`prediction_shift_ratio`, `prediction_turn_deg`), and the prior's
  per-axis sigma is the robust scale of those misses, at least one tracking pixel; over a gap it
  grows linearly in translation and as a random walk in rotation;
* `pose_prior_share` says how much of a pose came from the prior; a frame where it is large was
  carried by the model, not the image.

## Three prior/posterior pairs

1. **Pose** (step 7): in `review/frames/frame_NNNNN.jpg` cyan vectors point to where the prior
   put each landmark, magenta to where the fitted pose puts it (magnified).  Long cyan and short
   magenta: the prediction was wrong and the fit fixed it.  Both long: the landmark is wrong.
2. **Map revision** (each keyframe): `review/updates/rev_NNNNN.png` shows the surface before
   and after the update, coloured kept / new / removed; the counts are in
   `review/updates.jsonl` (`surface_prior`, `surface_posterior`, `surface_new`,
   `surface_removed`).
3. **Surface cell**: the fused range residual is `N(d, h / sqrt(weight))`; the viewer's
   `surface-sigma` and `uncertainty` colours show that posterior (`sightline view DIR --colour
   surface-sigma`).

## Where to look

While a run is going, `python -m webbrowser runs/NAME/review/live.html` opens a page that
refreshes every 3 s: the newest frame with its associations (green: pose inlier, red: rejected
landmark, yellow: track without a landmark) and its prior/posterior vectors, the last map update
before and after, and the run's health so far.  After the run:

| artifact | shows |
|---|---|
| `live.html`, `live_frame.jpg` | the newest frame with its prior/posterior vectors, refreshed every 3 s |
| `live_health.png` | inliers, coverage, residual against the pixel sigma, step time, over the run |
| `index.html` | every frame: status, reason, the numbers above, its image and the map change it caused |
| `frames.jsonl`, `updates.jsonl` | the same records as text, per frame and per revision |
| `map_updates.mp4`, `map_growth.mp4` | every revision before/after; the surface growing |
| `FRAMES.md`, `REPORT.md` | the run in words (`sightline report DIR`) |

`sightline inspect DIR` prints it as one page: progress and cost, status breakdown, quantiles of
every column, why tracks end, the keyframe-trigger histogram, a quarter-by-quarter trend, map
growth per revision, and the frames that tripped a flag.

`sightline live-view DIR --video VIDEO --camera CAMERA` (a run made with `--dump`) writes a video
of the estimator at work: every n-th frame with each landmark's prior, measurement and
posterior, beside the map as it was published and as it ended.

Two questions to ask of any number here: is it a measurement or a proxy - the map's agreement
with itself cannot see a map that is globally wrong (`sightline score` compares it with an
independent COLMAP reconstruction, `sightline passes` the run's parts with each other); and
does it include what the eye sees - a figure that leaves out segment joins can read fine on a
run whose joins are jumps.
