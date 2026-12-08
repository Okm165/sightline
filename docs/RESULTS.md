# Results

Two hand-held phone videos of homes (an apartment, about four minutes; a house, about five),
1920x1080, no calibration file (the field of view self-calibrated).  There is no
ground truth; every number below is either the external check (the trajectory against the
video's own SIFT matches, computed independently of the map) or a property any real indoor
space has (one ceiling height, one unit everywhere).

## What made the space real: measuring the scale

A monocular map hands its scale from landmark to landmark through the baselines between
keyframes, and loses some at every hand-over.  Against points triangulated from the run's own
trajectory, a single-image depth model (MoGe-2, ViT-L) agrees within 3 % inside an image and
each image's scale within 5-7 % of its neighbours'.  The model's unit is the same in every
image, so its depth is a measurement of scale whose error does not accumulate.  It enters the
estimator as one more Gaussian measurement: depth rows in the window bundle adjustment, each
keyframe's scale in the pose graph, the unit of every new map after a loss.

Map units per model metre, measured along each run by comparing triangulated depth with the
model's:

| | apartment | house |
|---|---|---|
| SIFT only | 4.0 -> 7.8 | 25 -> 640 -> 45 |
| with the depth measurement | 0.95 - 1.07 | 0.85 - 1.15 |

## Full runs

| | apartment, SIFT only | apartment, depth | house, SIFT only | house, depth |
|---|---|---|---|---|
| verdict | WATCH | OK | WATCH | WATCH |
| floor-to-ceiling spread over the run | x1.63 | x1.30 | x13.9 | x1.76 |
| segments / pieces no loop link ties | 7 / 2 | 5 / 1 | 13 / 7 | 10 / 4 |
| external check, frames 0.5 s apart (p50 / p90 px) | 0.41 / 0.88 | 0.40 / 0.64 | 0.55 / 2.37 | 0.58 / 3.59 |
| the images' own floor (p50 / p90 px) | 0.44 / 0.59 | 0.44 / 0.59 | 0.47 / 0.63 | 0.48 / 0.63 |
| three-view reprojection, scale (p90 px) | 5.1 | 3.5 | 22 | 17.9 |
| revisited places, point transfer (p90 px) | 26 | 10 | 90 | 41 |

The apartment depth run includes the chaining of lost frames described below; the house
depth run predates it (a full house run with the chaining was not completed).

Apartment: one piece, the
floor plan shows a corridor with straight parallel walls, and the second pass along it lands
on the first.  House: the unit holds over the whole video, but four pieces remain that no loop
link ties together; they are placed across the losses between them, which is where its
remaining error is.

## Where tracking is lost, and why

Every loss is a fast, blurred pan: about 1600 keypoints detected, 30-90 matched, sharpness
down 5-50x, while consecutive frames still share 30-100 verified matches.  Across a loss the
camera turns 44-125 deg.  A rotation-only chain over consecutive frames cannot recover that
turn indoors (translation moves the image as much as the turn: 5-51 deg off over 2 s of sharp
video), and consecutive-frame essential matrices have no baseline.  With the depth model each
lost frame is posed against the previous frame's keypoints at the model's depth, and the new
map is placed where that chain left the camera.  On the house video, 100-160 s, 89 of 122 lost frames were
chained and the loss at 122 s was placed with a 35 deg turn (the loop-corrected map says
32.5 deg; the guess before was 9 deg).

## Tried and reverted

- Estimating each frame's noise from its own residuals (to admit blurred frames): the map's
  noise estimate ran away to zero, and with that fixed 11-50 % of frames lost their pose.
- Giving unmapped keypoints the model's depth during tracking: no gain, worse three-view error.
- Levelling segments by the image's average vertical axis: the camera pitches to look at floors
  and ceilings; only the roll is held level, and that is what the pose graph's gravity term uses.

## Open

- Pieces no loop link reaches still rest on the chained placement (house: 4 pieces).
- The map's unit is the model's, close to metres but not checked against a measured length.
- Rolling shutter is not modelled; its effect on fast pans has not been measured properly yet.
