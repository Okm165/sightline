"""Tracking as Bayesian estimation over descriptor measurements.

One kind of measurement: a SIFT keypoint, a pixel position with a descriptor.  A keypoint is
located in each image on its own, so its error does not grow with the length of its track
(house video, the same frames: SIFT matches fit two-view geometry to 0.4 px at any gap; the
Lucas-Kanade tracks this module replaces sat at 1.0 px after 18 frames and 3.0 px after 56,
p90 14 px, under a noise model of 1.1-1.4 px), and the descriptor finds a landmark again
after any gap, so following a landmark, re-finding it after a blur and relocalising after a
loss are the same operation.

For every frame:

* **prior** - the constant-velocity prediction from the last two posed frames, a Gaussian
  whose width is the model's own measured one-step miss;
* **association** - the frame's descriptors against those of the window's keyframes (the
  local map the window adjustment maintains);
* **posterior** - the maximum a posteriori pose: the reprojection of the associated
  landmarks (weighted by each landmark's covariance) together with the prior
  (:func:`sightline.pnp.pnp_pose`), accepted when it is as precise as the map.

A keyframe adds what the frame newly measures: its keypoints join existing tracks (verified
against the epipolar geometry of the two posed views) or start new ones, tracks with enough
views become landmarks with a covariance, and the window bundle adjustment re-estimates the
newest keyframes and their landmarks jointly - the posterior of the local map.  The offline
stages (loop links, pose graph, the sweep) then estimate everything given all of the video.

Without a pose for ``tracking.reinit_after_s`` the map is lost and a new segment is
initialised from two views; until it is, every frame is still matched against the old
window, so the camera re-enters the old map whenever it sees it again.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt
from scipy.spatial import cKDTree

from . import pnp, twoview
from .camera import Camera
from .config import Settings
from .epipolar import sampson_distance_px
from .map import Map
from .motion import flow_statistics, predict_constant_velocity, relative_motion
from .noise import CHI2_2DOF, RAYLEIGH_MEDIAN, epipolar_gate
from .rigid import Rigid, skew

FloatArray = npt.NDArray[np.float64]
IdArray = npt.NDArray[np.int64]
INIT, TRACKING, LOST = "init", "tracking", "lost"

CHI2_2DOF_MEDIAN = 2.0 * np.log(2.0)  # median of chi-square(2)
RATIO = 0.8  # Lowe's ratio test between the best and the second-best descriptor


@dataclass(frozen=True, slots=True)
class Features:
    """The keypoints of one image: pixel positions and SIFT descriptors."""

    points: npt.NDArray[np.float32]  # (n, 2)
    descriptors: npt.NDArray[np.uint8]  # (n, 128)


_SIFT: dict[int, cv2.SIFT] = {}
# Keypoints are the ``count`` strongest of the image, whatever their absolute contrast: the
# detector's usual contrast cut-off (0.04) leaves a pan over a plain wall with ~280 keypoints
# and no match to a frame 0.3 s earlier, where the wall's weak texture - equalised locally -
# gives 2000 keypoints and never fewer than 60 verified matches (house video, 25.6-28 s).
CONTRAST = 0.01
EQUALISE = True
_CLAHE = cv2.createCLAHE(3.0, (8, 8))


def extract(image: npt.NDArray[np.uint8], count: int) -> Features:
    """The ``count`` strongest SIFT keypoints of a grey image (one per position)."""
    sift = _SIFT.get(count)
    if sift is None:
        sift = _SIFT[count] = cv2.SIFT.create(nfeatures=count, contrastThreshold=CONTRAST)
    if EQUALISE:
        image = np.asarray(_CLAHE.apply(image), np.uint8)
    keypoints, descriptors = sift.detectAndCompute(image, None)
    if descriptors is None or not len(keypoints):
        return Features(np.empty((0, 2), np.float32), np.empty((0, 128), np.uint8))
    points = np.array([k.pt for k in keypoints], np.float32).reshape(-1, 2)
    # SIFT reports a keypoint once per dominant orientation: one measurement per position.
    _, first = np.unique(np.round(points * 4).astype(np.int64), axis=0, return_index=True)
    first.sort()
    return Features(points[first], np.asarray(descriptors[first], np.uint8))


_MATCHER = cv2.BFMatcher(cv2.NORM_L2)
_DEVICE: Any = None  # a torch device for the nearest-neighbour search, or None (OpenCV)


def use_device(device: Any) -> None:
    """Search descriptors on this torch device (a GPU: 2 ms for 2000 x 12000 against 35-60 ms
    for OpenCV's brute force on the CPU); None searches with OpenCV."""
    global _DEVICE
    _DEVICE = device


def _nearest_two(query: npt.NDArray[np.uint8], train: npt.NDArray[np.uint8]) -> FloatArray:
    """Rows ``(query, nearest, distance, second distance)`` of an exhaustive L2 search."""
    if _DEVICE is not None:
        import torch

        with torch.no_grad():
            q = torch.from_numpy(np.ascontiguousarray(query, np.float32)).to(_DEVICE)
            t = torch.from_numpy(np.ascontiguousarray(train, np.float32)).to(_DEVICE)
            nearest = torch.cdist(q, t).topk(2, dim=1, largest=False)
            distance, index = nearest.values.cpu().numpy(), nearest.indices.cpu().numpy()
        return np.column_stack(
            (np.arange(len(query)), index[:, 0], distance[:, 0], distance[:, 1])
        ).astype(np.float64)
    found = _MATCHER.knnMatch(query.astype(np.float32), train.astype(np.float32), k=2)
    return np.array(
        [(a.queryIdx, a.trainIdx, a.distance, b.distance) for a, b in found], np.float64
    ).reshape(-1, 4)


def match(
    query: npt.NDArray[np.uint8], train: npt.NDArray[np.uint8]
) -> tuple[IdArray, IdArray, FloatArray]:
    """Indices ``(query, train)`` of descriptors that pass the ratio test, one per train, and
    their descriptor distances."""
    nothing = (np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0))
    if len(query) < 2 or len(train) < 2:
        return nothing
    found = _nearest_two(query, train)
    rows = found[found[:, 2] < RATIO * found[:, 3], :3]
    if not len(rows):
        return nothing
    rows = rows[np.argsort(rows[:, 2], kind="stable")]
    _, first = np.unique(rows[:, 1], return_index=True)  # the closest query of each train
    rows = rows[np.sort(first)]
    return rows[:, 0].astype(np.int64), rows[:, 1].astype(np.int64), rows[:, 2]


@dataclass(frozen=True, slots=True)
class FrameResult:
    """What one frame did: the prior it was predicted at and the posterior it was measured at."""

    frame_id: int
    timestamp: float
    status: str
    reason: str
    pose: Rigid | None  # the posterior ``T_CL`` (None: no pose)
    keyframe: bool
    segment: int
    prior: Rigid | None = None  # the prediction before the frame was seen
    metrics: dict[str, float] = field(default_factory=dict)


class Motion:
    """Constant-velocity prediction whose Gaussian width is its own measured one-step miss."""

    def __init__(self) -> None:
        self.older: tuple[int, Rigid] | None = None
        self.newer: tuple[int, Rigid] | None = None
        self.miss: deque[float] = deque(maxlen=64)  # centre miss per frame, map units
        self.turn: deque[float] = deque(maxlen=64)  # rotation miss per frame, degrees

    def prior(self, frame_id: int, depth: float, noise: float) -> pnp.PosePrior | None:
        """The prediction for ``frame_id``; ``noise`` [rad] floors both sigmas at a pixel."""
        if self.older is None or self.newer is None or self.newer[0] <= self.older[0]:
            return None
        gap = float(frame_id - self.newer[0])
        ahead = gap / float(self.newer[0] - self.older[0])
        pose = predict_constant_velocity(self.older[1], self.newer[1], frame_id, ahead)
        # The width is the misses' spread (per axis: their RMS over the three axes), not a
        # typical miss: a median/chi-3 sigma (0.03 deg) was 20-70 times smaller than the
        # misses of an accelerating turn (apartment video, 252 s: 0.7-2.2 deg), pinned the rotation
        # of a bearings-only frame to the extrapolation, refused the bearings, and lost the map.
        centre = float(np.sqrt(np.mean(np.square(self.miss)) / 3.0)) if self.miss else 0.0
        turn = float(np.sqrt(np.mean(np.square(self.turn)) / 3.0)) if self.turn else 0.0
        return pnp.PosePrior(
            pose,
            float(np.radians(max(turn, np.degrees(noise))) * np.sqrt(gap)),
            float(max(centre, noise * depth) * gap),
        )

    def measured(self, frame_id: int, pose: Rigid, prior: pnp.PosePrior | None) -> None:
        if prior is not None and self.newer is not None:
            gap = max(float(frame_id - self.newer[0]), 1.0)
            shift, turn = relative_motion(prior.pose, pose)
            self.miss.append(shift / gap)
            self.turn.append(turn / np.sqrt(gap))
        self.older, self.newer = self.newer, (frame_id, pose)

    def follow(self, the_map: Map) -> None:
        """The map was re-estimated under the two frames: they take their poses in it."""
        if self.older is not None:
            self.older = (self.older[0], the_map.current_pose(self.older[0]) or self.older[1])
        if self.newer is not None:
            self.newer = (self.newer[0], the_map.current_pose(self.newer[0]) or self.newer[1])

    def reset(self) -> None:
        self.older = self.newer = None


class Tracker:
    """The per-frame estimator: ``step`` takes a frame's features and returns its result.

    ``depth`` is the depth model (:class:`sightline.depth.DepthModel`), or None: with it
    every keyframe's keypoints carry a measured depth, the map's measurement of scale.
    """

    def __init__(self, settings: Settings, camera: Camera, depth: Any = None) -> None:
        self.settings = settings
        self.camera = camera
        self.map = Map()
        self.depth_model = depth
        if depth is not None:
            front = settings.frontend
            self.map.depth_sigma = (front.depth_point_sigma, front.depth_image_sigma)
        self.image: npt.NDArray[np.uint8] | None = None  # the frame being measured
        # The last frame with a pose (posed in the map, or chained while lost): its features,
        # pose, image and the model's log depths of its keypoints (None: not yet computed).
        self.chain: tuple[Features, Rigid, Any, npt.NDArray[np.float32] | None] | None = None
        self.chained: dict[int, Rigid] = {}  # poses of the frames chained since the loss
        self.motion = Motion()
        self.sigma_px = settings.tracking.pixel_sigma_px
        self.descriptors: dict[int, npt.NDArray[np.uint8]] = {}  # keyframe index -> its ids' rows
        self.next_id = 0
        self.depth = float("nan")  # median depth of the last pose's inliers
        self.lost_since: float | None = None
        # Two-view initialisation: the reference frame, its features and its image.
        self.reference: tuple[int, float, Features, npt.NDArray[np.uint8] | None] | None = None
        self.support = 0  # pose inliers of the first frame after the newest keyframe
        self.scene = (1.0, 1.0)  # inverse depth of the window's landmarks: median, sigma
        self.recent: tuple[IdArray, npt.NDArray[np.uint8]] | None = None  # last frame's tracks
        self.why = ""  # why the last frame has no pose
        self._covariance: FloatArray | None = None  # the last posterior's (6x6)
        self.bound = float("inf")  # descriptor distance of a match the pose explained (p90)
        self._local: tuple[IdArray, npt.NDArray[np.uint8], IdArray, FloatArray] | None = None

    # ------------------------------------------------------------------ the local map
    def _window(self) -> tuple[IdArray, npt.NDArray[np.uint8], IdArray, FloatArray]:
        """Ids, descriptors, keyframe index and pixel of the window's keypoints (newest view)."""
        if self._local is None:
            kfs = self.map.segment_keyframes()[-self.settings.mapping.ba_window :]
            ids = np.concatenate([kf.ids for kf in reversed(kfs)])
            _, first = np.unique(ids, return_index=True)  # the newest keyframe's row of each id
            self._local = (
                ids[first],
                np.concatenate([self.descriptors[kf.index] for kf in reversed(kfs)])[first],
                np.concatenate([np.full(kf.ids.size, kf.index) for kf in reversed(kfs)])[first],
                np.concatenate([kf.pixels for kf in reversed(kfs)])[first].astype(np.float64),
            )
        return self._local

    def _search(
        self,
        features: Features,
        pose: Rigid,
        ids: IdArray,
        descriptors: npt.NDArray[np.uint8],
        at: IdArray,
        to: IdArray,
    ) -> tuple[IdArray, IdArray]:
        """Matches for the window's unmatched landmarks, each looked for around its projection.

        The search radius is the 99 % bound of where the landmark can appear: the pixel
        noise and the landmark's own covariance in the image.  Within it the nearest
        descriptor is taken when it is as near as the matches the pose already explains
        (their 90th percentile) and passes the ratio test against the others in the radius.
        """
        cam, landmarks = self.camera, self.map.landmarks
        rows = landmarks.rows(ids, self.map.segment)
        open_window = rows >= 0
        open_window[to] = False
        free = np.ones(len(features.points), bool)
        free[at] = False
        window, frame = np.flatnonzero(open_window), np.flatnonzero(free)
        nothing = (np.empty(0, np.int64), np.empty(0, np.int64))
        if not window.size or not frame.size:
            return nothing
        local = pose.apply(landmarks.means[rows[window]])
        projected, front = cam.project_safe(local)
        inside = (
            front
            & (projected[:, 0] >= 0)
            & (projected[:, 0] < cam.width)
            & (projected[:, 1] >= 0)
            & (projected[:, 1] < cam.height)
        )
        window, projected, depth = window[inside], projected[inside], local[inside, 2]
        if not window.size:
            return nothing
        spread = np.sqrt(np.linalg.eigvalsh(landmarks.covariances[rows[window]])[:, -1].clip(0))
        radius = np.sqrt(CHI2_2DOF * (self.sigma_px**2 + (cam.fx * spread / depth) ** 2))
        tree = cKDTree(features.points[frame])
        hits = tree.query_ball_point(projected, radius)
        counts = np.fromiter((len(h) for h in hits), np.int64, len(hits))
        if not counts.sum():
            return nothing
        owner = np.repeat(np.arange(window.size), counts)
        target = np.fromiter((k for h in hits for k in h), np.int64, int(counts.sum()))
        difference = descriptors[window[owner]].astype(np.float32) - features.descriptors[
            frame[target]
        ].astype(np.float32)
        distance = np.linalg.norm(difference, axis=1)
        order = np.lexsort((distance, owner))
        owner, target, distance = owner[order], target[order], distance[order]
        first = np.flatnonzero(np.r_[True, owner[1:] != owner[:-1]])
        second = np.full(first.size, np.inf)
        shared = (first + 1 < owner.size) & (
            owner[np.minimum(first + 1, owner.size - 1)] == owner[first]
        )
        second[shared] = distance[first[shared] + 1]
        keep = (distance[first] <= self.bound) & (distance[first] < RATIO * second)
        chosen_window, chosen_frame, chosen_distance = (
            window[owner[first[keep]]],
            frame[target[first[keep]]],
            distance[first[keep]],
        )
        # One landmark per keypoint: the nearest descriptor.
        order = np.argsort(chosen_distance, kind="stable")
        _, unique = np.unique(chosen_frame[order], return_index=True)
        pick = order[unique]
        return chosen_frame[pick], chosen_window[pick]

    def _bearings(self, keyframes: IdArray, pixels: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Positions and covariances of keypoints with no depth, along their keyframes' rays.

        The depth is the scene's: the inverse depths of the window's landmarks in their own
        keyframes give its centre and spread (median and robust sigma, infinity never more
        than one sigma away).  Across the ray the point is known to the pixel noise.
        """
        cam = self.camera
        rho, spread = self.scene
        depth = 1.0 / rho
        poses = [self.map.keyframes[k].pose for k in keyframes]
        rotation = np.stack([p.R for p in poses])
        centre = np.stack([p.origin_in_target() for p in poses])
        ray = np.einsum("nji,nj->ni", rotation, cam.rays(pixels))  # per unit optical depth
        along = (spread * depth * depth) ** 2 * np.einsum("ni,nj->nij", ray, ray)
        across = (self.sigma_px * depth / cam.fx) ** 2 * np.eye(3)[None]
        return centre + depth * ray, along + across

    def _scene(self) -> None:
        """The window's inverse-depth distribution (median, robust sigma)."""
        inverse = []
        landmarks = self.map.landmarks
        for kf in self.map.segment_keyframes()[-self.settings.mapping.ba_window :]:
            rows = landmarks.rows(kf.ids, kf.segment)
            z = (landmarks.means[rows[rows >= 0]] @ kf.pose.R.T + kf.pose.t)[:, 2]
            inverse.append(1.0 / z[z > 0])
        rho = np.concatenate(inverse) if inverse else np.empty(0)
        if rho.size >= 20:
            centre = float(np.median(rho))
            # A point never measured may lie anywhere beyond the near scene: the spread is
            # the landmarks' own, and never so narrow that infinity (zero inverse depth)
            # is more than one sigma away.  (With the landmarks of one wall the spread alone
            # is ~0, and every bearing became a point on that wall, refused by the pose.)
            spread = 1.4826 * float(np.median(np.abs(rho - centre)))
            self.scene = (centre, max(spread, centre))

    def _depths(
        self, features: Features, image: npt.NDArray[np.uint8] | None = None
    ) -> npt.NDArray[np.float32]:
        """The depth model's log depth of each keypoint (NaN: none); of the frame in hand
        unless another ``image`` is given."""
        image = self.image if image is None else image
        if self.depth_model is None or image is None:
            return np.full(len(features.points), np.nan, np.float32)
        return np.asarray(self.depth_model(image, features.points), np.float32)

    def _chain(self, frame_id: int, features: Features, m: dict[str, float]) -> None:
        """While lost: the frame's pose from the last frame that has one.

        The frames of a loss are blurred pans, too unlike the map's keyframes to be found in
        it, but each still shares 30-100 verified matches with the frame before.  Those
        keypoints of the previous frame are points at the depth model's depth (its noise
        along the ray, the pixel noise across), and the frame's pose is their posterior with
        the motion prior.  The camera turns 44-125 deg in the losses of the house and apartment
        videos; a rotation-only chain is no substitute - indoors, translation moves the image as
        much as the turn (5-51 deg off the tracker over 2 s of sharp video).

        A blurred frame locates its keypoints several pixels off, so its noise is estimated
        with its pose (the squared Mahalanobis distances' median over chi-square(2)'s), up
        to what blur can do: a keypoint smeared over the ``L`` pixels it moved since the
        previous frame is off by at most ``L / sqrt(12)``.  The chain makes no keyframe and
        no landmark, so this noise stays the frame's.
        """
        if self.depth_model is None or self.chain is None or self.image is None:
            return
        before, pose, image, depth = self.chain
        if depth is None:
            depth = self._depths(before, image)
            self.chain = (before, pose, image, depth)
        at, to, _ = match(features.descriptors, before.descriptors)
        known = np.isfinite(depth[to])
        at, to = at[known], to[known]
        m["chain_matches"] = float(at.size)
        ts, cam = self.settings.tracking, self.camera
        if at.size < ts.min_inliers or self.map.depth_sigma is None:
            return
        within, between = self.map.depth_sigma
        z = np.exp(depth[to].astype(np.float64))
        ray = cam.rays(before.points[to].astype(np.float64)) @ pose.R  # per unit depth, map
        centre = pose.origin_in_target()
        along = (z * float(np.hypot(within, between))) ** 2
        across = (self.sigma_px * z / cam.fx) ** 2
        covariances = along[:, None, None] * np.einsum("ni,nj->nij", ray, ray) + across[
            :, None, None
        ] * np.eye(3)
        prior = self.motion.prior(frame_id, float(np.median(z)), self.sigma_px / cam.fx)
        local_prior = (
            None
            if prior is None
            else pnp.PosePrior(_shift(prior.pose, centre), prior.rotation_sigma, prior.centre_sigma)
        )
        pixels = features.points[at].astype(np.float64)

        def at_noise(sigma: float) -> pnp.PoseProposal:
            return pnp.pnp_pose(
                z[:, None] * ray,  # about the previous camera's centre
                covariances,
                pixels,
                cam,
                frame_id,
                sigma,
                min_inliers=ts.min_inliers,
                pose_sigma_factor=float("inf"),
                max_relative_sigma=float("inf"),
                prior=local_prior,
            )

        found = at_noise(self.sigma_px)
        if found.mahalanobis2 is not None and found.mahalanobis2.size:
            moved = float(np.median(np.linalg.norm(pixels - before.points[to], axis=1)))
            limit = self.sigma_px**2 + moved**2 / 12.0
            fitted = self.sigma_px**2 * float(np.median(found.mahalanobis2)) / CHI2_2DOF_MEDIAN
            variance = min(max(fitted, self.sigma_px**2), limit)
            if variance > 1.21 * self.sigma_px**2:
                found = at_noise(float(np.sqrt(variance)))
            m["chain_noise_px"] = float(np.sqrt(variance))
        if not found.accepted or found.pose is None or found.inliers is None:
            return
        posed = _shift(found.pose, -centre)
        m["chain_inliers"] = float(np.count_nonzero(found.inliers))
        self.chain, self.chained[frame_id] = (features, posed, self.image, None), posed
        self.motion.measured(frame_id, posed, prior)

    def _fresh(self, count: int) -> IdArray:
        ids = np.arange(self.next_id, self.next_id + count, dtype=np.int64)
        self.next_id += count
        return ids

    # ------------------------------------------------------------------ one frame
    def step(
        self,
        frame_id: int,
        timestamp: float,
        features: Features,
        image: npt.NDArray[np.uint8] | None = None,
    ) -> FrameResult:
        m: dict[str, float] = {"detected": float(len(features.points))}
        self.image = image
        in_map = bool(self.map.keyframes) and self.map.keyframes[-1].segment == self.map.segment
        if in_map:
            result = self._measure(frame_id, timestamp, features, m)
            if result is not None:
                self.lost_since, self.reference = None, None
                if result.pose is not None:
                    self.chain, self.chained = (features, result.pose, image, None), {}
                return result
            self._chain(frame_id, features, m)
            if self.lost_since is None:
                self.lost_since = timestamp
            m["lost_s"] = timestamp - self.lost_since
            if timestamp - self.lost_since < self.settings.tracking.reinit_after_s:
                return FrameResult(
                    frame_id, timestamp, LOST, self.why, None, False, self.map.segment, metrics=m
                )
        return self._initialise(frame_id, timestamp, features, m, bridge=in_map)

    def _measure(
        self, frame_id: int, timestamp: float, features: Features, m: dict[str, float]
    ) -> FrameResult | None:
        """The frame's posterior pose in the current map, or None when it has none."""
        ts, cam = self.settings.tracking, self.camera
        ids, descriptors, source, source_px = self._window()
        if self.recent is not None:
            # A keypoint looks most like itself in the last frame it was seen in: the
            # descriptor each track is matched by is its newest, the geometry its keyframe's.
            seen, newest_descriptor = self.recent
            descriptors = descriptors.copy()
            descriptors[np.searchsorted(ids, seen)] = newest_descriptor
        at, to, distance = match(features.descriptors, descriptors)
        landmarks = self.map.landmarks
        newest = self.map.keyframes[-1]
        origin = newest.pose.origin_in_target()
        noise = self.sigma_px / cam.fx
        # The prior holds through frames without a pose: its width grows with the gap since
        # the last posed frame, which is what not having measured those frames means.
        prior = self.motion.prior(frame_id, self.depth, noise)
        local_prior = (
            None
            if prior is None
            else pnp.PosePrior(_shift(prior.pose, origin), prior.rotation_sigma, prior.centre_sigma)
        )

        def solve() -> tuple[pnp.PoseProposal, FloatArray, npt.NDArray[np.bool_]]:
            """The posterior pose of the matches ``(at, to)``: the proposal, the points it
            was measured on and which of them are landmarks."""
            # Every match is a measurement of the pose.  A landmark's is its position with
            # its covariance.  A keypoint the map has no depth for is a bearing: the point
            # lies on the keyframe's ray at a depth only the scene's own distribution says
            # anything about, so its covariance is that distribution along the ray.  Seen
            # from the keyframe's centre this pins the rotation fully; with a baseline it
            # constrains the pose across the epipolar line and leaves the translation to
            # the landmarks.
            rows = landmarks.rows(ids[to], self.map.segment)
            mapped = rows >= 0
            means = np.empty((at.size, 3))
            covariances = np.empty((at.size, 3, 3))
            means[mapped] = landmarks.means[rows[mapped]]
            covariances[mapped] = landmarks.covariances[rows[mapped]]
            loose = np.flatnonzero(~mapped)
            if loose.size:
                means[loose], covariances[loose] = self._bearings(
                    source[to][loose], source_px[to][loose]
                )

            found = pnp.pnp_pose(
                means - origin,
                covariances,
                features.points[at].astype(np.float64),
                cam,
                frame_id,
                self.sigma_px,
                min_inliers=ts.min_inliers,
                # No precision gate: a posterior is the prior where the image says little,
                # and its covariance says so to everything that uses it.
                pose_sigma_factor=float("inf"),
                max_relative_sigma=float("inf"),
                prior=local_prior,
            )
            return found, means, mapped

        proposal, means, mapped = solve()
        m["matched"], m["associations"] = float(at.size), float(np.count_nonzero(mapped))
        # With a pose - this one, else the prior's - each landmark the ratio test left out
        # is looked for where it must appear.  (The ratio test asks a descriptor to be unique
        # in the whole window: on plain walls and repeated tiles few are.)
        guess = (
            proposal.pose if proposal.pose is not None and proposal.inliers is not None else None
        )
        if (
            guess is not None
            and proposal.inliers is not None
            and np.count_nonzero(proposal.inliers) >= 20
        ):
            self.bound = float(np.percentile(distance[proposal.inliers], 90))
        elif local_prior is not None:
            guess = local_prior.pose
        if guess is not None and np.isfinite(self.bound):
            more_at, more_to = self._search(
                features, _shift(guess, -origin), ids, descriptors, at, to
            )
            m["searched"] = float(more_at.size)
            if more_at.size:
                at, to = np.concatenate([at, more_at]), np.concatenate([to, more_to])
                proposal, means, mapped = solve()
        pixels = features.points[at].astype(np.float64)
        if proposal.pose is None or proposal.inliers is None or not proposal.accepted:
            self.why = proposal.reason
            return None
        explained = proposal.inliers
        inlier = explained & mapped
        pose = _shift(proposal.pose, -origin)
        depth = (means[inlier] @ pose.R.T + pose.t)[:, 2]
        if depth.size:
            self.depth = float(np.median(depth))
        d2 = proposal.mahalanobis2
        assert d2 is not None and proposal.information is not None
        m.update(
            inliers=float(np.count_nonzero(inlier)),
            inlier_ratio=float(np.mean(explained)),
            bearings=float(np.count_nonzero(explained & ~mapped)),
            residual_px=proposal.median_residual_px,
            mahalanobis=proposal.median_mahalanobis,
            # How far the residuals exceed the noise model: 1 when it holds.
            noise_scale=float(np.median(d2)) / CHI2_2DOF_MEDIAN,
            centre_sigma_rel=proposal.translation_sigma / max(self.depth, 1e-12),
            prior_share=proposal.prior_share,
            depth=self.depth,
        )
        if prior is not None:
            shift, turn = relative_motion(prior.pose, pose)
            m["innovation_shift"], m["innovation_turn_deg"] = shift / max(self.depth, 1e-12), turn
        # The pose's image information, in (rotation, camera centre): what the smoother uses.
        a_inv = np.linalg.inv(pnp.centre_jacobian(proposal.pose.R, proposal.pose.t))
        information = a_inv.T @ proposal.information @ a_inv
        # The posterior's covariance (image and prior) in the map's keyframe perturbation
        # ``X_C -> exp(phi) X_C + dt``: with ``t <- t + tau`` in the fit, ``dt = tau + [t]x phi``.
        posterior = proposal.information + (
            0.0
            if local_prior is None
            else local_prior.information(proposal.pose.R, proposal.pose.t)
        )
        to_map = np.eye(6)
        to_map[3:, :3] = skew(proposal.pose.t)
        try:
            back = np.linalg.inv(to_map)
            self._covariance = np.linalg.inv(back.T @ posterior @ back)
        except np.linalg.LinAlgError:
            self._covariance = None
        # Keyframe: the frame measures the scene from a new place (translation since the
        # newest keyframe, the views that make depth), shows a different part of it, or the
        # window's landmarks are running out under it.
        seen = inlier & (source[to] == newest.index)
        total, translational = flow_statistics(
            cam, source_px[to][seen], pixels[seen], pose.R @ newest.pose.R.T
        )
        diagonal = float(np.hypot(cam.width, cam.height))
        ks = self.settings.keyframes
        count = int(np.count_nonzero(inlier))
        if self.support == 0:
            self.support = count
        m["kf_flow"], m["kf_support"] = translational / diagonal, count / max(self.support, 1)
        # (Not gated on the landmarks measuring the translation: a keyframe is needed exactly
        # when they run out, and such a gate refused it there - drone video, 7.4 s: support 0.34,
        # 11 landmarks, no keyframe, lost.  Its pose's uncertainty enters the triangulation.)
        need = (
            translational >= ks.translation_flow * diagonal
            or total >= ks.total_flow * diagonal
            or count < ks.min_support * self.support
        )
        self.motion.measured(frame_id, pose, prior)
        self.recent = (ids[to[explained]], features.descriptors[at[explained]])
        if not need:
            self.map.record(frame_id, pose, information)
            return FrameResult(
                frame_id,
                timestamp,
                TRACKING,
                "tracked",
                pose,
                False,
                self.map.segment,
                None if prior is None else prior.pose,
                m,
            )
        # The keypoints the posterior explains join their tracks: a landmark's, or an
        # unmapped track's that gains a view here.  The others are linked to the newest
        # keyframe's keypoints where its image alone has one match for them (the ratio test
        # against one image) on the epipolar line of the two posed views; only what is left
        # starts a track of its own.  Without the link one point was a new track at every
        # keyframe, the window held it under several ids, and the window-wide ratio test then
        # refused it everywhere: through a turn the matches fell 338 -> 60 of 1700 keypoints
        # in a second and the map was lost in full view (house video, 60 s).
        new_ids = self._fresh(len(features.points))
        new_ids[at[explained]] = ids[to[explained]]
        taken = set(ids[to[explained]].tolist())
        open_ = np.ones(len(features.points), bool)
        open_[at[explained]] = False
        candidates = np.flatnonzero(open_)
        q, t, _d = match(features.descriptors[candidates], self.descriptors[newest.index])
        if q.size:
            distance_px = np.abs(
                sampson_distance_px(
                    cam,
                    newest.pixels[t].astype(np.float64),
                    features.points[candidates[q]].astype(np.float64),
                    np.repeat(_matrix(newest.pose)[None], q.size, axis=0),
                    np.repeat(_matrix(pose)[None], q.size, axis=0),
                )
            )
            link = (distance_px <= epipolar_gate(self.sigma_px)) & ~np.isin(
                newest.ids[t], list(taken)
            )
            new_ids[candidates[q[link]]] = newest.ids[t[link]]
            m["linked"] = float(np.count_nonzero(link))
        m["joined"] = float(np.count_nonzero(explained & ~mapped))
        adjusted = self._keyframe(frame_id, pose, new_ids, features, m, self._covariance)
        return FrameResult(
            frame_id,
            timestamp,
            TRACKING,
            "keyframe",
            adjusted,
            True,
            self.map.segment,
            None if prior is None else prior.pose,
            m,
        )

    # ------------------------------------------------------------------ keyframes
    def _keyframe(
        self,
        frame_id: int,
        pose: Rigid,
        ids: IdArray,
        features: Features,
        m: dict[str, float],
        covariance: FloatArray | None = None,
    ) -> Rigid:
        """Add the keyframe, triangulate what it completes and adjust the window."""
        ms, cam = self.settings.mapping, self.camera
        order = np.argsort(ids)
        keyframe = self.map.add_keyframe(
            frame_id, pose, ids[order], features.points[order], self._depths(features)[order]
        )
        self.descriptors[keyframe.index] = features.descriptors[order]
        keyframe.covariance = covariance
        unmapped = keyframe.ids[self.map.landmarks.rows(keyframe.ids, keyframe.segment) < 0]
        created, parallax = self.map.triangulate(
            unmapped,
            ms.ba_window + ms.ba_fixed,
            cam,
            self.sigma_px,
            ms.min_landmark_views,
            ms.insert_relative_sigma,
        )
        m["new_landmarks"], m["new_parallax_deg"] = float(created), parallax
        report = self.map.adjust(cam, self.sigma_px, ms.ba_window, ms.ba_fixed, ms.ba_iterations)
        if report is not None:
            m.update(
                ba_accepted=float(report.accepted),
                ba_rms_px=report.rms_px,
                ba_median_px=report.median_px,
                ba_outliers=float(report.outliers),
                ba_observations=float(report.observations),
                ba_points=float(report.points),
                ba_shift=report.newest_shift,
                ba_converged=float(report.converged),
            )
            n, p = 2.0 * report.observations, 6.0 * report.free + 3.0 * report.points
            if report.accepted and np.isfinite(report.median_px) and n > p:
                # The observation noise the map actually has: the adjustment's converged
                # residuals, corrected for the parameters fitted to them.
                measured = report.median_px / RAYLEIGH_MEDIAN * float(np.sqrt(n / (n - p)))
                self.sigma_px = float(0.7 * self.sigma_px + 0.3 * measured)
        # The frames the motion model holds hang on keyframes the adjustment moved: the next
        # prediction is made in the map as it now stands.
        self.map.record(frame_id, keyframe.pose)
        self.motion.follow(self.map)
        self._local, self.support, self.recent = None, 0, None
        self._scene()
        m["sigma_px"], m["scene_depth"] = self.sigma_px, 1.0 / self.scene[0]
        return keyframe.pose

    # ------------------------------------------------------------------ initialisation
    def _initialise(
        self,
        frame_id: int,
        timestamp: float,
        features: Features,
        m: dict[str, float],
        *,
        bridge: bool,
    ) -> FrameResult:
        """A new map from two views of the same keypoints with a baseline between them."""
        ts, ms, cam = self.settings.tracking, self.settings.mapping, self.camera
        status = LOST if bridge else INIT

        def waiting(reason: str) -> FrameResult:
            return FrameResult(
                frame_id, timestamp, status, reason, None, False, self.map.segment, metrics=m
            )

        if self.reference is None:
            self.reference = (frame_id, timestamp, features, self.image)
            return waiting("initialisation reference")
        ref_frame, _ref_time, ref, ref_image = self.reference
        at, to, _distance = match(features.descriptors, ref.descriptors)
        m["init_matches"] = float(at.size)
        if at.size < ts.init_min_tracks:
            self.reference = (frame_id, timestamp, features, self.image)
            return waiting("initialisation: reference lost")
        proposal = twoview.bootstrap_two_view(
            ref.points[to].astype(np.float64),
            features.points[at].astype(np.float64),
            cam,
            ref_frame,
            frame_id,
            ts,
            self.sigma_px,
            ms.max_relative_sigma,
        )
        m["init_inliers"], m["init_parallax_deg"] = (
            float(proposal.essential_inliers),
            proposal.parallax_deg,
        )
        if (
            not proposal.accepted
            or proposal.points is None
            or proposal.pose_a is None
            or proposal.pose_b is None
        ):
            return waiting(f"initialisation: {proposal.reason}")
        points = proposal.points
        keep = np.flatnonzero(points.valid & points.inlier_obs.reshape(-1, 2).all(axis=1))
        pose_a, pose_b = proposal.pose_a, proposal.pose_b
        means, covariances = points.means[keep], points.covariances[keep]
        scene = float(proposal.median_depth)
        # Two views give a map in a unit of their own (the baseline).  The depth model's
        # unit is the same in every image, so the map is put in it: every map of the run
        # then has one unit, and nothing about its scale is guessed.
        depth_a, depth_b = self._depths(ref, ref_image), self._depths(features)
        seen = (means @ pose_a.R.T + pose_a.t)[:, 2]
        measured = depth_a[to[keep]].astype(np.float64)
        known = np.isfinite(measured) & (seen > 0)
        unit = float("nan")
        if np.count_nonzero(known) >= 20:
            unit = float(np.exp(np.median(measured[known] - np.log(seen[known]))))
            means, covariances, scene = means * unit, covariances * unit**2, scene * unit
            pose_a = Rigid(pose_a.source, pose_a.target, pose_a.R, pose_a.t * unit)
            pose_b = Rigid(pose_b.source, pose_b.target, pose_b.R, pose_b.t * unit)
            m["init_unit"] = unit
        if bridge:
            # The new map has its own frame.  Until a link measures where it lies in the old
            # one, it is placed where the camera was last posed: a guess, and labelled as one.
            # Its scale is no guess when the depth model gave both maps their unit; without
            # the model it is the scale that makes the scene as deep as it was.
            last = self.map.keyframes[-1]
            scale = 1.0
            if not np.isfinite(unit):
                rows = self.map.landmarks.rows(last.ids, last.segment)
                z = (self.map.landmarks.means[rows[rows >= 0]] @ last.pose.R.T + last.pose.t)[:, 2]
                old = float(np.median(z[z > 0])) if np.any(z > 0) else float("nan")
                scale = old / scene if np.isfinite(old) and scene > 0 else 1.0
            # Where the frames of the loss carried the camera, when they could (``_chain``):
            # the reference frame's chained pose; else where it was last posed (a guess).
            anchor = self.chained.get(ref_frame)
            here = self.chained.get(frame_id)
            if anchor is None and here is not None:
                # The reference frame was not chained, this one was: the new map's frame (the
                # reference camera's) is this camera's chained pose taken back through the
                # two views' relative pose, ``X_ref = pose_b^-1 (here (X))``.
                rotation = pose_b.R.T @ here.R
                anchor = Rigid(here.source, ref_frame, rotation, pose_b.R.T @ (here.t - pose_b.t))
            chained = anchor is not None
            if anchor is None:
                anchor = self.motion.newer[1] if self.motion.newer is not None else last.pose
            self.map.new_segment(scale, anchor)
            if chained:
                self.map.placement_source[self.map.segment] = "chained"
            m["bridge_scale"], m["bridge_chained"] = scale, float(chained)
        ids_a, ids_b = self._fresh(len(ref.points)), self._fresh(len(features.points))
        ids_b[at[keep]] = ids_a[to[keep]]
        self.map.landmarks.insert(
            ids_a[to[keep]], means, covariances, self.map.segment, len(self.map.keyframes)
        )
        for frame, pose, ids, feats, depths in (
            (ref_frame, pose_a, ids_a, ref, depth_a),
            (frame_id, pose_b, ids_b, features, depth_b),
        ):
            order = np.argsort(ids)
            keyframe = self.map.add_keyframe(
                frame, pose, ids[order], feats.points[order], depths[order]
            )
            self.descriptors[keyframe.index] = feats.descriptors[order]
            self.map.record(frame, pose)
        self.motion.reset()
        self.motion.measured(frame_id, pose_b, None)
        self.chain, self.chained = (features, pose_b, self.image, depth_b), {}
        self.depth = scene
        self.lost_since, self.reference, self._local, self.support = None, None, None, 0
        self.recent = None
        self._scene()
        m["new_landmarks"], m["init_depth"] = float(keep.size), self.depth
        return FrameResult(
            frame_id,
            timestamp,
            TRACKING,
            "initialised",
            pose_b,
            True,
            self.map.segment,
            metrics=m,
        )


def _matrix(pose: Rigid) -> FloatArray:
    return np.column_stack((pose.R, pose.t))


def _shift(pose: Rigid, origin: FloatArray) -> Rigid:
    """``pose`` with the map origin moved to ``origin``."""
    return Rigid(pose.source, pose.target, pose.R, pose.t + pose.R @ origin)


__all__ = [
    "INIT",
    "LOST",
    "TRACKING",
    "Features",
    "FrameResult",
    "Motion",
    "Tracker",
    "extract",
    "match",
]
