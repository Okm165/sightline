"""Placing a lost frame against the map (ORB-SLAM relocalisation, without new geometry).

Pure functions of the map and the frame: the estimator applies a placement only once it is
credible (motion plausibility, then the frame's own PnP).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
import numpy.typing as npt
from scipy.spatial import cKDTree

from . import loop, pnp
from .camera import Camera
from .frames import Config, Frame
from .keyframes import Keyframe, KeypointCache, keypoint_points
from .landmarks import LandmarkStore
from .rigid import Rigid

FloatArray = npt.NDArray[np.float64]
IdArray = npt.NDArray[np.int64]

# ORB-SLAM's floor for tracking a monocular frame against the map (TrackLocalMap: >= 30
# inliers).  Its relocalisation asks 50, but on this map's density that refused correct
# placements: over 370 frames of a test recording the best attempt reached 36 inliers, where
# the old link method placed the same loss with 37.  A placement must still pass the motion
# plausibility gate and then the frame's own PnP, so 30 is not the only guard.
RELOCALIZATION_MIN_INLIERS = 30


@dataclass(frozen=True, slots=True)
class Placement:
    """A lost frame's pose against the map and the landmark observations that fix it."""

    pose: Rigid
    tracks: IdArray  # this frame's tracks that observe a landmark
    ids: IdArray  # the landmark each of them observes
    segment: int  # of the keyframe placed against: the gauge the pose is expressed in


def candidates(keyframes: Sequence[Keyframe], thumb: FloatArray, config: Config) -> list[Keyframe]:
    """Newest keyframes first, then the most similar older ones by thumbnail.

    After a short loss the camera still sees what the newest keyframes saw; after a
    long one it often sees a place mapped long before (on a test recording the first loss
    verified against a keyframe 500 frames older).  ``relocalize_candidates`` of them.
    """
    c = config
    recent = list(keyframes)[-c.relocalize_keyframes :][::-1]
    older = [(kf, kf.features) for kf in list(keyframes)[: -c.relocalize_keyframes]]
    if not older:
        return recent
    similarity = np.stack([f.thumbnail for _, f in older]) @ thumb
    best = np.argsort(-similarity)[: c.relocalize_candidates]
    return recent + [older[int(i)][0] for i in best]


def relocalize(
    frame: Frame,
    keyframes: Sequence[Keyframe],
    cache: KeypointCache,
    store: LandmarkStore,
    ids: IdArray,
    points: npt.NDArray[np.float32],
    camera: Camera,
    config: Config,
    diag: dict[str, float],
) -> Placement | None:
    """Place a lost frame against the map (ORB-SLAM relocalisation).

    The frame's oriented multi-scale ORB features are matched to each candidate
    keyframe's ORB keypoints that its neighbours triangulate (map points in the map's
    coordinates and unit, with covariances) and the pose is solved by covariance-aware
    PnP: no parallax, no new geometry.  With the pose, the live tracks are associated to
    the landmarks the candidate tracked by projection (:func:`associate_by_projection`),
    which the caller re-identifies only once the placement is credible; nothing changes
    the state here.  Upright single-scale BRIEF at the live tracks found 0 PnP inliers
    in six of a test recording's nine losses; this finds 231-493 where the place is mapped.
    """
    c = config
    cam = camera
    features = loop.extract_features(frame.image, c)
    shortlist = candidates(keyframes, features.thumbnail, c)
    diag["reloc_candidates"] = float(len(shortlist))
    diag["reloc_features"] = float(features.keypoints.shape[0])
    if features.descriptors.shape[0] < RELOCALIZATION_MIN_INLIERS:
        return None
    index_of = {kf.frame_id: k for k, kf in enumerate(keyframes)}
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    best = 0
    for keyframe in shortlist:
        mapped, covariances, relative = keypoint_points(
            keyframes, index_of[keyframe.frame_id], cache, cam, c
        )
        # A pose from a few dozen points needs their positions: the landmark precision.
        valid = np.flatnonzero(relative <= c.max_relative_sigma)
        if valid.size < RELOCALIZATION_MIN_INLIERS:
            continue
        pairs = matcher.knnMatch(features.descriptors, keyframe.features.descriptors[valid], k=2)
        kept = loop.ratio_matches(pairs)
        if len(kept) < RELOCALIZATION_MIN_INLIERS:
            continue
        query = np.array([m.queryIdx for m in kept], np.int64)
        train = valid[np.array([m.trainIdx for m in kept], np.int64)]
        proposal = pnp.pnp_pose(
            mapped[train], covariances[train], features.keypoints[query], cam, frame.frame_id, c
        )
        inliers = 0 if proposal.inliers is None else int(np.count_nonzero(proposal.inliers))
        best = max(best, inliers)
        diag["reloc_best_inliers"] = float(best)
        if not proposal.accepted or proposal.pose is None or inliers < RELOCALIZATION_MIN_INLIERS:
            continue
        tracks_, landmarks = associate_by_projection(
            proposal.pose, keyframe, proposal.image_sigma_px, store, ids, points, cam, c
        )
        pose = proposal.pose
        if tracks_.size >= RELOCALIZATION_MIN_INLIERS:
            # As ORB-SLAM optimises a relocalised pose on the map points it then finds
            # by projection: the map's adjusted landmarks are more precise than the
            # keypoints two neighbouring keyframes triangulate.
            rows = store.rows(landmarks)
            lookup = {int(i): k for k, i in enumerate(ids)}
            pixels = np.array([points[lookup[int(i)]] for i in tracks_], np.float64).reshape(-1, 2)
            refined = pnp.pnp_pose(
                store.means[rows],
                store.covariances[rows],
                pixels,
                cam,
                frame.frame_id,
                c,
            )
            if refined.accepted and refined.pose is not None:
                pose = refined.pose
        diag["relocalize_keyframe_age"] = float(frame.frame_id - keyframe.frame_id)
        diag["relocalize_inliers"] = float(inliers)
        diag["relocalize_associated"] = float(tracks_.size)
        return Placement(pose, tracks_, landmarks, keyframe.segment)
    return None


def associate_by_projection(
    pose: Rigid,
    keyframe: Keyframe,
    pose_sigma_px: float,
    store: LandmarkStore,
    ids: IdArray,
    points: npt.NDArray[np.float32],
    camera: Camera,
    config: Config,
) -> tuple[IdArray, IdArray]:
    """Live tracks that observe the landmarks ``keyframe`` tracked, seen from ``pose``.

    Each landmark is projected with its covariance; a live track is its match when the
    squared Mahalanobis distance under the projected landmark covariance plus the pixel
    and pose noise is within ``chi2_2dof``.  One track per landmark and one landmark
    per track, nearest first.  Returns (track ids, landmark ids).
    """
    none = np.zeros(0, np.int64)
    if ids.size == 0:
        return none, none
    rows = store.rows(keyframe.ids)
    rows = rows[rows >= 0]
    if rows.size == 0:
        return none, none
    X = store.means[rows] @ pose.R.T + pose.t
    front = X[:, 2] > 1e-9
    rows, X = rows[front], X[front]
    projected, J = camera.linearize(X, X[:, 2])
    J = J @ pose.R
    noise = config.pixel_sigma_px**2 + pose_sigma_px**2
    S = np.einsum("nij,njk,nlk->nil", J, store.covariances[rows], J) + noise * np.eye(2)
    gate = config.chi2_2dof
    radius = np.sqrt(gate * np.linalg.eigvalsh(S)[:, -1])
    tree = cKDTree(points.astype(np.float64))
    pairs: list[tuple[float, int, int]] = []
    for j, near in enumerate(tree.query_ball_point(projected, radius)):
        if not near:
            continue
        offset = points[np.asarray(near)].astype(np.float64) - projected[j]
        d2 = np.einsum("ni,ij,nj->n", offset, np.linalg.inv(S[j]), offset)
        k = int(np.argmin(d2))
        if d2[k] <= gate:
            pairs.append((float(d2[k]), int(near[k]), j))
    pairs.sort()
    used_tracks: set[int] = set()
    used_landmarks: set[int] = set()
    tracks_, landmarks = [], []
    for _, track, j in pairs:
        if track in used_tracks or j in used_landmarks:
            continue
        used_tracks.add(track)
        used_landmarks.add(j)
        tracks_.append(int(ids[track]))
        landmarks.append(int(store.ids[rows[j]]))
    return np.array(tracks_, np.int64), np.array(landmarks, np.int64)
