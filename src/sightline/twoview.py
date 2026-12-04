"""Two-view bootstrap: structure and relative pose of two images, or the reason there is none.

Nothing here commits state; the proposal carries a ``reason`` for rejection diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import numpy.typing as npt

from .adjust import problem_from_poses, solve_window
from .camera import Camera
from .epipolar import lowest_motion, sampson_distance_px
from .frames import Config
from .motion import as_pixels, unit_bearings
from .rigid import LOCAL_FRAME_ID, Rigid, skew
from .triangulate import PointEstimates, estimate_points

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class TwoViewProposal:
    """Outcome of a two-view bootstrap attempt (``accepted`` False keeps only diagnostics)."""

    accepted: bool
    reason: str
    pose_a: Rigid | None = None
    pose_b: Rigid | None = None
    points: PointEstimates | None = None  # one landmark per correspondence
    essential_inliers: int = 0
    homography_ratio: float = float("nan")
    parallax_deg: float = float("nan")
    median_depth: float = float("nan")


def bootstrap_two_view(
    pixels_a: npt.ArrayLike,
    pixels_b: npt.ArrayLike,
    camera: Camera,
    frame_a: int,
    frame_b: int,
    config: Config,
) -> TwoViewProposal:
    """Propose ``T_AL = I`` and ``T_BL`` with ``|t| = 1`` (first baseline is one map unit).

    Rejected when: too few correspondences or essential inliers, insufficient
    rotation-compensated parallax (pure rotation), a homography explaining most
    essential inliers (planar/ambiguous translation), or too few points passing
    positive depth, reprojection and relative-uncertainty gates.
    """
    a = as_pixels(pixels_a, "pixels_a")
    b = as_pixels(pixels_b, "pixels_b")
    if a.shape != b.shape:
        raise ValueError("pixel arrays must have the same shape")
    if a.shape[0] < config.bootstrap_min_tracks:
        return TwoViewProposal(False, "too few correspondences")
    essential, mask = cv2.findEssentialMat(
        a,
        b,
        camera.K,
        method=cv2.RANSAC,
        prob=0.9999,
        threshold=config.epipolar_gate_px,
        maxIters=5000,
    )
    if essential is None or mask is None or essential.shape != (3, 3):
        return TwoViewProposal(False, "essential matrix not found")
    _, rotation, translation, _ = cv2.recoverPose(essential, a, b, camera.K, mask=mask.copy())
    # The minimal-sample model is neither a fit nor the only minimum.  The angle between a
    # bearing and its epipolar plane carries the noise of both images: sqrt(2) sigma.
    motion_r, motion_t, e_mask = lowest_motion(
        np.asarray(rotation, np.float64),
        np.asarray(translation, np.float64).reshape(3),
        unit_bearings(camera, a),
        unit_bearings(camera, b),
        float(np.sqrt(2.0) * config.epipolar_gate_px / camera.fx),
    )
    essential = skew(motion_t) @ motion_r
    # The overload without distanceThresh silently drops points beyond 50 baselines; far
    # points are legitimate here and are judged later by the relative-sigma gate.
    _, rotation, translation, pose_mask, _ = cv2.recoverPose(
        essential, a, b, camera.K, distanceThresh=1.0e7, mask=e_mask.astype(np.uint8).copy()
    )
    inliers = np.asarray(pose_mask).reshape(-1).astype(bool)
    n_inliers = int(np.count_nonzero(inliers))
    rotation_ba: FloatArray = np.asarray(rotation, np.float64)
    if n_inliers < config.bootstrap_min_inliers:
        return TwoViewProposal(
            False,
            "too few essential inliers",
            essential_inliers=n_inliers,
        )
    bearing_a = unit_bearings(camera, a[inliers]) @ rotation_ba.T
    bearing_b = unit_bearings(camera, b[inliers])
    parallax = float(
        np.median(np.degrees(np.arccos(np.clip(np.sum(bearing_a * bearing_b, axis=1), -1.0, 1.0))))
    )
    if not parallax >= config.bootstrap_min_parallax_deg:
        return TwoViewProposal(
            False,
            "insufficient parallax",
            essential_inliers=n_inliers,
            parallax_deg=parallax,
        )
    # One-way transfer error carries the noise of both images: sqrt(2) sigma per axis.
    homography, h_mask = cv2.findHomography(
        a, b, cv2.RANSAC, float(np.sqrt(2.0) * config.reprojection_gate_px)
    )
    if homography is None or h_mask is None:
        return TwoViewProposal(False, "planarity test failed to run", essential_inliers=n_inliers)
    h_ratio = float(
        np.count_nonzero(np.asarray(h_mask).reshape(-1).astype(bool) & inliers)
    ) / float(max(n_inliers, 1))
    if h_ratio > config.bootstrap_max_homography_ratio:
        return TwoViewProposal(
            False,
            "homography explains the motion",
            essential_inliers=n_inliers,
            homography_ratio=h_ratio,
            parallax_deg=parallax,
        )
    t = np.asarray(translation, np.float64).reshape(3)
    t = t / np.linalg.norm(t)
    pose_a = Rigid(source=LOCAL_FRAME_ID, target=frame_a, R=np.eye(3), t=np.zeros(3))
    pose_b = Rigid(source=LOCAL_FRAME_ID, target=frame_b, R=rotation_ba, t=t)
    n = a.shape[0]
    owner = np.repeat(np.arange(n), 2)
    pixels = np.empty((2 * n, 2))
    pixels[0::2], pixels[1::2] = a, b
    rot = np.tile(np.stack((pose_a.R, pose_b.R)), (n, 1, 1))
    trans = np.tile(np.stack((pose_a.t, pose_b.t)), (n, 1))
    points = estimate_points(camera, pixels, rot, trans, owner, n, config)
    keep = points.valid & inliers
    points = PointEstimates(
        means=points.means,
        covariances=points.covariances,
        valid=keep,
        inlier_obs=points.inlier_obs & keep[owner],
        views=points.views,
        relative_sigma=points.relative_sigma,
    )
    n_valid = int(np.count_nonzero(keep))
    if n_valid < config.bootstrap_min_inliers:
        return TwoViewProposal(
            False,
            "too few well-conditioned points",
            essential_inliers=n_inliers,
            homography_ratio=h_ratio,
            parallax_deg=parallax,
        )
    # Gold-standard two-view refinement (Hartley & Zisserman): the decomposed essential
    # matrix minimises an algebraic error, not the reprojection error.  Refine B's pose and
    # the points jointly with A fixed and |t| = 1, then re-triangulate at the refined pose so
    # the point covariances describe the poses they are used with.  These two poses are
    # fixed in every later adjustment, so their error is never corrected afterwards.
    # Every essential inlier with a point in front of both cameras enters - not only those
    # passing the landmark gate: distant, low-parallax points are poor landmarks but carry
    # most of the rotation information.
    # RANSAC's inlier set is judged against its minimal-sample model, which rejects correct
    # correspondences (8.8 % with a true residual under the gate on synthetic data); as in
    # LO-RANSAC, every correspondence is re-classified against the refined model and the
    # refinement repeated until the inlier set is stable.
    stack = np.broadcast_to(np.column_stack((pose_a.R, pose_a.t)), (n, 3, 4))
    for _ in range(3):
        finite = np.all(np.isfinite(points.means), axis=1)
        depth_b = np.where(finite, (points.means @ pose_b.R.T + pose_b.t)[:, 2], -1.0)
        use = np.flatnonzero(inliers & finite & (points.means[:, 2] > 0.0) & (depth_b > 0.0))
        solution = solve_window(
            problem_from_poses(
                [pose_a, pose_b],
                1,
                points.means[use],
                np.repeat([0, 1], use.size),
                np.tile(np.arange(use.size), 2),
                np.concatenate((a[use], b[use])),
            ),
            camera,
            config,
            unit_baseline=True,
        )
        if not solution.accepted:
            break
        pose_b = Rigid(
            source=LOCAL_FRAME_ID,
            target=frame_b,
            R=solution.rotations[1],
            t=solution.translations[1],
        )
        rot = np.tile(np.stack((pose_a.R, pose_b.R)), (n, 1, 1))
        trans = np.tile(np.stack((pose_a.t, pose_b.t)), (n, 1))
        points = estimate_points(camera, pixels, rot, trans, owner, n, config)
        sampson = sampson_distance_px(
            camera, a, b, stack, np.broadcast_to(np.column_stack((pose_b.R, pose_b.t)), (n, 3, 4))
        )
        reclassified = sampson <= config.epipolar_gate_px
        if np.array_equal(reclassified, inliers):
            break
        inliers = reclassified
    keep = points.valid & inliers
    points = PointEstimates(
        means=points.means,
        covariances=points.covariances,
        valid=keep,
        inlier_obs=points.inlier_obs & keep[owner],
        views=points.views,
        relative_sigma=points.relative_sigma,
    )
    if int(np.count_nonzero(keep)) < config.bootstrap_min_inliers:
        return TwoViewProposal(
            False,
            "too few well-conditioned points",
            essential_inliers=n_inliers,
            homography_ratio=h_ratio,
            parallax_deg=parallax,
        )
    depth = float(np.median(points.means[keep, 2]))
    return TwoViewProposal(
        True,
        "accepted",
        pose_a=pose_a,
        pose_b=pose_b,
        points=points,
        essential_inliers=n_inliers,
        homography_ratio=h_ratio,
        parallax_deg=parallax,
        median_depth=depth,
    )


__all__ = ["TwoViewProposal", "bootstrap_two_view"]
