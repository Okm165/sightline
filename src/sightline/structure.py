"""Landmarks and keyframe poses as the keyframes' original observations determine them.

Functions of the trajectory and the landmark store alone: creating landmarks from unmapped
tracks, the window adjustment, the per-segment adjustment of the global stage, and the refit
of every landmark at the adjusted poses.  The estimator decides when each runs.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import numpy.typing as npt

from . import triangulate
from .adjust import problem_from_poses, solve_window
from .camera import Camera
from .frames import Config
from .landmarks import LandmarkStore
from .rigid import Rigid
from .trajectory import Trajectory

IdArray = npt.NDArray[np.int64]


def triangulate_new(
    trajectory: Trajectory,
    store: LandmarkStore,
    candidates: IdArray,
    segment: int,
    camera: Camera,
    config: Config,
) -> int:
    """Create landmarks from the keyframe observations of unmapped tracks.

    A track seen by N keyframes is estimated from those N views (N >= min_landmark_views,
    this keyframe included); the chi-square gate on its 2N - 3 residual degrees of
    freedom rejects tracks that slipped along an epipolar line or follow moving surfaces.

    Keyframe views only, as ORB-SLAM, PTAM and DSO do: the ordinary frames between two
    keyframes are not independent measurements of a point - a track is either aligned
    to its keyframe's template (a shared template error) or chained frame to frame (a
    random walk) - so treating ~25 of them as independent understated a new landmark's
    variance several-fold and let the depth gate admit points it should not.
    """
    if candidates.size == 0:
        return 0
    keyframe_ids = {kf.frame_id for kf in trajectory.keyframes}
    oid, px, rot, trans, _ = trajectory.observations(
        candidates, [h for h in trajectory.history if h.frame_id in keyframe_ids]
    )
    if oid.size == 0:
        return 0
    _, owner, views = np.unique(oid, return_inverse=True, return_counts=True)
    multi = views[owner] >= config.min_landmark_views
    if not np.any(multi):
        return 0
    unique, owner = np.unique(oid[multi], return_inverse=True)
    est = triangulate.estimate_points(
        camera,
        px[multi],
        rot[multi],
        trans[multi],
        owner,
        unique.size,
        config,
        min_views=config.min_landmark_views,
    )
    chosen = np.flatnonzero(est.valid)
    store.insert(
        ids=unique[chosen],
        means=est.means[chosen],
        covariances=est.covariances[chosen],
        support=est.views[chosen],
        segment=segment,
    )
    return int(chosen.size)


def adjust_window(
    trajectory: Trajectory,
    store: LandmarkStore,
    camera: Camera,
    config: Config,
    diag: dict[str, float],
) -> None:
    """Local BA: newest ``ba_window`` keyframes free, older retained ones fixed.

    The problem holds the original keyframe observations of every landmark seen
    by a free keyframe.  Retained keyframes older than the free window are fixed
    (at least two always are), which pins scale and pose with many boundary
    views (ORB-SLAM's local-BA gauge) rather than one short baseline.
    """
    problem_kfs = trajectory.window(config.observation_window)
    if len(problem_kfs) < 3:
        return
    n_fixed = max(2, len(problem_kfs) - config.ba_window)
    kf_ids = np.array([kf.frame_id for kf in problem_kfs], np.int64)  # increasing
    wanted = set(kf_ids.tolist())
    oid, px, _, _, frame = trajectory.observations(
        store.ids, [h for h in trajectory.history if h.frame_id in wanted]
    )
    touched = np.unique(oid[np.isin(frame, kf_ids[n_fixed:])])
    candidates, counts = np.unique(oid[np.isin(oid, touched)], return_counts=True)
    multi_ids = candidates[counts >= 2]
    if multi_ids.size == 0:
        return
    use = np.isin(oid, multi_ids)
    rows = store.rows(multi_ids)
    problem = problem_from_poses(
        [kf.pose for kf in problem_kfs],
        n_fixed,
        store.means[rows],
        np.searchsorted(kf_ids, frame[use]),
        np.searchsorted(multi_ids, oid[use]),
        px[use],
    )
    solution = solve_window(problem, camera, config)
    # Gauge audit: a window's scale is pinned only through landmarks shared with the
    # fixed poses.  If the free poses see (almost) none of them, the scale is a null
    # direction and LM's damping shrinks the window with an unchanged cost.  Report
    # both the share of free observations anchored by a fixed pose and the scale the
    # step actually applied, so the drift is measured instead of inferred.
    fixed_obs = np.flatnonzero(problem.obs_pose < n_fixed)
    free_obs = np.flatnonzero(problem.obs_pose >= n_fixed)
    fixed_points = np.unique(problem.obs_point[fixed_obs])
    if free_obs.size:
        anchored = np.isin(problem.obs_point[free_obs], fixed_points)
        diag["ba_free_anchored_share"] = float(np.mean(anchored))
    else:
        diag["ba_free_anchored_share"] = float("nan")
    before = problem.rotations[~problem.free]
    after = solution.rotations[problem.free]
    if np.any(~problem.free) and np.any(problem.free):
        gauge = -np.einsum("ij,i->j", before[0], problem.translations[~problem.free][0])
        radius_before = np.linalg.norm(
            -np.einsum(
                "nij,ni->nj",
                problem.rotations[problem.free],
                problem.translations[problem.free],
            )
            - gauge,
            axis=1,
        )
        radius_after = np.linalg.norm(
            -np.einsum("nij,ni->nj", after, solution.translations[problem.free]) - gauge,
            axis=1,
        )
        ok = np.isfinite(radius_before) & np.isfinite(radius_after) & (radius_before > 0)
        diag["ba_scale_ratio"] = (
            float(np.median(radius_after[ok] / radius_before[ok])) if np.any(ok) else float("nan")
        )
    diag.update(
        {
            "ba_accepted": float(solution.accepted),
            "ba_cost_ratio": solution.cost_after / solution.cost_before
            if np.isfinite(solution.cost_before) and solution.cost_before > 0
            else float("nan"),
            "ba_median_px": solution.median_residual_px,
            "ba_observations": float(np.count_nonzero(use)),
        }
    )
    if not solution.accepted:
        return
    index_of = {kf.frame_id: i for i, kf in enumerate(trajectory.keyframes)}
    for i, kf in enumerate(problem_kfs):
        if problem.free[i]:
            updated = Rigid(
                source=kf.pose.source,
                target=kf.frame_id,
                R=solution.rotations[i],
                t=solution.translations[i],
            )
            trajectory.keyframes[index_of[kf.frame_id]] = replace(kf, pose=updated)
    store.means[rows] = solution.points


def adjust_segments(
    trajectory: Trajectory,
    store: LandmarkStore,
    camera: Camera,
    config: Config,
    diag: dict[str, float],
) -> bool:
    """One bundle adjustment per segment over all its keyframes; True when any was accepted.

    The window adjustment frees the newest ``ba_window`` keyframes and never returns to the
    older ones; this assembles one problem per segment from the keyframes' original
    observations, with the segment's first two poses as gauge, and solves it with the same
    LM.  Meant for the global stage, once after the last frame.
    """
    refined_any = False
    for segment in sorted({kf.segment for kf in trajectory.keyframes}):
        indices = [i for i, kf in enumerate(trajectory.keyframes) if kf.segment == segment]
        if len(indices) < 3:
            continue
        kfs = [trajectory.keyframes[i] for i in indices]
        kf_ids = np.array([kf.frame_id for kf in kfs], np.int64)
        records = [h for h in trajectory.history if h.frame_id in set(kf_ids.tolist())]
        if len(records) < 3:
            continue
        oid, px, _, _, frame = trajectory.observations(store.ids, records)
        if oid.size == 0:
            continue
        touched = oid[np.isin(frame, kf_ids[2:])]
        candidates, counts = np.unique(touched, return_counts=True)
        multi = candidates[counts >= 2]
        if multi.size == 0:
            continue
        use = np.isin(oid, multi)
        rows = store.rows(multi)
        problem = problem_from_poses(
            [kf.pose for kf in kfs],
            2,
            store.means[rows],
            np.searchsorted(kf_ids, frame[use]),
            np.searchsorted(multi, oid[use]),
            px[use],
        )
        # No pose-change cap: correcting accumulated drift moves the far end of the
        # path by design (0.44 x median depth on a Full HD test recording, where the
        # window's 0.2 cap rejected it and left displaced copies of far ridges in the
        # map).  Cost decrease, residual, cheirality and rotation checks still apply.
        solution = solve_window(problem, camera, config)
        diag.update(
            {
                f"global_ba_s{segment}_accepted": float(solution.accepted),
                f"global_ba_s{segment}_cost_ratio": solution.cost_after / solution.cost_before
                if np.isfinite(solution.cost_before) and solution.cost_before > 0
                else float("nan"),
                f"global_ba_s{segment}_median_px": solution.median_residual_px,
                f"global_ba_s{segment}_observations": float(np.count_nonzero(use)),
                # largest keyframe move / median depth: the size of the drift correction
                f"global_ba_s{segment}_centre_change_ratio": solution.max_centre_change_ratio,
            }
        )
        if not solution.accepted:
            continue
        for j, index in enumerate(indices):
            if problem.free[j]:
                kf = trajectory.keyframes[index]
                trajectory.keyframes[index] = replace(
                    kf,
                    pose=Rigid(
                        source=kf.pose.source,
                        target=kf.frame_id,
                        R=solution.rotations[j],
                        t=solution.translations[j],
                    ),
                )
        # Track records store poses *relative to their reference keyframe*
        # (`_history_pose = relative.compose(kf.pose)`), so they are invariant
        # under the keyframe's own correction: nothing to propagate.
        refined_any = True
    return refined_any


def refit(
    trajectory: Trajectory,
    store: LandmarkStore,
    camera: Camera,
    config: Config,
    diag: dict[str, float],
) -> None:
    """Conditional Gaussian refit of every landmark observed by a retained keyframe.

    The landmark's original pixels in the retained *keyframes* are used, at the
    current (adjusted) poses - the same observations the window and global
    adjustments fit - so landmark estimates never lag a trajectory correction and
    the map agrees with the poses it was adjusted with.  Ordinary frames carry poses
    only: with their observations in the refit (and not in the adjustment) the two
    estimators fitted different data, the refit pulled the points back toward the
    unadjusted frames, and a fresh PnP of each new keyframe on the refitted map sat
    0.30 map units (p50; p90 0.83) from its reported pose on a test recording, against
    0.005 now.  A landmark whose observations no longer admit a geometric fit
    (behind a camera, degenerate, fewer than two inlier views) is removed; an
    uncertain one keeps its updated, wide covariance.  Landmarks outside the
    horizon keep their last estimate.
    """
    if len(store) == 0:
        return
    keyframe_ids = {kf.frame_id for kf in trajectory.keyframes}
    oid, px, rot, trans, _ = trajectory.observations(
        store.ids, [h for h in trajectory.history if h.frame_id in keyframe_ids]
    )
    if oid.size == 0:
        return
    _, owner, views = np.unique(oid, return_inverse=True, return_counts=True)
    enough = views[owner] >= config.min_landmark_views
    refit_ids, owner = np.unique(oid[enough], return_inverse=True)
    if refit_ids.size == 0:
        return
    rows = store.rows(refit_ids)
    est = triangulate.refine_points(
        camera,
        store.means[rows],
        px[enough],
        rot[enough],
        trans[enough],
        owner,
        config,
        max_relative_sigma=float("inf"),
    )
    good = est.valid
    store.update(rows[good], est.means[good], est.covariances[good])
    store.support[rows[good]] = est.views[good]
    removed = store.remove(refit_ids[~good])
    diag["refit_landmarks"] = float(np.count_nonzero(good))
    diag["removed_landmarks"] = float(removed)


__all__ = ["adjust_segments", "adjust_window", "refit", "triangulate_new"]
