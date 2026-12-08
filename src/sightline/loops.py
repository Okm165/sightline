"""Loop closure: measured links between keyframes that see the same place, a Sim(3) pose
graph over every keyframe of a segment, and the correction applied to the whole map.

Odometry alone cannot be right over a long path: each handover from one set of landmarks to
the next adds a little rotation, translation and scale error, and a fast pan over a blank
wall adds a lot (house video, 32 s around one room: a point mapped on the first visit lands
330-500 px from where the second visit sees it).  Nothing local can repair that; the revisit
itself is the measurement.

1. **Views.**  A keyframe's view is its own keypoints and descriptors, as tracked; a keypoint
   has a depth where it is a landmark.
2. **Links.**  Two keyframes that share no landmark but match (ratio test, essential-matrix
   verification) give a relative similarity ``Z`` (camera a -> camera b): rotation and
   translation from the reprojection of each side's points into the other image, scale from
   the points that have a depth on both sides.
3. **Graph.**  Every keyframe is a node; consecutive keyframes are joined by their relative
   pose in the map, the links join the revisits.  Each edge is weighted by its own
   information - the same reprojection model for both kinds, divided by how far its own
   residuals exceed the noise - so the correction goes where the map was weakly tied.
4. **Application.**  Each keyframe takes its node's pose; each landmark moves with the
   keyframe that created it; the frames between keyframes keep their relative pose in the
   corrected unit.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from . import posegraph
from .camera import Camera
from .map import Keyframe, Map
from .posegraph import Edges, Sim3
from .rigid import LOCAL_FRAME_ID, Rigid, so3_exp

F64 = npt.NDArray[np.float64]

RATIO = 0.75  # Lowe's ratio test
# A link is a statement that two images show the same place.  An essential matrix fitted to
# chance matches keeps a handful of them; this many geometrically consistent ones is a view
# of the same structure.
MIN_LINK_INLIERS = 30
# The pose of a link needs points with a depth (six unknowns, two equations each, with
# redundancy against the wrong depths a nearest-landmark binding gives at an edge).
MIN_LINK_DEPTHS = 12
# The scale of a link is the ratio of two depths of the same point; a median needs a few.
MIN_SCALE_PAIRS = 5
# Place retrieval: visual words of the run's own descriptors, and how many of each view's most
# similar views are verified (a budget: it bounds the work, the verification decides).
WORDS = 512
CANDIDATES = 12
BRIDGE_VIEWS = 4  # views on each side of a loss that are always compared
BRIDGE_SEGMENTS = 3  # segments after a loss whose first views are compared with it
CHI2_1DOF_MEDIAN = 0.4549  # median of chi-square(1): the scale of a unit-variance residual
# Variance-component re-estimations (stops early at a 5 % fixed point).
VCE_ITERATIONS = 8
HUBER = 3.0  # the pose graph's kernel on loop edges (whitened residual norm)
FINAL_ITERATIONS = 1000  # the last solve's budget (it starts from the re-weighted ones)


@dataclass(slots=True)
class View:
    """One keyframe's SIFT keypoints, with the map's depth where a landmark is near."""

    keyframe: int  # index in Map.keyframes
    points: F64  # (n, 2) pixels
    descriptors: npt.NDArray[np.float32]
    depth: F64  # (n,) optical-axis depth in the keyframe's camera (NaN: no landmark near)
    sigma_log: F64  # (n,) relative sigma of that depth


@dataclass(slots=True)
class Link:
    """A measured similarity between two keyframes (camera a -> camera b)."""

    a: int
    b: int
    Z: Sim3
    information: F64  # (7, 7), tangent order (upsilon, omega, sigma), in camera b
    inliers: int
    depths: int
    scale_pairs: int
    residual_factor: float


@dataclass(slots=True)
class Report:
    views: int = 0
    screened: int = 0
    matched: int = 0
    links: list[dict[str, Any]] = field(default_factory=list)
    graph: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        return {
            "views": self.views,
            "pairs_screened": self.screened,
            "pairs_matched": self.matched,
            "links": len(self.links),
            "graph": self.graph,
        }


# ------------------------------------------------------------------------------ views
def sample_keyframes(the_map: Map, segment: int) -> list[Keyframe]:
    """Keyframes of a segment whose view differs from the previous sample's.

    The next sample is the first keyframe that shares fewer than half of the last sample's
    trusted landmarks: where the camera lingers one view stands for many keyframes, and
    during a pan every keyframe is one.
    """
    chosen: list[Keyframe] = []
    last: npt.NDArray[np.int64] | None = None
    for kf in the_map.keyframes:
        if kf.segment != segment:
            continue
        ids = kf.ids[kf.inlier]
        ids = ids[the_map.landmarks.rows(ids, segment) >= 0]
        if last is None or np.count_nonzero(np.isin(last, ids, assume_unique=True)) < 0.5 * max(
            last.size, 1
        ):
            chosen.append(kf)
            last = ids
    return chosen


def view(kf: Keyframe, the_map: Map, descriptors: npt.NDArray[np.uint8]) -> View:
    """A keyframe's keypoints (``descriptors`` row for row with its ids), each with the depth
    of its own landmark where it has one."""
    points = kf.pixels.astype(np.float64)
    depth = np.full(len(points), np.nan)
    sigma_log = np.full(len(points), np.nan)
    landmarks = the_map.landmarks
    rows = landmarks.rows(kf.ids, kf.segment)
    usable = np.flatnonzero((rows >= 0) & kf.inlier)
    if usable.size:
        local = landmarks.means[rows[usable]] @ kf.pose.R.T + kf.pose.t
        spread = np.sqrt(
            np.clip(np.linalg.eigvalsh(landmarks.covariances[rows[usable]])[:, -1], 0.0, None)
        )
        reach = np.linalg.norm(local, axis=1)
        ok = (local[:, 2] > 0.0) & (spread < reach)  # a landmark with a depth at all
        depth[usable[ok]] = local[ok, 2]
        sigma_log[usable[ok]] = spread[ok] / reach[ok]
    return View(kf.index, points, np.asarray(descriptors, np.float32), depth, sigma_log)


# ------------------------------------------------------------------------------ links
def _match(da: Any, db: Any, matcher: Any) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    if len(da) < 2 or len(db) < 2:
        return np.empty(0, np.int64), np.empty(0, np.int64)
    best: dict[int, tuple[float, int]] = {}
    for pair in matcher.knnMatch(da, db, k=2):
        if len(pair) == 2 and pair[0].distance < RATIO * pair[1].distance:
            m = pair[0]
            if m.trainIdx not in best or m.distance < best[m.trainIdx][0]:
                best[m.trainIdx] = (m.distance, m.queryIdx)
    ib = np.fromiter(best.keys(), np.int64, len(best))
    ia = np.fromiter((q for _d, q in best.values()), np.int64, len(best))
    return ia, ib


def _project(camera: Camera, points: F64) -> F64:
    z = np.where(points[:, 2] > 1e-9, points[:, 2], np.nan)
    return np.column_stack(
        (camera.fx * points[:, 0] / z + camera.cx, camera.fy * points[:, 1] / z + camera.cy)
    )


class _Model:
    """The residuals of one relative similarity against its evidence, in noise units.

    ``Z = (s, R, t)`` takes camera-a coordinates to camera-b coordinates.  Evidence:
    points with a depth in a seen at a pixel in b, points with a depth in b seen at a pixel
    in a (reprojection, per axis, over ``sigma_px``), and points with a depth on both sides
    (log depth ratio over its sigma) - the only term the scale of ``Z`` appears in.
    """

    def __init__(
        self,
        camera: Camera,
        sigma_px: float,
        points_a: F64,
        pixels_b: F64,
        points_b: F64,
        pixels_a: F64,
        both_a: F64,
        depth_b: F64,
        sigma_log: F64,
    ) -> None:
        self.camera, self.sigma_px = camera, sigma_px
        self.points_a, self.pixels_b = points_a, pixels_b
        self.points_b, self.pixels_a = points_b, pixels_a
        self.both_a, self.depth_b, self.sigma_log = both_a, depth_b, sigma_log

    def residuals(self, Z: Sim3) -> F64:
        s, R, t = float(Z.s), Z.R, Z.t
        forward = _project(self.camera, s * self.points_a @ R.T + t) - self.pixels_b
        backward = _project(self.camera, (self.points_b - t) @ R / s) - self.pixels_a
        moved = (s * self.both_a @ R.T + t)[:, 2]
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = np.log(self.depth_b / np.where(moved > 1e-9, moved, np.nan)) / self.sigma_log
        out = np.concatenate(
            (forward.ravel() / self.sigma_px, backward.ravel() / self.sigma_px, ratio)
        )
        # A point behind the camera under this Z is as wrong as a residual gets.
        return np.asarray(np.where(np.isfinite(out), out, 1e3), np.float64)

    def information(self, Z: Sim3) -> tuple[F64, float]:
        """``J^T J`` of the trusted residuals under ``Z <- exp(delta) Z``, over their own
        variance factor (never below 1: the noise model is a floor, not a ceiling)."""
        base = self.residuals(Z)
        trusted = np.abs(base) < 3.0 * max(
            1.0, float(np.sqrt(np.median(base**2) / CHI2_1DOF_MEDIAN))
        )
        if np.count_nonzero(trusted) < 8:
            return np.zeros((7, 7)), float("inf")
        factor = max(1.0, float(np.median(base[trusted] ** 2) / CHI2_1DOF_MEDIAN))
        jacobian = np.zeros((int(np.count_nonzero(trusted)), 7))
        # Steps in the tangent of camera b: translation relative to the scene's depth.
        depth = float(
            np.nanmedian(np.concatenate((self.points_a[:, 2], self.points_b[:, 2], [1.0])))
        )
        steps = np.array([depth, depth, depth, 1.0, 1.0, 1.0, 1.0]) * 1e-5
        for k in range(7):
            delta = np.zeros(7)
            delta[k] = steps[k]
            plus = self.residuals(posegraph.exp(delta) @ Z)[trusted]
            minus = self.residuals(posegraph.exp(-delta) @ Z)[trusted]
            jacobian[:, k] = (plus - minus) / (2.0 * steps[k])
        return np.asarray(jacobian.T @ jacobian / factor, np.float64), factor


def _fit(model: _Model, start: Sim3) -> Sim3:
    """Robust least squares over ``(omega, t, log s)`` from ``start``."""

    def unpack(x: F64) -> Sim3:
        return Sim3(so3_exp(x[None, :3])[0] @ start.R, x[3:6], np.exp(x[6:7])[0])

    x0 = np.concatenate((np.zeros(3), start.t, [np.log(float(start.s))]))
    solved = least_squares(lambda x: model.residuals(unpack(x)), x0, loss="soft_l1", f_scale=2.0)
    return unpack(np.asarray(solved.x, np.float64))


def measure(va: View, vb: View, camera: Camera, sigma_px: float, matcher: Any) -> Link | None:
    """The similarity between two views that see the same place; None when they do not."""
    ia, ib = _match(va.descriptors, vb.descriptors, matcher)
    if ia.size < MIN_LINK_INLIERS:
        return None
    xa, xb = va.points[ia], vb.points[ib]
    try:  # OpenCV raises on degenerate samples instead of failing
        essential, mask = cv2.findEssentialMat(
            xa, xb, camera.K, method=cv2.RANSAC, prob=0.9999, threshold=1.5
        )
    except cv2.error:
        return None
    if essential is None or essential.shape != (3, 3) or mask is None:
        return None
    inlier = mask.ravel() > 0
    if np.count_nonzero(inlier) < MIN_LINK_INLIERS:
        return None
    ia, ib, xa, xb = ia[inlier], ib[inlier], xa[inlier], xb[inlier]
    za, zb = va.depth[ia], vb.depth[ib]
    has_a, has_b = np.isfinite(za), np.isfinite(zb)
    points_a = camera.rays(xa[has_a]) * za[has_a, None]
    points_b = camera.rays(xb[has_b]) * zb[has_b, None]
    if max(len(points_a), len(points_b)) < MIN_LINK_DEPTHS:
        return None
    # A first pose from the side with more depths: its points into the other image.
    forward = len(points_a) >= len(points_b)
    world, pixels = (points_a, xb[has_a]) if forward else (points_b, xa[has_b])
    try:
        ok, rvec, tvec, _ = cv2.solvePnPRansac(
            world,
            pixels,
            camera.K,
            None,
            reprojectionError=4.0,
            confidence=0.999,
            flags=cv2.SOLVEPNP_EPNP,
        )
    except cv2.error:
        return None
    if not ok:
        return None
    rotation = np.asarray(cv2.Rodrigues(rvec)[0], np.float64)
    shift = np.asarray(tvec, np.float64).ravel()
    if not forward:  # the pose found takes b to a, in b's unit
        rotation, shift = rotation.T, -rotation.T @ shift
    both = has_a & has_b
    both_a = camera.rays(xa[both]) * za[both, None]
    sigma_log = np.sqrt(va.sigma_log[ia[both]] ** 2 + vb.sigma_log[ib[both]] ** 2)
    sigma_log = np.maximum(sigma_log, 1e-3)
    if np.count_nonzero(both) < MIN_SCALE_PAIRS:
        # Without points that have a depth on both sides the fit has no scale term, and its
        # scale wanders to anything (house video: 6.9e-78 on two pairs); in the graph that one
        # number collapsed a keyframe's unit to 4.6e-7.  A link is a similarity or nothing.
        return None
    scale = 1.0
    if np.count_nonzero(both) >= MIN_SCALE_PAIRS:
        # forward: X_b = s (R X_a + tau), tau in a's unit; backward: X_b = s R X_a + t.
        moved = (both_a @ rotation.T + (shift if forward else 0.0))[:, 2]
        if forward:
            scale = float(np.median(zb[both] / moved))
        else:
            # depth_b = s * (R X_a)_z + t_z
            scale = float(np.median((zb[both] - shift[2]) / moved))
    if not (np.isfinite(scale) and scale > 0.0):
        return None
    start = Sim3(rotation, scale * shift if forward else shift, np.asarray(scale))
    model = _Model(
        camera, sigma_px, points_a, xb[has_a], points_b, xa[has_b], both_a, zb[both], sigma_log
    )
    Z = _fit(model, start)
    information, factor = model.information(Z)
    if not np.isfinite(factor):
        return None
    return Link(
        va.keyframe,
        vb.keyframe,
        Z,
        information,
        int(inlier.sum()),
        len(points_a) + len(points_b),
        int(np.count_nonzero(both)),
        factor,
    )


def _words(views: list[View], seed: int = 0) -> F64:
    """Each view as an L2-normalised tf-idf histogram over visual words (rows of the result).

    The vocabulary is k-means over the run's own descriptors (the strongest of every view),
    with ``WORDS`` words; a view's histogram counts its descriptors' nearest words.
    """
    sample = np.concatenate([v.descriptors for v in views if len(v.descriptors)])
    if sample.shape[0] < WORDS:
        return np.zeros((len(views), 1))
    rng = np.random.default_rng(seed)
    if sample.shape[0] > 50 * WORDS:
        sample = sample[rng.choice(sample.shape[0], 50 * WORDS, replace=False)]
    cv2.setRNGSeed(seed)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1e-3)
    _, _, centres = cv2.kmeans(
        np.ascontiguousarray(sample, np.float32), WORDS, None, criteria, 1, cv2.KMEANS_PP_CENTERS
    )
    tree = cKDTree(centres)
    counts = np.zeros((len(views), WORDS))
    for i, view in enumerate(views):
        if len(view.descriptors):
            _, word = tree.query(view.descriptors)
            counts[i] = np.bincount(word, minlength=WORDS)
    idf = np.log(len(views) / np.maximum(np.count_nonzero(counts > 0, axis=0), 1))
    weighted = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1.0) * idf
    return np.asarray(
        weighted / np.maximum(np.linalg.norm(weighted, axis=1, keepdims=True), 1e-12), np.float64
    )


def find_links(
    views: list[View], the_map: Map, camera: Camera, sigma_px: float, report: Report
) -> list[Link]:
    """Links between views that share no landmark but show the same place.

    Every pair is compared only as bag-of-words vectors (a dot product); each view's
    ``CANDIDATES`` most similar views are then matched and verified geometrically.  The
    exhaustive descriptor match it replaces was quadratic in the views (63 s for 64 views,
    hours for a whole video).
    """
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    keyframes = the_map.keyframes
    links: list[Link] = []
    if len(views) < 2:
        return links

    def tied(i: int, j: int) -> bool:
        # Within a segment, shared landmarks already tie the two.  Track ids continue
        # across a loss while the landmarks do not, so across segments a shared id is no
        # tie at all - and those are the pairs that place one segment on the other.
        ka, kb = keyframes[views[i].keyframe], keyframes[views[j].keyframe]
        return ka.segment == kb.segment and bool(
            np.intersect1d(ka.ids[ka.inlier], kb.ids[kb.inlier], assume_unique=True).size
        )

    vectors = _words(views)
    similarity = vectors @ vectors.T
    np.fill_diagonal(similarity, -np.inf)
    pairs: set[tuple[int, int]] = set()
    for i in range(len(views)):
        ranked = [j for j in np.argsort(-similarity[i]) if np.isfinite(similarity[i, j])]
        taken = 0
        for j in ranked:
            if taken == CANDIDATES:
                break
            if tied(i, int(j)):
                continue
            pairs.add((min(i, int(j)), max(i, int(j))))
            taken += 1
    # Across each loss, the views just before it against those just after: a loss lasts a
    # second or two, and the scene on either side of it usually overlaps - the one
    # measurement that places a segment the camera never comes back to (house video: a small room's
    # three segments had no link, and kept the scale guessed across the loss).
    # The views after a loss are compared with the first views of each of the next
    # ``BRIDGE_SEGMENTS`` segments, not only the next: a segment of a second or two rarely
    # has the depths a link needs, and it broke the chain (house video: 0-56 s, then 3 s, then
    # 60-121 s, then 1 s - and the video never returns to those rooms).
    segment_of = [keyframes[v.keyframe].segment for v in views]
    order = sorted(set(segment_of))
    members = {seg: [k for k, s in enumerate(segment_of) if s == seg] for seg in order}
    for n, seg in enumerate(order):
        before = members[seg][-BRIDGE_VIEWS:]
        for later in order[n + 1 : n + 1 + BRIDGE_SEGMENTS]:
            pairs.update((a, b) for a in before for b in members[later][:BRIDGE_VIEWS])
    for i, j in sorted(pairs):
        report.screened += 1
        link = measure(views[i], views[j], camera, sigma_px, matcher)
        if link is not None:
            report.matched += 1
            links.append(link)
    return links


# ------------------------------------------------------------------------------ graph
def _chain_edge(
    a: Keyframe, b: Keyframe, the_map: Map, camera: Camera, sigma_px: float
) -> tuple[Sim3, F64]:
    """Two consecutive keyframes' relative pose in the map, and how well the map ties it.

    The evidence is the landmarks both keyframes observe: each one's position in one camera
    against its pixel in the other, and its depth, which is what carries the scale from one
    keyframe's landmarks to the next's.  No shared landmark is no tie at all.
    """
    rotation = b.pose.R @ a.pose.R.T
    Z = Sim3(rotation, b.pose.t - rotation @ a.pose.t, np.asarray(1.0))
    landmarks = the_map.landmarks
    shared, at_a, at_b = np.intersect1d(
        a.ids[a.inlier], b.ids[b.inlier], assume_unique=True, return_indices=True
    )
    rows = landmarks.rows(shared, a.segment)
    keep = rows >= 0
    if np.count_nonzero(keep) < 8:
        return Z, np.zeros((7, 7))
    means = landmarks.means[rows[keep]]
    in_a = means @ a.pose.R.T + a.pose.t
    in_b = means @ b.pose.R.T + b.pose.t
    spread = np.sqrt(np.clip(np.linalg.eigvalsh(landmarks.covariances[rows[keep]])[:, -1], 0, None))
    sigma_log = np.maximum(spread / np.maximum(np.linalg.norm(in_b, axis=1), 1e-12), 1e-3)
    front = (in_a[:, 2] > 0) & (in_b[:, 2] > 0) & (sigma_log < 1.0)
    if np.count_nonzero(front) < 8:
        return Z, np.zeros((7, 7))
    pixels_a = a.pixels[a.inlier][at_a][keep][front].astype(np.float64)
    pixels_b = b.pixels[b.inlier][at_b][keep][front].astype(np.float64)
    model = _Model(
        camera,
        sigma_px,
        in_a[front],
        pixels_b,
        in_b[front],
        pixels_a,
        in_a[front],
        in_b[front, 2],
        sigma_log[front],
    )
    information, factor = model.information(Z)
    return Z, information if np.isfinite(factor) else np.zeros((7, 7))


def _sqrt(information: F64, floor: float) -> F64:
    """``L`` with ``L^T L = information`` (+ ``floor`` on the diagonal: no edge is singular)."""
    values, vectors = np.linalg.eigh(0.5 * (information + information.T))
    return np.asarray((np.sqrt(np.maximum(values, 0.0) + floor)[:, None]) * vectors.T, np.float64)


def _in_output_frame(kf: Keyframe, placement: tuple[float, F64, F64]) -> Sim3:
    """A keyframe's pose as a similarity from the output frame to its camera.

    The camera keeps its segment's unit, so every edge - measured between cameras - means the
    same whatever frame the nodes are written in: ``X_out = s R X_seg + t`` gives
    ``X_cam = (1/s) R_k R^T X_out + t_k - R_k R^T t / s``.
    """
    scale, rotation, shift = placement
    turned = kf.pose.R @ rotation.T
    return Sim3(turned, kf.pose.t - turned @ shift / scale, np.asarray(1.0 / scale))


def _down(vertical: F64, horizontal: F64) -> tuple[F64, float]:
    """A segment's down: the direction most perpendicular to its image horizontal axes (the
    roll is held level, the pitch is free), signed by the image vertical axes; and the
    share of keyframes it explains (1 - smallest eigenvalue's share)."""
    scatter = horizontal.T @ horizontal
    values, vectors = np.linalg.eigh(scatter)
    down = vectors[:, 0]
    if down @ vertical.mean(0) < 0:
        down = -down
    return down, float(1.0 - values[0] / max(values.sum(), 1e-12))


def level_segments(the_map: Map) -> tuple[posegraph.Gravity | None, dict[str, float]]:
    """Rotate each segment upright, and the gravity prior for the graph.

    A hand-held camera is held upright: its roll is level, whatever it pitches to look at
    (the image's vertical axis tilts with the pitch - the apartment video's white-ceiling segment
    put a segment average 30-44 deg off - but the horizontal axis stays level).  Each segment's
    down is the direction most perpendicular to its keyframes' horizontal axes.  The
    placements guessed across losses tilted whole pieces 34-58 deg against each other
    (house video), and the links then turned the last third of the house over (segments 10-12 at
    107-158 deg to 4-7, the phone upright in every frame).  Each segment is rotated about its
    first keyframe so that its down is the largest segment's, and the returned prior holds
    every keyframe's roll level in the graph, with the measured spread of the roll as width.
    """
    by_segment: dict[int, list[Keyframe]] = {}
    for kf in the_map.keyframes:
        by_segment.setdefault(kf.segment, []).append(kf)
    axes = {
        seg: np.stack([the_map.placed(kf.pose, seg).R.T for kf in kfs])
        for seg, kfs in by_segment.items()
    }  # camera axes in the output frame (columns)
    # The image's vertical axis is the one whose average is the most consistent.
    weight = [
        sum(np.linalg.norm(a[:, :, k].mean(0)) * len(a) for a in axes.values()) for k in (0, 1)
    ]
    k = int(np.argmax(weight))
    j = 1 - k
    reference = max(by_segment, key=lambda seg: len(by_segment[seg]))
    if len(by_segment[reference]) < 10:
        return None, {}
    down, _ = _down(axes[reference][:, :, k], axes[reference][:, :, j])
    levelled: dict[str, float] = {}
    for seg, kfs in by_segment.items():
        if seg == reference or len(kfs) < 10:
            continue
        own, _ = _down(axes[seg][:, :, k], axes[seg][:, :, j])
        cross = np.cross(own, down)
        angle = float(np.arctan2(np.linalg.norm(cross), own @ down))
        if angle < 1e-6:
            continue
        turn = so3_exp(cross / np.linalg.norm(cross) * angle)
        pivot = the_map.placed(kfs[0].pose, seg).origin_in_target()
        scale, rotation, shift = the_map.placements[seg]
        the_map.placements[seg] = (scale, turn @ rotation, turn @ shift + pivot - turn @ pivot)
        levelled[str(seg)] = round(float(np.degrees(angle)), 1)
    across = np.stack(
        [the_map.placed(kf.pose, kf.segment).R.T[:, j] for kf in the_map.keyframes]
    )  # the image horizontal axes, after the levelling
    # Robust: a bent segment (house video, segment 11: roll p90 49 deg) must not widen the prior
    # that is to straighten it; level maps measure a roll of 2-5 deg (p90).
    spread = float(np.median(np.abs(across @ down)) / 0.6745)
    axis = np.zeros(3)
    axis[j] = 1.0
    return posegraph.Gravity(axis, down, max(spread, 1e-3)), levelled


def _measured_scales(the_map: Map, keyframes: list[Keyframe]) -> posegraph.Scale | None:
    """Each keyframe's scale as the depth model measured it: the depth of the landmarks it
    sees, in map units, against the model's depth of the same keypoints - the node's map
    units per output unit (the model's).  Its noise is one image's scale error."""
    if the_map.depth_sigma is None:
        return None
    lm = the_map.landmarks
    reference = np.ones(len(keyframes))
    sigma = np.full(len(keyframes), np.inf)
    for i, kf in enumerate(keyframes):
        if kf.depth is None:
            continue
        rows = lm.rows(kf.ids, kf.segment)
        use = kf.inlier & (rows >= 0) & np.isfinite(kf.depth)
        if np.count_nonzero(use) < 20:
            continue
        z = (lm.means[rows[use]] @ kf.pose.R.T + kf.pose.t)[:, 2]
        ahead = z > 0
        if np.count_nonzero(ahead) < 20:
            continue
        reference[i] = float(np.exp(np.median(np.log(z[ahead]) - kf.depth[use][ahead])))
        sigma[i] = the_map.depth_sigma[1]
    return posegraph.Scale(reference, sigma) if np.isfinite(sigma).any() else None


def close_graph(the_map: Map, links: list[Link], camera: Camera, sigma_px: float) -> dict[str, Any]:
    """Solve one graph over every keyframe of every segment and apply it to the map.

    Segments are joined in the graph by whatever measured them: a link between keyframes of
    two segments places one against the other, in rotation, translation and scale.  Where
    no link reaches, the bridge guessed at the loss holds the segment (an edge with no
    information of its own, so any measurement overrules it).
    """
    keyframes = list(the_map.keyframes)
    node = {kf.index: i for i, kf in enumerate(keyframes)}
    links = [link for link in links if link.a in node and link.b in node]
    result: dict[str, Any] = {"keyframes": len(keyframes), "links": len(links)}
    if len(keyframes) < 3 or not links:
        return result
    gravity, levelled = level_segments(the_map)
    if levelled:
        result["levelled_deg"] = levelled
    placements = {
        int(k): (float(v[0]), np.asarray(v[1], np.float64), np.asarray(v[2], np.float64))
        for k, v in the_map.placements.items()
    }
    placed = [_in_output_frame(kf, placements[kf.segment]) for kf in keyframes]
    initial = Sim3(
        np.stack([z.R for z in placed]),
        np.stack([z.t for z in placed]),
        np.asarray([float(z.s) for z in placed]),
    )
    measured_scale = _measured_scales(the_map, keyframes)
    chain: list[tuple[Sim3, F64]] = []
    for i, (before_kf, after_kf) in enumerate(itertools.pairwise(keyframes)):
        if before_kf.segment == after_kf.segment:
            chain.append(_chain_edge(before_kf, after_kf, the_map, camera, sigma_px))
        else:  # the bridge across a loss: where the run guessed the next segment to be
            chain.append((placed[i + 1] @ placed[i].inverse(), np.zeros((7, 7))))
    # An edge with no evidence must still hold its keyframes together (the solve needs a
    # connected graph), but with a weight that lets every measured edge overrule it.
    traces = [float(np.trace(info)) for _z, info in chain if np.trace(info) > 0]
    floor = 1e-6 * (float(np.median(traces)) / 7.0 if traces else 1.0)
    count = len(chain)
    sources = list(range(count)) + [node[link.a] for link in links]
    targets = list(range(1, count + 1)) + [node[link.b] for link in links]
    zs = [Z for Z, _information in chain] + [link.Z for link in links]
    measured = Sim3(
        np.stack([z.R for z in zs]),
        np.stack([z.t for z in zs]),
        np.asarray([float(z.s) for z in zs]),
    )
    chain_roots = [_sqrt(information, floor) for _z, information in chain]
    link_roots = [_sqrt(link.information, 0.0) for link in links]
    robust = np.asarray([False] * count + [True] * len(links), bool)
    # The gauge: the first keyframe, and the first keyframe of every segment no link joins
    # to it.  Such a segment is tied only by its bridge, an edge without information, so its
    # seven degrees of freedom would be free in the solve (house video, 100 s: a keyframe's unit
    # wandered to 4.6e-7).  Held, it keeps the place the run gave it.
    group = {segment: segment for segment in placements}

    def root(segment: int) -> int:
        while group[segment] != segment:
            segment = group[segment]
        return segment

    for link in links:
        one, other = root(keyframes[node[link.a]].segment), root(keyframes[node[link.b]].segment)
        group[max(one, other)] = min(one, other)
    fixed = np.zeros(len(keyframes), bool)
    seen: set[int] = set()
    for i, kf in enumerate(keyframes):
        anchor = root(kf.segment)
        if anchor not in seen:
            seen.add(anchor)
            fixed[i] = True

    # The chain's information is that of white pixel noise on its shared landmarks: a
    # thousandth of a degree per keyframe, when the links measure degrees of drift (the
    # landmarks' own errors are common to both keyframes, which that model cannot see).
    # Taken as it is, it would overrule every link.  So the chain is loosened by one factor,
    # the smallest for which the links are satisfied to within their own noise (median
    # chi-square at its expectation); the *shape* of the chain's information - which steps
    # are weakly tied - is kept, and that is where the correction goes.
    def solve(factor: float) -> tuple[Edges, posegraph.Solution]:
        edges = Edges(
            np.asarray(sources, np.int64),
            np.asarray(targets, np.int64),
            measured,
            np.stack([root / np.sqrt(factor) for root in chain_roots] + link_roots),
            robust,
        )
        return edges, posegraph.optimise(
            initial, edges, fixed, iterations=100, gravity=gravity, scale=measured_scale
        )

    curve: list[tuple[float, float]] = []
    solved: dict[float, tuple[Edges, posegraph.Solution]] = {}
    flat = 0
    for power in range(0, 16):
        solved[10.0**power] = solve(10.0**power)
        curve.append((10.0**power, float(np.median(solved[10.0**power][1].chi2[count:]))))
        # Past two decades that each bought less than the knee's sqrt(10), the chain no
        # longer holds the links back: further solves cannot change the choice below.
        if len(curve) >= 2:
            flat = flat + 1 if curve[-2][1] < np.sqrt(10.0) * curve[-1][1] else 0
            if flat == 2:
                break
    # While the chain is what holds a link back, the link's chi-square falls in proportion
    # to the loosening (tenfold per decade); once the links are limited only by their own
    # noise and by each other it stays flat.  The chain is loosened up to the last decade
    # that still bought more than the geometric middle of those two (sqrt(10)): further
    # than that gives up local geometry for nothing (house video: at 1e4 and at 1e6 the loop
    # closes to the same 5 px, but the 0.5 s epipolar error is 0.74 px against 1.05 px).
    loosened = 1.0
    for (_factor, value), (next_factor, next_value) in itertools.pairwise(curve):
        if value >= np.sqrt(10.0) * next_value:
            loosened = next_factor
    edges, solution = solved[loosened]
    result["loosening_curve"] = [[factor, round(value, 2)] for factor, value in curve]
    # The knee is only a start.  Variance-component estimation (Foerstner) then gives the
    # chain and the links one variance factor each, such that each group's weighted
    # chi-square equals its redundancy - the share of the residual degrees of freedom it owns
    # (``posegraph.redundancy``).  A knee left the apartment video's links unsatisfied (median
    # chi-square 104 at 1e2) and the house video's chain too loose to determine stretches no link
    # reaches (1e5, an unconverged solve with node scales in a flat valley).
    chain_group = np.zeros(count + len(links), bool)
    chain_group[:count] = True
    variance = {"chain": loosened, "links": 1.0}
    history: list[list[float]] = []
    for _ in range(VCE_ITERATIONS):
        whitened = np.einsum(
            "mij,mj->mi", edges.sqrt_information, posegraph.residuals(solution.nodes, edges)
        )
        norm = np.linalg.norm(whitened, axis=1)
        weight = np.where(robust & (norm > HUBER), HUBER / np.maximum(norm, 1e-300), 1.0)
        weighted = Edges(
            edges.a,
            edges.b,
            edges.Z,
            edges.sqrt_information * np.sqrt(weight)[:, None, None],
            edges.robust,
        )
        shares = posegraph.redundancy(solution.nodes, weighted, ~fixed, [chain_group, ~chain_group])
        chi2 = weight * norm**2
        updates: dict[str, float] = {}
        for name, members, share in (
            ("chain", chain_group, shares[0]),
            ("links", ~chain_group, shares[1]),
        ):
            if share > 1.0:
                updates[name] = float(np.sum(chi2[members]) / share)
        if not updates:
            break
        for name, factor in updates.items():
            variance[name] *= factor
        history.append([variance["chain"], variance["links"], *shares])
        edges = Edges(
            np.asarray(sources, np.int64),
            np.asarray(targets, np.int64),
            measured,
            np.stack(
                [root / np.sqrt(variance["chain"]) for root in chain_roots]
                + [root / np.sqrt(variance["links"]) for root in link_roots]
            ),
            robust,
        )
        solution = posegraph.optimise(
            solution.nodes,
            edges,
            fixed,
            huber=HUBER,
            iterations=100,
            gravity=gravity,
            scale=measured_scale,
        )
        if all(abs(np.log(f)) < np.log(1.05) for f in updates.values()):
            break
    # The re-weighted solves each start from the previous one; the last gets the room to
    # reach its optimum (with 100 iterations the apartment video's 815-keyframe graph stopped at the
    # cap).
    solution = posegraph.optimise(
        solution.nodes,
        edges,
        fixed,
        huber=HUBER,
        iterations=FINAL_ITERATIONS,
        gravity=gravity,
        scale=measured_scale,
    )
    result["variance_components"] = {
        "chain": variance["chain"],
        "links": variance["links"],
        "history": [[round(v, 4) for v in row] for row in history],
    }
    before = posegraph.residuals(initial, edges)[count:]
    after = posegraph.residuals(solution.nodes, edges)[count:]

    def degrees(d: F64) -> float:
        return float(np.degrees(np.median(np.linalg.norm(d[:, 3:6], axis=1))))

    result.update(
        {
            "chain_loosened": loosened,
            "link_chi2_median": float(np.median(solution.chi2[count:])),
            "links_beyond_99": int(
                np.count_nonzero(solution.chi2[count:] > posegraph.CHI2_7DOF_99)
            ),
            "iterations": solution.iterations,
            # A solve stopped by its iteration cap is not an optimum: where no link reaches,
            # the node scales lie in a flat valley and the stopping point is arbitrary
            # (house video 100 s: the cost fell 5.5 % over 550 iterations while a stretch's scale
            # moved 4x).  Reported, and judged by the health report.
            "converged": solution.converged,
            "link_rotation_deg_before": degrees(before),
            "link_rotation_deg_after": degrees(after),
            "link_log_scale_before": float(np.median(np.abs(before[:, 6]))),
            "link_log_scale_after": float(np.median(np.abs(after[:, 6]))),
            "scale_range": [float(np.min(solution.nodes.s)), float(np.max(solution.nodes.s))],
        }
    )
    if not solution.cost_after < solution.cost_before:
        result["applied"] = False
        return result
    # Back to each segment's own frame (its placement is unchanged; the correction, the
    # measured position of the segment included, is in its keyframes' poses).
    for segment in sorted({kf.segment for kf in keyframes}):
        scale, rotation, shift = placements[segment]
        mine = [i for i, kf in enumerate(keyframes) if kf.segment == segment]
        out = solution.nodes[mine]
        local = Sim3(
            out.R @ rotation,
            out.s[:, None] * np.einsum("nij,j->ni", out.R, shift) + out.t,
            out.s * scale,
        )
        apply(the_map, [keyframes[i] for i in mine], local)
    # A segment tied to the first one through links is measured, not guessed.
    first = keyframes[0].segment
    joined = sorted(seg for seg in placements if seg != first and root(seg) == root(first))
    for segment in joined:
        the_map.placement_source[segment] = "measured"
    result["segments_joined"] = joined
    # Every group of segments the links tie together (each placed against the others by
    # measurement; one group against another only by the guess across the loss between).
    groups: dict[int, list[int]] = {}
    for segment in sorted(placements):
        groups.setdefault(root(segment), []).append(segment)
    result["segment_groups"] = list(groups.values())
    result["applied"] = True
    return result


def apply(the_map: Map, keyframes: list[Keyframe], nodes: Sim3) -> None:
    """Move a segment's keyframes, landmarks and path records to the solved nodes.

    A node ``(s, R, t)`` maps the corrected world to the keyframe's camera in the *old* local
    unit, so the keyframe's pose in the corrected world is ``(R, t / s)`` and everything
    measured in that keyframe's neighbourhood - the landmarks it created, the frames tracked
    against it - shrinks by ``1 / s`` with it.  Each landmark keeps its position in the
    camera of the keyframe that created it, which is what that keyframe measured.
    """
    old = {kf.index: kf.pose for kf in keyframes}
    scale = {kf.index: float(nodes.s[i]) for i, kf in enumerate(keyframes)}
    new: dict[int, Rigid] = {}
    for i, kf in enumerate(keyframes):
        new[kf.index] = Rigid(LOCAL_FRAME_ID, kf.frame_id, nodes.R[i], nodes.t[i] / scale[kf.index])
    landmarks = the_map.landmarks
    indices = np.asarray(sorted(old), np.int64)
    segment = keyframes[0].segment
    mine = np.flatnonzero(landmarks.segment == segment)
    if mine.size:
        # The keyframe that created the landmark, or the segment's nearest one.
        owner = indices[
            np.clip(np.searchsorted(indices, landmarks.created[mine]), 0, indices.size - 1)
        ]
        for index in np.unique(owner):
            rows = mine[owner == index]
            before, after, s = old[int(index)], new[int(index)], scale[int(index)]
            local = (landmarks.means[rows] @ before.R.T + before.t) / s
            landmarks.means[rows] = (local - after.t) @ after.R
            turn = after.R.T @ before.R
            landmarks.covariances[rows] = turn @ landmarks.covariances[rows] @ turn.T / (s * s)
    previous: Keyframe | None = None
    for kf in keyframes:
        kf.pose = new[kf.index]
        if kf.measured is not None:
            # ``measured`` is this keyframe as tracked from the one before it: that one's unit.
            s = scale[previous.index] if previous is not None else scale[kf.index]
            kf.measured = Rigid(
                kf.measured.source, kf.measured.target, kf.measured.R, kf.measured.t / s
            )
        previous = kf
    path = the_map.path
    for i, index in enumerate(path.keyframe):
        if index not in scale:
            continue
        s = scale[index]
        path.relative[i][:, 3] /= s
        information = path.information[i]
        if information is not None:
            # (phi, centre) with the centre in a unit 1/s as long: D^T L D with
            # D = diag(I, s I).  The cross terms scale too - scaling the centre block alone
            # leaves an indefinite matrix, and the smoother then throws the path about.
            information[3:, :] *= s
            information[:, 3:] *= s


def close(
    the_map: Map,
    descriptors: dict[int, npt.NDArray[np.uint8]],
    camera: Camera,
    sigma_px: float,
) -> Report:
    """Find the links between the keyframes (``descriptors``: each keyframe's, by its index)
    and close the graph over all of them.  The map is changed in place."""
    report = Report()
    segments = sorted({kf.segment for kf in the_map.keyframes})
    every = [
        view(kf, the_map, descriptors[kf.index])
        for segment in segments
        for kf in sample_keyframes(the_map, segment)
    ]
    report.views = len(every)
    links = find_links(every, the_map, camera, sigma_px, report)
    for link in links:
        ka, kb = the_map.keyframes[link.a], the_map.keyframes[link.b]
        report.links.append(
            {
                "a": ka.frame_id,
                "b": kb.frame_id,
                "segment_a": ka.segment,
                "segment_b": kb.segment,
                "inliers": link.inliers,
                "depths": link.depths,
                "scale_pairs": link.scale_pairs,
                "residual_factor": round(link.residual_factor, 3),
                "scale": round(float(link.Z.s), 5),
            }
        )
    report.graph = close_graph(the_map, links, camera, sigma_px)
    return report


__all__ = ["Link", "Report", "View", "apply", "close", "close_graph", "find_links", "measure"]
