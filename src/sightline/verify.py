"""An external check of a run's trajectory against the video itself.

Everything else a run reports (residuals, covariances, the health verdicts) is the map's
agreement with itself, and a map can agree with itself while being wrong.  This module uses
nothing of the run but the written ``trajectory.tum`` and the camera intrinsics:

* frames are decoded again and matched with SIFT (not the tracker's corners);
* for a pair of frames the matches give an essential matrix - the images' own relative
  rotation and translation direction - which is compared with the trajectory's;
* the same matches are scored against the trajectory's epipolar geometry (Sampson error in
  pixels): about a pixel when the two poses are right relative to each other, tens or
  hundreds when they are not;
* for a triple of frames, points triangulated from the first two at the trajectory's poses
  are projected into the third: that error also sees the *length* of the two baselines
  relative to each other, i.e. the scale drift two views cannot see.

Pairs are taken at growing time gaps and wherever two frames far apart in time see the same
place (a revisit), so the numbers read as drift against elapsed time and as loop error.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt

F64 = npt.NDArray[np.float64]

RATIO = 0.75  # Lowe's ratio test
MIN_MATCHES = 40  # essential-matrix inliers for a pair to count as measured by the images
# Below this median ray angle the translation direction of an essential matrix is noise; the
# rotation and the epipolar error are still measured.
MIN_PARALLAX_DEG = 1.0
SCREEN_FEATURES = 500  # the strongest keypoints compared first in the revisit search
SCREEN_MATCHES = 12


def read_trajectory(run: Path) -> tuple[F64, F64, F64]:
    """``(times, R_cw (n,3,3), t_cw (n,3))`` of ``trajectory.tum`` (world -> camera)."""
    rows = np.loadtxt(run / "trajectory.tum", ndmin=2)
    times, centre, q = rows[:, 0], rows[:, 1:4], rows[:, 4:8]
    x, y, z, w = (q / np.linalg.norm(q, axis=1, keepdims=True)).T
    r_wc = np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
            np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
            np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
        ],
        axis=1,
    )
    r_cw = np.transpose(r_wc, (0, 2, 1))
    return times, r_cw, -np.einsum("nij,nj->ni", r_cw, centre)


def _decode(video: Path, times: F64, size: tuple[int, int]) -> dict[int, Any]:
    """Grey frames nearest the wanted timestamps, as the run decoded them (no auto-rotation)."""
    import av

    wanted = np.asarray(times)
    out: dict[int, Any] = {}
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        base = float(stream.start_time * stream.time_base) if stream.start_time else 0.0
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            t = float(frame.pts * frame.time_base) - base
            if t > wanted[-1] + 1e-3:
                break
            k = int(np.argmin(np.abs(wanted - t)))
            if abs(wanted[k] - t) < 1e-3 and k not in out:
                out[k] = frame.reformat(width=size[0], height=size[1], format="gray").to_ndarray()
    return out


def _angle_deg(rotation: npt.ArrayLike) -> float:
    trace = float(np.trace(np.asarray(rotation, np.float64)))
    return float(np.degrees(np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0))))


def _sampson_px(essential: F64, ua: F64, ub: F64, focal: float) -> F64:
    """Sampson distance of normalised correspondences ``ub^T E ua = 0``, in pixels."""
    ea = ua @ essential.T
    etb = ub @ essential
    numerator = np.sum(ub * ea, axis=1) ** 2
    denominator = ea[:, 0] ** 2 + ea[:, 1] ** 2 + etb[:, 0] ** 2 + etb[:, 1] ** 2
    return focal * np.sqrt(numerator / np.maximum(denominator, 1e-300))


def _skew(v: F64) -> F64:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


class Views:
    """SIFT features of the sampled frames and the matches between them."""

    def __init__(self, images: dict[int, Any], matrix: F64) -> None:
        sift = cv2.SIFT.create(nfeatures=4000)
        self.matrix = matrix
        self.inverse = np.linalg.inv(matrix)
        self.points: dict[int, F64] = {}
        self.descriptors: dict[int, Any] = {}
        for k, image in images.items():
            keypoints, descriptors = sift.detectAndCompute(image, None)
            # Strongest first, so a prefix of the arrays is the most repeatable keypoints.
            order = np.argsort([-p.response for p in keypoints], kind="stable")
            self.points[k] = np.array([keypoints[i].pt for i in order], np.float64).reshape(-1, 2)
            self.descriptors[k] = None if descriptors is None else descriptors[order]
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self._matches: dict[tuple[int, int], tuple[Any, Any]] = {}

    def matches(self, a: int, b: int) -> tuple[Any, Any]:
        """Indices ``(ia, ib)`` of ratio-tested, mutually consistent matches."""
        if (a, b) not in self._matches:
            da, db = self.descriptors.get(a), self.descriptors.get(b)
            ia: list[int] = []
            ib: list[int] = []
            if da is not None and db is not None and len(da) >= 2 and len(db) >= 2:
                best: dict[int, tuple[float, int]] = {}
                for pair in self.matcher.knnMatch(da, db, k=2):
                    if len(pair) == 2 and pair[0].distance < RATIO * pair[1].distance:
                        m = pair[0]
                        if m.trainIdx not in best or m.distance < best[m.trainIdx][0]:
                            best[m.trainIdx] = (m.distance, m.queryIdx)
                for train, (_distance, query) in best.items():
                    ia.append(query)
                    ib.append(train)
            self._matches[(a, b)] = (np.asarray(ia, np.int64), np.asarray(ib, np.int64))
        return self._matches[(a, b)]

    def related(self, a: int, b: int) -> bool:
        """Whether two frames plausibly show the same place: their strongest keypoints agree.

        Unrelated views pass almost no ratio test, so the full match of a revisit search is
        spent only on pairs that pass this one (a long video has millions of pairs).
        """
        da, db = self.descriptors.get(a), self.descriptors.get(b)
        if da is None or db is None or len(da) < 2 or len(db) < 2:
            return False
        count = 0
        for found in self.matcher.knnMatch(da[:SCREEN_FEATURES], db[:SCREEN_FEATURES], k=2):
            if len(found) == 2 and found[0].distance < RATIO * found[1].distance:
                count += 1
        return count >= SCREEN_MATCHES

    def rays(self, k: int, index: Any) -> F64:
        pixels = self.points[k][index]
        return np.asarray(np.c_[pixels, np.ones(len(pixels))] @ self.inverse.T, np.float64)


def pair(views: Views, a: int, b: int, pose_a: tuple[F64, F64], pose_b: tuple[F64, F64]) -> Any:
    """The images' relative pose of ``(a, b)`` against the trajectory's; None if unmatched."""
    ia, ib = views.matches(a, b)
    if len(ia) < MIN_MATCHES:
        return None
    xa, xb = views.points[a][ia], views.points[b][ib]
    try:  # OpenCV raises on degenerate samples (its polynomial solver) instead of failing
        essential, mask = cv2.findEssentialMat(
            xa, xb, views.matrix, method=cv2.RANSAC, prob=0.9999, threshold=1.5
        )
        if essential is None or essential.shape != (3, 3) or mask is None:
            return None
        inlier = mask.ravel() > 0
        if np.count_nonzero(inlier) < MIN_MATCHES:
            return None
        _, r_e, t_e, _pose_mask = cv2.recoverPose(essential, xa, xb, views.matrix, mask=mask.copy())
    except cv2.error:
        return None
    ua, ub = views.rays(a, ia[inlier]), views.rays(b, ib[inlier])
    focal = float(views.matrix[0, 0])
    r_e = np.asarray(r_e, np.float64)
    t_e = np.asarray(t_e, np.float64).ravel()
    na = ua / np.linalg.norm(ua, axis=1, keepdims=True)
    nb = ub / np.linalg.norm(ub, axis=1, keepdims=True)
    parallax = float(
        np.median(np.degrees(np.arccos(np.clip(np.sum((na @ r_e.T) * nb, axis=1), -1.0, 1.0))))
    )
    (ra, ta), (rb, tb) = pose_a, pose_b
    rotation = rb @ ra.T
    translation = tb - rotation @ ta
    length = float(np.linalg.norm(translation))
    direction = translation / length if length > 0 else translation
    own = _sampson_px(_skew(t_e) @ r_e, ua, ub, focal)
    mapped = _sampson_px(_skew(direction) @ rotation, ua, ub, focal) if length > 0 else own * np.nan
    return {
        "a": a,
        "b": b,
        "inliers": int(np.count_nonzero(inlier)),
        "parallax_deg": parallax,
        "rotation_error_deg": _angle_deg(np.asarray(rotation @ r_e.T, np.float64)),
        "direction_error_deg": float(
            np.degrees(np.arccos(np.clip(float(direction @ t_e), -1.0, 1.0)))
        )
        if parallax >= MIN_PARALLAX_DEG and length > 0
        else float("nan"),
        "images_px": float(np.median(own)),  # the floor: the images' own best geometry
        "trajectory_px": float(np.median(mapped)),
        "turn_deg": _angle_deg(np.asarray(r_e, np.float64)),
    }


def triple(
    views: Views, a: int, b: int, c: int, poses: dict[int, tuple[F64, F64]]
) -> dict[str, float] | None:
    """Points triangulated from (a, b) at the trajectory's poses, projected into c [px]."""
    ia, ib = views.matches(a, b)
    jb, jc = views.matches(b, c)
    _, at_ab, at_bc = np.intersect1d(ib, jb, return_indices=True)
    if len(at_ab) < MIN_MATCHES:
        return None
    ua, ub = views.rays(a, ia[at_ab]), views.rays(b, ib[at_ab])
    xc = views.points[c][jc[at_bc]]
    (ra, ta), (rb, tb), (rc, tc) = poses[a], poses[b], poses[c]
    pa, pb = np.c_[ra, ta], np.c_[rb, tb]
    points = cv2.triangulatePoints(pa, pb, ua[:, :2].T.copy(), ub[:, :2].T.copy())
    with np.errstate(divide="ignore", invalid="ignore"):
        world = (points[:3] / points[3]).T
    in_c = world @ rc.T + tc
    front = (
        ((world @ ra.T + ta)[:, 2] > 0)
        & ((world @ rb.T + tb)[:, 2] > 0)
        & (in_c[:, 2] > 0)
        & np.all(np.isfinite(world), axis=1)
    )
    # A match with no parallax between a and b has no depth to carry into c.
    na = (ua / np.linalg.norm(ua, axis=1, keepdims=True)) @ ra
    nb = (ub / np.linalg.norm(ub, axis=1, keepdims=True)) @ rb
    angle = np.degrees(np.arccos(np.clip(np.sum(na * nb, axis=1), -1.0, 1.0)))
    use = front & (angle >= MIN_PARALLAX_DEG)
    if np.count_nonzero(use) < MIN_MATCHES // 2:
        return {
            "a": a,
            "b": b,
            "c": c,
            "points": float(len(at_ab)),
            "front_share": float(np.mean(front)),
            "px": float("nan"),
        }
    projected = in_c[use] @ views.matrix.T
    pixel = projected[:, :2] / projected[:, 2:3]
    error = np.linalg.norm(pixel - xc[use], axis=1)
    return {
        "a": a,
        "b": b,
        "c": c,
        "points": float(np.count_nonzero(use)),
        "front_share": float(np.mean(front)),
        "px": float(np.median(error)),
    }


@dataclass(slots=True)
class Evidence:
    """What the video itself says: the sampled frames' features and their matches.

    Independent of any trajectory, so one ``Evidence`` scores every trajectory that has a
    pose at the sampled times (the same run before and after a correction, for one).
    """

    video: str
    views: Views
    times: dict[int, float]  # sample -> timestamp
    rows: dict[int, int]  # sample -> row of the trajectory it was sampled from


def collect(run: str | Path, video: str | Path | None = None, every_s: float = 0.5) -> Evidence:
    """Decode and describe one frame per ``every_s`` of the run's posed stretch."""
    run = Path(run)
    meta = json.loads((run / "run.json").read_text())
    video = Path(video) if video is not None else Path(meta["video"])
    camera = meta["camera"]
    width, height = meta["processed"]
    matrix = np.array(
        [[camera["fx"], 0.0, camera["cx"]], [0.0, camera["fy"], camera["cy"]], [0.0, 0.0, 1.0]]
    )
    times = np.loadtxt(run / "trajectory.tum", ndmin=2)[:, 0]
    chosen: list[int] = []
    next_time = -math.inf
    for k, t in enumerate(times):
        if t >= next_time:
            chosen.append(k)
            next_time = t + every_s
    images = _decode(video, times[chosen], (int(width), int(height)))
    return Evidence(
        str(video),
        Views(images, matrix),
        {k: float(times[chosen[k]]) for k in images},
        {k: chosen[k] for k in images},
    )


def verify(
    run: str | Path,
    video: str | Path | None = None,
    *,
    every_s: float = 0.5,
) -> dict[str, Any]:
    """Score ``run``'s trajectory against its video; the result is also ``verify.json``."""
    run = Path(run)
    evidence = collect(run, video, every_s)
    _times, r_cw, t_cw = read_trajectory(run)
    poses = {k: (r_cw[row], t_cw[row]) for k, row in evidence.rows.items()}
    result = score(evidence, poses, every_s=every_s)
    (run / "verify.json").write_text(json.dumps(result, indent=1) + "\n")
    return result


def score(
    evidence: Evidence,
    poses: dict[int, tuple[F64, F64]],
    *,
    every_s: float = 0.5,
    gaps_s: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0),
    revisit_gap_s: float = 8.0,
    revisit_every_s: float = 2.0,
) -> dict[str, Any]:
    """The trajectory's poses (world -> camera, per sample) against the video's evidence."""
    views, sample_time = evidence.views, evidence.times
    matrix = views.matrix
    order = sorted(sample_time)
    by_gap: dict[str, list[dict[str, Any]]] = {}
    for gap in gaps_s:
        steps = max(1, round(gap / every_s))
        found = []
        for i, a in enumerate(order[:-steps]):
            b = order[i + steps]
            if sample_time[b] - sample_time[a] > 1.5 * gap + every_s:
                continue  # an unposed stretch between them
            measured = pair(views, a, b, poses[a], poses[b])
            if measured is not None:
                found.append(measured)
        by_gap[f"{gap:g}"] = found
    # Revisits are searched among every pair of a coarser sampling: the search is quadratic
    # (a 5-minute video at 0.5 s is 200 000 pairs and took 40 minutes), and the statistic it
    # feeds - the typical error where the camera returns - does not need every pair.
    coarse = order[:: max(1, round(revisit_every_s / every_s))]
    revisits = []
    for i, a in enumerate(coarse):
        for b in coarse[i + 1 :]:
            if sample_time[b] - sample_time[a] < revisit_gap_s or not views.related(a, b):
                continue
            measured = pair(views, a, b, poses[a], poses[b])
            if measured is not None:
                revisits.append(measured)
    triples = []
    for i in range(len(order) - 2):
        measured_triple = triple(views, order[i], order[i + 1], order[i + 2], poses)
        if measured_triple is not None:
            triples.append(measured_triple)
    # The loop error as the map shows it: points triangulated on the first visit (from the
    # revisited frame and its neighbour) projected into the second visit.  Unlike the
    # rotation of an essential matrix this does not degrade on a planar wall.
    transfers = []
    position = {k: i for i, k in enumerate(order)}
    for r in revisits:
        i = position[r["a"]]
        for neighbour in (i - 1, i + 1):
            if not 0 <= neighbour < len(order):
                continue
            moved = triple(views, order[neighbour], r["a"], r["b"], poses)
            if moved is not None and math.isfinite(moved["px"]):
                transfers.append(moved)
                break

    def summary(rows: list[dict[str, Any]]) -> dict[str, float]:
        if not rows:
            return {"pairs": 0}
        out: dict[str, float] = {"pairs": len(rows)}
        for key in ("rotation_error_deg", "direction_error_deg", "trajectory_px", "images_px"):
            values = np.array([r[key] for r in rows], np.float64)
            values = values[np.isfinite(values)]
            if values.size:
                out[f"{key}_p50"] = float(np.median(values))
                out[f"{key}_p90"] = float(np.percentile(values, 90))
        return out

    for rows in (*by_gap.values(), revisits):
        for r in rows:
            r["time_a"], r["time_b"] = sample_time[r["a"]], sample_time[r["b"]]
    scale_px = np.array([t["px"] for t in triples], np.float64)
    scale_px = scale_px[np.isfinite(scale_px)]
    result = {
        "video": evidence.video,
        "frames_sampled": len(order),
        "by_gap_s": {gap: summary(rows) for gap, rows in by_gap.items()},
        "revisits": summary(revisits),
        "triples": {
            "count": len(triples),
            "scored": int(scale_px.size),
            "px_p50": float(np.median(scale_px)) if scale_px.size else float("nan"),
            "px_p90": float(np.percentile(scale_px, 90)) if scale_px.size else float("nan"),
            "front_share_p50": float(np.median([t["front_share"] for t in triples]))
            if triples
            else float("nan"),
        },
        "revisit_transfer": {
            "count": len(transfers),
            "px_p50": float(np.median([t["px"] for t in transfers])) if transfers else float("nan"),
            "px_p90": float(np.percentile([t["px"] for t in transfers], 90))
            if transfers
            else float("nan"),
            # The same error as an angle at the camera: what fraction of the view it is.
            "deg_p50": float(
                np.degrees(np.arctan(np.median([t["px"] for t in transfers]) / matrix[0, 0]))
            )
            if transfers
            else float("nan"),
        },
        "pairs": {
            "by_gap_s": by_gap,
            "revisits": revisits,
            "triples": triples,
            "transfers": transfers,
        },
    }
    return result


def report(result: dict[str, Any]) -> str:
    lines = [
        f"external check: {result['frames_sampled']} frames re-matched with SIFT "
        f"({result['video']})",
        "  gap [s]  pairs  rotation err [deg]   direction err [deg]   epipolar err [px]"
        "   (images' own)",
    ]

    def row(name: str, s: dict[str, float]) -> str:
        if not s.get("pairs"):
            return f"  {name:>7}      0"

        def cell(key: str) -> str:
            if f"{key}_p50" not in s:
                return "       -        "
            return f"{s[f'{key}_p50']:7.2f} / {s[f'{key}_p90']:<7.2f}"

        return (
            f"  {name:>7}  {int(s['pairs']):5d}  {cell('rotation_error_deg')}    "
            f"{cell('direction_error_deg')}     {cell('trajectory_px')}   {cell('images_px')}"
        )

    for gap, s in result["by_gap_s"].items():
        lines.append(row(gap, s))
    lines.append(row("revisit", result["revisits"]))
    t = result["triples"]
    lines.append(
        f"  three-view (scale): {t['scored']} of {t['count']} triples scored, reprojection "
        f"p50 {t['px_p50']:.1f} px, p90 {t['px_p90']:.1f} px; points in front of all three "
        f"cameras {t['front_share_p50']:.2f}"
    )
    lines.append("  (p50 / p90; a correct trajectory reads near the images' own column)")
    v = result["revisit_transfer"]
    if v["count"]:
        lines.append(
            f"  revisit transfer: a point mapped on the first visit lands {v['px_p50']:.0f} px "
            f"(p90 {v['px_p90']:.0f} px, {v['deg_p50']:.1f} deg of view) from where the second "
            f"visit sees it  [{v['count']} revisits]"
        )
    else:
        lines.append("  revisit transfer: no revisit could be measured")
    return "\n".join(lines)
