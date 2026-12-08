"""Focal length from the video itself: the profile of a bundle adjustment's cost.

A wrong focal length cannot be absorbed by a rigid scene: the reconstruction is projectively
distorted, residuals grow, adjustment keeps correcting new keyframes and the path jitters
and drifts (on a test recording a 10 degree error in the assumed field of view doubled the
keyframe corrections).  The focal length is observable from the images when the camera
rotates and the scene has depth, so it is measured: a short pass maps the first
keyframes at a guess, then every pose (but the first) and every point is re-adjusted at a
series of focal lengths.  The robust cost over all observations has a minimum at the focal
length the images support; a parabola through the bracketing values places it.

The search is a continuation from the guess: each focal length starts from its neighbour's
solution with depths rescaled, in coarse steps until the cost has risen twice in a row, then
half steps around the minimum.  The profile is often V-shaped rather than parabolic, so the
vertex is only an interpolation inside the bracket; the profile itself is logged.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from .adjust import _linearize, problem_from_poses, solve_window
from .camera import Camera
from .map import Map
from .rigid import LOCAL_FRAME_ID, Rigid

FloatArray = npt.NDArray[np.float64]
TRUNCATION = 9.0  # (3 sigma)^2: beyond it an observation is an outlier at any focal length


@dataclass
class FocalEstimate:
    hfov_deg: float  # estimated horizontal field of view (NaN when not determined)
    determined: bool
    reason: str
    profile: list[tuple[float, float]] = field(default_factory=list)  # (hfov, cost)
    keyframes: int = 0
    points: int = 0
    observations: int = 0
    curvature: float = float("nan")  # d2 cost / d hfov^2 at the minimum (cost in sigma^2)
    medians: list[tuple[float, float]] = field(default_factory=list)  # (hfov, median px)


def undistorted(pixels: FloatArray, camera: Camera, k1: float) -> tuple[FloatArray, FloatArray]:
    """Pixels of the one-coefficient radial model ``x_d = x_u (1 + k1 r_u^2)`` (normalised
    coordinates) moved to the pinhole image, and the model's local stretch at each.

    The stretch is the geometric mean of the radial and tangential magnifications from the
    undistorted to the distorted image, ``sqrt((1 + 3 k1 r^2)(1 + k1 r^2))``: a residual of
    one pixel in the undistorted image is that many pixels in the original.
    """
    pixels = np.asarray(pixels, np.float64)
    if k1 == 0.0:
        return pixels, np.ones(len(pixels))
    import cv2

    K = camera.K
    points = cv2.undistortPoints(
        pixels.reshape(-1, 1, 2), K, np.array([k1, 0.0, 0.0, 0.0]), P=K
    ).reshape(-1, 2)
    xn = (points[:, 0] - camera.cx) / camera.fx
    yn = (points[:, 1] - camera.cy) / camera.fy
    r2 = xn * xn + yn * yn
    stretch = np.sqrt(np.clip((1.0 + 3.0 * k1 * r2) * (1.0 + k1 * r2), 1e-12, None))
    return np.asarray(points, np.float64), np.asarray(stretch, np.float64)


@dataclass
class LensEstimate:
    hfov_deg: float
    k1: float
    determined: bool
    reason: str
    profile: list[tuple[float, float, float]] = field(default_factory=list)  # (k1, hfov, cost)


def estimate_lens(
    the_map: Map,
    camera: Camera,
    sigma_px: float,
    *,
    k1_values: tuple[float, ...] = (-0.4, -0.3, -0.2, -0.1, 0.0, 0.1),
    max_keyframes: int = 100,
) -> tuple[FocalEstimate, LensEstimate]:
    """The field of view and one radial coefficient, jointly.

    For each ``k1`` the field of view is searched as :func:`estimate_focal` does (from the
    previous ``k1``'s answer), and the lowest cost of each profile - measured in the original
    image's pixels - is compared across ``k1``; a parabola through the bracket places it.
    A lens the pinhole model cannot represent (an FPV camera's bowed horizon) has no field
    of view that explains its images: the cost then falls with ``|k1|``.
    """
    profile: list[tuple[float, float, float]] = []
    estimates: dict[float, FocalEstimate] = {}

    def measure(k1: float, start: float | None) -> float | None:
        estimate = estimate_focal(
            the_map, camera, sigma_px, k1=k1, start_hfov=start, max_keyframes=max_keyframes
        )
        finite = [(h, c) for h, c in estimate.profile if np.isfinite(c)]
        if not finite:
            return None
        hfov, cost = min(finite, key=lambda item: item[1])
        if estimate.determined:
            hfov = estimate.hfov_deg
        estimates[k1] = estimate
        profile.append((k1, hfov, cost))
        return hfov

    # From k1 = 0 at the camera's own guess, outward to each side, each search starting at
    # its neighbour nearer zero.  Chaining from the most extreme k1 first carried a wrong
    # basin into every later search (synthetic, no distortion: k1 = -0.4 wandered to 123 deg
    # and k1 = 0 then ended at 133 instead of 70).
    origin = measure(0.0, None)
    for side in (
        sorted(k for k in k1_values if k < 0)[::-1],
        sorted(k for k in k1_values if k > 0),
    ):
        start, last = origin, (profile[-1][2] if profile else float("inf"))
        for k1 in side:
            start = measure(k1, start) or start
            # Outward while the cost falls: past its rise the profile only climbs (a pinhole
            # lens spent five of six searches confirming k1 = 0).
            if profile[-1][0] == k1 and profile[-1][2] > last:
                break
            last = profile[-1][2] if profile[-1][0] == k1 else last
    profile.sort()
    zero = estimates.get(0.0) or estimate_focal(
        the_map, camera, sigma_px, max_keyframes=max_keyframes
    )
    lens = LensEstimate(zero.hfov_deg, 0.0, zero.determined, zero.reason, profile)
    if len(profile) < 3:
        lens.reason = "the adjustment failed at most distortions"
        return zero, lens
    best = int(np.argmin([c for _, _, c in profile]))
    if best == 0 or best == len(profile) - 1:
        # The edge of the search: no interior minimum, so k1 is not measured; keep k1 = 0.
        lens.reason = f"no interior minimum over k1 (lowest at {profile[best][0]:+.2f})"
        return zero, lens
    if profile[best][0] == 0.0:
        # The pinhole explains the images best of every distortion tried: no lens to
        # measure.  A parabola through the neighbours of a V-shaped profile moved the apartment
        # video's answer to k1 = +0.024 and the focal length 2 deg with it - a combination under
        # which the room's height grew x3 in 100 s, where at k1 = 0 it held.
        lens.reason = "the pinhole explains the images best (k1 = 0)"
        lens.determined = zero.determined
        return zero, lens
    (k0, _h0, c0), (k_1, h1, c1), (k2, _h2, c2) = profile[best - 1 : best + 2]
    a = ((c2 - c1) / (k2 - k_1) - (c1 - c0) / (k_1 - k0)) / (k2 - k0)
    b = (c1 - c0) / (k_1 - k0) - a * (k0 + k_1)
    vertex = -b / (2.0 * a) if a > 0 else k_1
    k1 = float(np.clip(vertex, k0, k2))
    chosen = estimate_focal(
        the_map, camera, sigma_px, k1=k1, start_hfov=h1, max_keyframes=max_keyframes
    )
    if not chosen.determined:
        lens.reason = f"the field of view at k1 = {k1:+.3f} is not determined"
        return zero, lens
    return chosen, LensEstimate(
        chosen.hfov_deg, k1, True, "minimum of the adjusted cost over k1 and focal", profile
    )


def focal_from_hfov(width: int, hfov_deg: float) -> float:
    return (width / 2.0) / float(np.tan(np.radians(hfov_deg) / 2.0))


def estimate_focal(
    the_map: Map,
    camera: Camera,
    sigma_px: float,
    *,
    max_keyframes: int = 100,
    step_deg: float = 5.0,
    bounds: tuple[float, float] = (25.0, 140.0),
    k1: float = 0.0,
    start_hfov: float | None = None,
) -> FocalEstimate:
    """The horizontal field of view minimising the adjusted reprojection cost of the map.

    ``k1``: the radial distortion the observations are undistorted with first (the map was
    tracked on the distorted images); the residuals are measured back in the original
    image's pixels, so costs at different ``k1`` compare (see :func:`estimate_lens`).
    """
    kfs = [kf for kf in the_map.keyframes if kf.segment == 0]
    if len(kfs) < 8:
        return FocalEstimate(float("nan"), False, f"only {len(kfs)} keyframes")
    use = kfs[:: max(1, len(kfs) // max_keyframes)][:max_keyframes]
    landmarks = the_map.landmarks
    candidates = landmarks.ids[landmarks.segment == 0]
    position, ids, pixels = the_map.observations(use, candidates)
    unique, counts = np.unique(ids, return_counts=True)
    good = unique[counts >= 3]
    keep = np.isin(ids, good)
    position, ids = position[keep], ids[keep]
    pixels64 = pixels[keep].astype(np.float64)
    if good.size < 100:
        return FocalEstimate(float("nan"), False, f"only {good.size} points seen 3+ times")
    obs_point = np.searchsorted(good, ids)
    start = (
        start_hfov
        if start_hfov is not None
        else 2.0 * float(np.degrees(np.arctan(camera.width / (2.0 * camera.fx))))
    )
    # The keyframes' pixels in the decoded camera's frame of the *distorted* image: the trial
    # pass ran on the images as they are (the decoded camera's own intrinsics are a guess).
    fixed = np.zeros(len(use), bool)
    fixed[0] = True

    def solve(
        hfov: float, poses: list[Rigid], points: FloatArray
    ) -> tuple[float, list[Rigid], FloatArray, float]:
        """Adjust at one focal length: (cost, poses, points, median residual px).

        The cost is comparable across focal lengths: a truncated quadratic over every
        observation in units of the pixel noise, a gross one (or one of a point behind a
        camera) counting at the truncation.  The adjustment itself removes outliers, so they
        do not bend the solution.
        """
        f = focal_from_hfov(camera.width, hfov)
        cam = Camera(
            fx=f,
            fy=f * camera.fy / camera.fx,
            cx=camera.cx,
            cy=camera.cy,
            width=camera.width,
            height=camera.height,
        )
        observed, stretch = undistorted(pixels64, cam, k1)
        rotations = np.stack([p.R for p in poses])
        translations = np.stack([p.t for p in poses])
        depth = np.einsum("oij,oj->oi", rotations[position], points[obs_point])[:, 2]
        depth += translations[position][:, 2]
        behind = np.zeros(points.shape[0], bool)
        behind[obs_point[depth <= 1e-9]] = True
        if np.mean(behind) > 0.2:
            return float("inf"), poses, points, float("nan")
        point_kept = ~behind
        obs_kept = point_kept[obs_point]
        remap = np.cumsum(point_kept) - 1
        problem = problem_from_poses(
            poses,
            fixed,
            points[point_kept],
            position[obs_kept],
            remap[obs_point[obs_kept]],
            observed[obs_kept],
        )
        solution = solve_window(problem, cam, sigma_px, iterations=100, min_fixed=1)
        if not solution.accepted:
            return float("inf"), poses, points, float("nan")
        residual, _, _, z = _linearize(
            problem, solution.rotations, solution.translations, solution.points, cam, False
        )
        # Back in the original image's pixels (the noise lives there, not in the undistorted
        # image whose edges a barrel correction stretches).
        squared = np.sum(residual**2, axis=1) * stretch[obs_kept] ** 2 / sigma_px**2
        squared[z <= 0] = np.inf
        cost = float(np.sum(np.minimum(squared, TRUNCATION)))
        cost += TRUNCATION * float(np.count_nonzero(~obs_kept))
        out = points.copy()
        out[point_kept] = solution.points
        new_poses = [
            Rigid(LOCAL_FRAME_ID, p.target, solution.rotations[k], solution.translations[k])
            for k, p in enumerate(poses)
        ]
        return cost, new_poses, out, float(np.median(np.linalg.norm(residual, axis=1)))

    def rescaled(poses: list[Rigid], points: FloatArray, ratio: float) -> FloatArray:
        """Start for another focal length: depths in the first camera scale with f."""
        first = poses[0]
        local = points @ first.R.T + first.t
        local[:, 2] *= ratio
        return np.asarray((local - first.t) @ first.R, np.float64)

    profile: dict[float, float] = {}
    medians: dict[float, float] = {}
    states: dict[float, tuple[list[Rigid], FloatArray]] = {}

    def evaluate(hfov: float, start_from: float) -> float:
        poses, points = states[start_from]
        ratio = focal_from_hfov(camera.width, hfov) / focal_from_hfov(camera.width, start_from)
        value, poses, points, median = solve(hfov, poses, rescaled(poses, points, ratio))
        profile[hfov], medians[hfov] = value, median
        if np.isfinite(value):
            states[hfov] = (poses, points)
        return value

    cost, poses0, points0, median0 = solve(
        start, [kf.pose for kf in use], landmarks.means[landmarks.rows(good)].copy()
    )
    profile[start], medians[start] = cost, median0
    if np.isfinite(cost):
        states[start] = (poses0, points0)
    # Coarse continuation both ways from the guess; a direction ends after two rises in a row.
    for direction in (1.0, -1.0):
        hfov, lowest, rises = start, cost, 0
        while rises < 2 and hfov in states:
            nxt = hfov + direction * step_deg
            if not bounds[0] <= nxt <= bounds[1]:
                break
            value = evaluate(nxt, hfov)
            rises = rises + 1 if not value < lowest else 0
            lowest = min(lowest, value)
            hfov = nxt
    # Half steps on both sides of the coarse minimum.
    finite = {h: c for h, c in profile.items() if np.isfinite(c)}
    if finite:
        coarse = min(finite, key=lambda h: finite[h])
        for nxt in (coarse - step_deg / 2.0, coarse + step_deg / 2.0):
            if bounds[0] <= nxt <= bounds[1] and nxt not in profile and coarse in states:
                evaluate(nxt, coarse)
    ordered = sorted(profile.items())
    estimate = FocalEstimate(
        float("nan"), False, "", ordered, len(use), int(good.size), int(ids.size)
    )
    estimate.medians = sorted(medians.items())
    values = np.array([c for _, c in ordered])
    if np.isfinite(values).sum() < 3:
        estimate.reason = "the adjustment failed at most focal lengths"
        return estimate
    best = int(np.nanargmin(np.where(np.isfinite(values), values, np.nan)))
    if best == 0 or best == len(ordered) - 1:
        estimate.reason = "no interior minimum (bound of the search reached)"
        return estimate
    (h0, c0), (h1, c1), (h2, c2) = ordered[best - 1], ordered[best], ordered[best + 1]
    if not (np.isfinite(c0) and np.isfinite(c2)):
        estimate.reason = "the minimum is not bracketed"
        return estimate
    # Vertex of the parabola through the three points (any spacing), kept inside the bracket.
    a = ((c2 - c1) / (h2 - h1) - (c1 - c0) / (h1 - h0)) / (h2 - h0)
    b = (c1 - c0) / (h1 - h0) - a * (h0 + h1)
    vertex = -b / (2.0 * a) if a > 0 else h1
    estimate.hfov_deg = float(np.clip(vertex, h0, h2))
    estimate.curvature = float(2.0 * a)
    estimate.determined = True
    estimate.reason = "minimum of the adjusted reprojection cost"
    return estimate


__all__ = ["FocalEstimate", "LensEstimate", "estimate_focal", "estimate_lens", "focal_from_hfov"]
