"""Scale: what lets a starving map's new landmarks set the wrong depth, and the gate against it.

The mechanism: when tracked landmarks run out during a pan,
keyframes come a few frames apart with a baseline of a fraction of a percent of the scene
depth, posed on a dozen landmarks.  An error of such a pose's orientation or centre reads
as parallax common to every point its keyframe sees, so a whole batch of new landmarks
passes a pixel-noise depth gate together, all too near (or too far): the next poses are
fitted to them and the map's scale steps.  The gate must count the poses' own uncertainty.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from sightline import map as map_module
from sightline import triangulate
from sightline.camera import Camera
from sightline.map import Map
from sightline.motion import rotation_from_vector
from sightline.rigid import LOCAL_FRAME_ID, Rigid

F64 = npt.NDArray[np.float64]

CAM = Camera(fx=1000.0, fy=1000.0, cx=639.5, cy=359.5, width=1280, height=720)
SIGMA = 0.7


def _pose(index: int, rvec: F64, centre: F64) -> Rigid:
    r = rotation_from_vector(rvec)
    return Rigid(LOCAL_FRAME_ID, index, r, -r @ centre)


def _points(
    rng: np.random.Generator, n: int, depth: tuple[float, float], box: tuple[float, ...]
) -> F64:
    """Points whose image in a camera at the origin falls in the pixel ``box`` (u0, u1, v0, v1)."""
    z = rng.uniform(*depth, n)
    u = rng.uniform(box[0], box[1], n)
    v = rng.uniform(box[2], box[3], n)
    return np.column_stack(((u - CAM.cx) / CAM.fx * z, (v - CAM.cy) / CAM.fy * z, z))


def _seen(pose: Rigid, points: F64, rng: np.random.Generator) -> F64:
    return CAM.project(pose.apply(points)) + rng.normal(0.0, SIGMA, (points.shape[0], 2))


# ------------------------------------------------------------------------- the jacobian
def test_pose_jacobian_matches_finite_differences() -> None:
    rng = np.random.default_rng(0)
    seen = np.column_stack((rng.uniform(-2, 2, 20), rng.uniform(-1, 1, 20), rng.uniform(3, 9, 20)))
    analytic = triangulate.pose_jacobian(CAM, seen)
    step = 1e-6
    for k in range(6):
        delta = np.zeros(6)
        delta[k] = step
        r = rotation_from_vector(delta[:3])
        moved = seen @ r.T + delta[3:]
        numeric = (CAM.project(moved) - CAM.project(seen)) / step
        np.testing.assert_allclose(analytic[:, :, k], numeric, rtol=1e-4, atol=1e-3)


def test_zero_pose_covariance_leaves_the_estimate_and_gate_unchanged() -> None:
    rng = np.random.default_rng(1)
    points = _points(rng, 200, (4.0, 12.0), (50, 1230, 50, 670))
    poses = [
        _pose(i, np.array([0.0, 0.01 * i, 0.0]), np.array([0.15 * i, 0.0, 0.0])) for i in range(3)
    ]
    px = np.concatenate([_seen(p, points, rng) for p in poses])
    rot = np.concatenate([np.broadcast_to(p.R, (200, 3, 3)) for p in poses])
    trans = np.concatenate([np.broadcast_to(p.t, (200, 3)) for p in poses])
    owner = np.tile(np.arange(200), 3)
    plain = triangulate.estimate_points(
        CAM, px, rot, trans, owner, 200, SIGMA, max_relative_sigma=0.05
    )
    zero = triangulate.estimate_points(
        CAM,
        px,
        rot,
        trans,
        owner,
        200,
        SIGMA,
        max_relative_sigma=0.05,
        pose_covariances=np.zeros((owner.size, 6, 6)),
    )
    np.testing.assert_array_equal(plain.valid, zero.valid)
    np.testing.assert_allclose(
        plain.relative_sigma[plain.valid], zero.relative_sigma[zero.valid], rtol=1e-9
    )
    np.testing.assert_allclose(
        plain.covariances[plain.valid], zero.covariances[zero.valid], rtol=1e-9, atol=1e-15
    )


def test_the_covariance_with_pose_noise_matches_the_spread_it_predicts() -> None:
    """Monte Carlo: views whose actual poses scatter with the given covariance (and pixel
    noise) scatter the estimate as ``H^-1 (sum J^T C J) H^-1`` says; pixel noise alone
    would claim about half the spread here."""
    rng = np.random.default_rng(2)
    trials, n = 400, 5
    base = _points(rng, n, (9.0, 11.0), (300, 980, 150, 570))
    cov = np.diag([np.radians(0.05) ** 2] * 3 + [0.004**2] * 3)
    nominal = [_pose(i, np.zeros(3), np.array([0.6 * i, 0.0, 0.0])) for i in range(2)]
    px, rot, trans, owner = [], [], [], []
    for trial in range(trials):
        for pose in nominal:
            delta = rng.multivariate_normal(np.zeros(6), cov)
            r = rotation_from_vector(delta[:3])
            actual = Rigid(LOCAL_FRAME_ID, pose.target, r @ pose.R, r @ pose.t + delta[3:])
            px.append(_seen(actual, base, rng))
            rot.append(np.broadcast_to(pose.R, (n, 3, 3)))
            trans.append(np.broadcast_to(pose.t, (n, 3)))
            owner.append(trial * n + np.arange(n))
    obs = (np.concatenate(px), np.concatenate(rot), np.concatenate(trans), np.concatenate(owner))
    count = trials * n
    plain = triangulate.estimate_points(CAM, *obs, count, SIGMA)
    posed = triangulate.estimate_points(
        CAM, *obs, count, SIGMA, pose_covariances=np.broadcast_to(cov, (obs[3].size, 6, 6))
    )
    depth = posed.means[:, 2].reshape(trials, n)
    spread = depth.std(axis=0) / base[:, 2]
    predicted = np.sqrt(posed.covariances[:n, 2, 2]) / base[:, 2]
    pixel_only = np.sqrt(plain.covariances[:n, 2, 2]) / base[:, 2]
    np.testing.assert_allclose(spread, predicted, rtol=0.15)
    assert np.all(pixel_only < 0.75 * spread)


# ------------------------------------------------------------------ the starving map
def _starving_map(rng: np.random.Generator, error: F64) -> tuple[Map, npt.NDArray[np.int64], F64]:
    """A map whose two newest keyframes, 1 % of the depth apart, are posed on 14 landmarks.

    Two well posed keyframes (a 2 m baseline over 300 landmarks) start the segment; the newest
    two see only 14 of them, crowded in one image corner, plus 400 unmapped tracks of a wall at
    10 m.  The newest keyframe's pose carries ``error`` (rotation vector, rad): the kind of
    error a pose on so few, so crowded landmarks has.  Returns the map, the unmapped track ids
    and the wall points (truth).
    """
    m = Map()
    old = _points(rng, 300, (8.0, 12.0), (40, 1240, 40, 680))
    crowded = np.flatnonzero((CAM.project(old)[:, 0] < 320) & (CAM.project(old)[:, 1] < 200))[:14]
    assert crowded.size == 14
    old_ids = np.arange(300, dtype=np.int64)
    m.landmarks.insert(old_ids, old, np.broadcast_to(np.eye(3) * 1e-4, (300, 3, 3)).copy(), 0, 0)
    for index, centre in enumerate((np.array([-2.0, 0.0, 0.0]), np.array([-1.0, 0.0, 0.0]))):
        pose = _pose(index, np.zeros(3), centre)
        m.add_keyframe(index, pose, old_ids, _seen(pose, old, rng).astype(np.float32))
    wall = _points(rng, 400, (10.0, 10.0), (360, 1240, 230, 680))
    wall_ids = np.arange(1000, 1400, dtype=np.int64)
    ids = np.concatenate((old_ids[crowded], wall_ids))
    for index, (centre, rvec) in enumerate(
        ((np.zeros(3), np.zeros(3)), (np.array([0.1, 0.0, 0.0]), error)), start=2
    ):
        truth = _pose(index, np.zeros(3), centre)
        seen = np.concatenate((_seen(truth, old[crowded], rng), _seen(truth, wall, rng)))
        posed = _pose(index, rvec, centre)  # the estimate: true centre, rotation off by error
        m.add_keyframe(index, posed, ids, seen.astype(np.float32))
    return m, wall_ids, wall


def test_a_starving_keyframe_cannot_set_new_landmarks_depth() -> None:
    """A rotation error of the newest pose within its own uncertainty, along the baseline, adds
    parallax to every wall point at once: the pixel-noise gate (pose covariances zero) lets
    the whole batch in, ~30 % too near; counting the poses' uncertainty, the batch is not
    measured and stays tracks (to be triangulated when the baseline grows)."""
    rng = np.random.default_rng(3)
    # Turning the newest camera about y by 0.2 deg (about 1 sigma) moves every point's image
    # as if the camera had moved further right: the parallax reads ~1.3x the true 0.57 deg.
    m, wall_ids, wall = _starving_map(rng, np.array([0.0, np.radians(0.2), 0.0]))
    newest = m.keyframes[-1]
    sigma_rot = np.degrees(np.sqrt(m.pose_covariance(newest, CAM, SIGMA)[1, 1]))
    assert sigma_rot > 0.1  # the error is within the pose's own uncertainty (about y)

    def created(zero_pose: bool) -> F64:
        trial = Map()
        trial.keyframes, trial.landmarks = m.keyframes, _copy(m)
        if zero_pose:
            trial.pose_covariance = lambda *_: np.zeros((6, 6))  # type: ignore[method-assign]
        before = trial.landmarks.ids.copy()
        trial.triangulate(wall_ids, 20, CAM, SIGMA, 2, 0.1)
        new = np.setdiff1d(trial.landmarks.ids, before)
        est = trial.landmarks.means[trial.landmarks.rows(new)]
        return np.asarray(np.log(est[:, 2] / wall[np.searchsorted(wall_ids, new), 2]), np.float64)

    pixel_only = created(zero_pose=True)
    assert pixel_only.size > 200  # the batch passes the pixel-noise gate ...
    assert np.median(pixel_only) < -0.2  # ... all of it too near
    with_poses = created(zero_pose=False)
    assert with_poses.size < 0.1 * pixel_only.size


def test_a_well_posed_map_still_triangulates_unbiased() -> None:
    """Keyframes posed on many spread landmarks: the pose term costs (almost) nothing.

    Every pair of consecutive keyframes has the gate's parallax, so both the accumulated
    and the newest-pair gate would pass.
    """
    rng = np.random.default_rng(4)
    m = Map()
    old = _points(rng, 400, (8.0, 12.0), (40, 1240, 40, 680))
    old_ids = np.arange(400, dtype=np.int64)
    m.landmarks.insert(old_ids, old, np.broadcast_to(np.eye(3) * 1e-4, (400, 3, 3)).copy(), 0, 0)
    wall = _points(rng, 400, (10.0, 10.0), (40, 1240, 40, 680))
    wall_ids = np.arange(1000, 1400, dtype=np.int64)
    ids = np.concatenate((old_ids, wall_ids))
    for index in range(4):
        pose = _pose(index, np.array([0.0, 0.005 * index, 0.0]), np.array([0.0, 0.35 * index, 0.0]))
        seen = np.concatenate((_seen(pose, old, rng), _seen(pose, wall, rng)))
        m.add_keyframe(index, pose, ids, seen.astype(np.float32))
    created, _ = m.triangulate(wall_ids, 20, CAM, SIGMA, 2, 0.1)
    assert created > 0.95 * wall_ids.size
    est = m.landmarks.means[m.landmarks.rows(wall_ids)]
    # The batch is corrected by its measured cell bias (a random +/-2 % in one batch, zero
    # in expectation); the depth stays within the measurement's noise of the truth.
    assert abs(float(np.median(np.log(est[:, 2] / wall[:, 2])))) < 0.03


def test_parallax_accumulated_over_small_steps_maps_the_track() -> None:
    """A pan: keyframes a fraction of a degree apart, the track's accumulated parallax above
    the gate.  The track becomes a landmark at its true depth.

    A rule that also demanded parallax between the two newest keyframes refused every such
    track; the map starved in every pan and depth-prior points at a guessed depth set its
    scale (synthetic phone path: x0.65 across one pan, x1.09 once both were removed).
    """
    rng = np.random.default_rng(5)
    m = Map()
    old = _points(rng, 300, (8.0, 12.0), (40, 1240, 40, 680))
    old_ids = np.arange(300, dtype=np.int64)
    m.landmarks.insert(old_ids, old, np.broadcast_to(np.eye(3) * 1e-4, (300, 3, 3)).copy(), 0, 0)
    wall = _points(rng, 400, (10.0, 10.0), (40, 1240, 40, 680))
    wall_ids = np.arange(1000, 1400, dtype=np.int64)
    ids = np.concatenate((old_ids, wall_ids))
    for index in range(7):  # 0.05 per keyframe at depth 10: ~0.3 deg between neighbours
        pose = _pose(index, np.zeros(3), np.array([0.0, 0.05 * index, 0.0]))
        seen = np.concatenate((_seen(pose, old, rng), _seen(pose, wall, rng)))
        m.add_keyframe(index, pose, ids, seen.astype(np.float32))
    created, parallax = m.triangulate(wall_ids, 20, CAM, SIGMA, 2, 0.1)
    assert created > 0.5 * wall_ids.size and parallax >= 1.5
    rows = m.landmarks.rows(wall_ids)
    depth = m.landmarks.means[rows[rows >= 0], 2]
    assert abs(float(np.median(np.log(depth / 10.0)))) < 0.03


def _copy(m: Map):  # type: ignore[no-untyped-def]
    from copy import deepcopy

    return deepcopy(m.landmarks)


# ------------------------------------------------------------ the bounded final path
def _walk(frames: int, keyframes: list[int]) -> Map:
    """A camera moving 0.1 per frame along x and turning 0.1 deg per frame about y."""
    m = Map()
    ids = np.arange(5, dtype=np.int64)
    for frame in range(frames):
        pose = _pose(
            frame, np.array([0.0, np.radians(0.1) * frame, 0.0]), np.array([0.1 * frame, 0, 0])
        )
        if frame in keyframes:
            m.add_keyframe(frame, pose, ids, np.zeros((5, 2), np.float32))
        m.record(frame, pose)
    return m


def _speeds(path: dict[int, Rigid]) -> F64:
    centres = np.stack([path[f].origin_in_target() for f in sorted(path)])
    return np.asarray(np.linalg.norm(np.diff(centres, axis=0), axis=1), np.float64)


# ------------------------------------------------------ unconverged window adjustments
def test_a_landmark_the_window_cannot_determine_is_removed(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """A singular normal matrix is not "a landmark with a large error": the point is not
    determined by the window, so it leaves the map.  Keeping it with a sentinel covariance
    put points at 10^5-10^6 map units into the sparse output."""

    rng = np.random.default_rng(5)
    m = Map()
    points = _points(rng, 200, (8.0, 12.0), (60, 1220, 60, 660))
    ids = np.arange(200, dtype=np.int64)
    m.landmarks.insert(ids, points, np.broadcast_to(np.eye(3) * 1e-4, (200, 3, 3)).copy(), 0, 0)
    for index in range(6):
        pose = _pose(index, np.zeros(3), np.array([0.3 * index, 0.0, 0.0]))
        m.add_keyframe(index, pose, ids, CAM.project(pose.apply(points)).astype(np.float32))

    original = map_module._point_covariances

    def singular(problem, solution, camera, sigma_px):  # type: ignore[no-untyped-def]
        covariance = original(problem, solution, camera, sigma_px)
        covariance[0] = np.nan  # this point's information matrix was singular
        return covariance

    monkeypatch.setattr(map_module, "_point_covariances", singular)
    before = len(m.landmarks)
    report = m.adjust(CAM, SIGMA, 3, 3, 5)
    assert report is not None and report.accepted
    assert len(m.landmarks) == before - 1
    assert np.all(np.isfinite(m.landmarks.covariances))


def test_a_window_without_a_shared_gauge_anchors_on_its_own_oldest_keyframes(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """A window whose older keyframes observe none of its points has no gauge at all.

    The old fallback fixed the two nearest older keyframes even when they shared nothing, so
    the solver was free to choose any absolute scale and the damping regularised it: converged
    rescales of -33 % per window and landmark depths revised by 144 % (house video 1650s), a map
    that is not internally consistent.  The oldest free keyframes are held instead.
    """
    from sightline.adjust import solve_window as real

    rng = np.random.default_rng(5)
    m = Map()
    a = _points(rng, 120, (8.0, 12.0), (60, 1220, 60, 660))
    b = _points(rng, 120, (8.0, 12.0), (60, 1220, 60, 660))
    ids_a = np.arange(120, dtype=np.int64)
    ids_b = 200 + np.arange(120, dtype=np.int64)
    m.landmarks.insert(ids_a, a, np.broadcast_to(np.eye(3) * 1e-4, (120, 3, 3)).copy(), 0, 0)
    m.landmarks.insert(ids_b, b, np.broadcast_to(np.eye(3) * 1e-4, (120, 3, 3)).copy(), 0, 0)
    for index in range(6):
        pose = _pose(index, np.zeros(3), np.array([0.3 * index, 0.0, 0.0]))
        ids, points = (ids_a, a) if index < 3 else (ids_b, b)
        m.add_keyframe(index, pose, ids, CAM.project(pose.apply(points)).astype(np.float32))

    seen_free: list[np.ndarray] = []

    def recording(problem, camera, sigma_px, iterations):  # type: ignore[no-untyped-def]
        seen_free.append(problem.free.copy())
        return real(problem, camera, sigma_px, iterations=iterations)

    monkeypatch.setattr("sightline.map.solve_window", recording)
    before = m.keyframes[3].pose
    report = m.adjust(CAM, SIGMA, 3, 2, 5)
    assert report is not None and report.accepted
    # The newest keyframe is held as the tracker's anchor, leaving two free; the oldest of
    # them became the gauge, since no older keyframe observes its points.
    assert seen_free and int(seen_free[-1].sum()) == 1
    np.testing.assert_array_equal(m.keyframes[3].pose.t, before.t)


def test_a_solve_that_slides_the_newest_keyframe_holds_it_and_resolves(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """The newest keyframe is the tracker's anchor: a weak-direction slide is not applied.

    Its own batch shares few points with the gauge, so its translation along the weak
    direction is a near-null direction - the residuals barely change while it slides.  On a house
    video it moved 0.19 x the depth and associations fell 123 -> 20 -> 1.  The solve is
    repeated with the newest held instead.
    """
    from sightline.adjust import solve_window as real

    rng = np.random.default_rng(11)
    m = Map()
    points = _points(rng, 200, (8.0, 12.0), (60, 1220, 60, 660))
    ids = np.arange(200, dtype=np.int64)
    m.landmarks.insert(ids, points, np.broadcast_to(np.eye(3) * 1e-4, (200, 3, 3)).copy(), 0, 0)
    for index in range(6):
        pose = _pose(index, np.zeros(3), np.array([0.3 * index, 0.0, 0.0]))
        m.add_keyframe(index, pose, ids, CAM.project(pose.apply(points)).astype(np.float32))

    calls: list[np.ndarray] = []

    def sliding(problem, camera, sigma_px, iterations):  # type: ignore[no-untyped-def]
        solution = real(problem, camera, sigma_px, iterations=iterations)
        calls.append(problem.free.copy())
        if len(calls) == 1:
            # The first solve slides the newest camera by two map units (depth ~10).
            k = int(np.flatnonzero(problem.free)[-1])
            solution.translations[k] = solution.translations[k].copy()
            solution.translations[k][0] += 2.0
        return solution

    monkeypatch.setattr("sightline.map.solve_window", sliding)
    before = m.keyframes[5].pose.t.copy()
    report = m.adjust(CAM, SIGMA, 4, 2, 5)
    assert report is not None and report.accepted
    assert len(calls) == 2, "the sliding solve was not re-solved"
    assert int(calls[1].sum()) == int(calls[0].sum()) - 1  # the newest is held
    np.testing.assert_allclose(m.keyframes[5].pose.t, before, atol=1e-9)
