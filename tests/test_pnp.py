"""Covariance-aware PnP with a motion prior, on correspondences with a known pose."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest

from sightline import pnp
from sightline.camera import Camera
from sightline.motion import rotation_from_vector
from sightline.pnp import pnp_pose
from sightline.rigid import LOCAL_FRAME_ID, Rigid, rotation_angle_deg

F64 = npt.NDArray[np.float64]

CAM = Camera(fx=800.0, fy=800.0, cx=639.5, cy=359.5, width=1280, height=720)


def _solve(
    points: F64,
    covariances: F64,
    pixels: F64,
    frame_id: int,
    sigma_px: float,
    prior: pnp.PosePrior | None = None,
) -> pnp.PoseProposal:
    """PnP at the default gates (``[tracking]`` and ``[mapping] max_relative_sigma``)."""
    return pnp_pose(
        points,
        covariances,
        pixels,
        CAM,
        frame_id,
        sigma_px,
        min_inliers=12,
        pose_sigma_factor=2.0,
        max_relative_sigma=0.05,
        prior=prior,
    )


def _pose(i: int, rvec: list[float], centre: list[float]) -> Rigid:
    r = rotation_from_vector(rvec)
    return Rigid(source=LOCAL_FRAME_ID, target=i, R=r, t=-r @ np.asarray(centre, float))


def _scene(rng: np.random.Generator, n: int) -> F64:
    return np.column_stack((rng.uniform(-6, 6, n), rng.uniform(-3, 3, n), rng.uniform(6, 20, n)))


def _exact(n: int) -> F64:
    """Covariances of landmarks known (almost) exactly."""
    return np.tile(np.eye(3) * 1e-6, (n, 1, 1))


def test_pose_is_recovered_from_noisy_correspondences_with_outliers() -> None:
    rng = np.random.default_rng(6)
    points = _scene(rng, 300)
    truth = _pose(7, [0.05, -0.1, 0.02], [0.4, -0.2, 1.0])
    uv = CAM.project(truth.apply(points)) + rng.normal(0, 1.0, (300, 2))
    uv[:30] += rng.normal(0, 60, (30, 2))  # 10 % gross outliers
    proposal = _solve(points, _exact(300), uv, 7, 1.0)
    assert proposal.accepted, proposal.reason
    assert proposal.pose is not None and proposal.inliers is not None
    assert (proposal.pose.source, proposal.pose.target) == (LOCAL_FRAME_ID, 7)
    np.testing.assert_allclose(
        proposal.pose.origin_in_target(), truth.origin_in_target(), atol=0.02
    )
    assert rotation_angle_deg(proposal.pose.R @ truth.R.T) < 0.05
    assert proposal.inliers[30:].mean() > 0.97 and proposal.inliers[:30].mean() < 0.2
    assert proposal.mahalanobis2 is not None and proposal.mahalanobis2.shape == (300,)
    assert proposal.image_sigma_px < 2.0 and proposal.prior_share == 0.0
    assert proposal.median_depth == pytest.approx(
        float(np.median(truth.apply(points)[proposal.inliers, 2])), rel=1e-3
    )


def test_landmark_uncertainty_widens_the_gate_it_is_judged_by() -> None:
    """A vague landmark reprojects with more than pixel noise and is not called an outlier."""
    rng = np.random.default_rng(7)
    points = _scene(rng, 200)
    truth = _pose(3, [0.02, 0.05, 0.0], [0.3, 0.0, 0.5])
    moved = points.copy()
    moved[:20] += rng.normal(0.0, 0.1, (20, 3))  # 0.1 units off, i.e. ~4-13 px
    covariances = _exact(200)
    uv = CAM.project(truth.apply(points)) + rng.normal(0, 0.5, (200, 2))
    exact = _solve(moved, covariances, uv, 3, 0.5)
    covariances[:20] = np.eye(3) * 0.1**2
    honest = _solve(moved, covariances, uv, 3, 0.5)
    assert exact.inliers is not None and honest.inliers is not None
    assert exact.inliers[:20].mean() < 0.3 and honest.inliers[:20].mean() > 0.9


def test_partial_coverage_is_accepted_and_degenerate_geometry_refused() -> None:
    """A measurement is valid if it determines what it measures.

    Inliers covering part of the image determine the pose *at their observations*; what the
    unobserved directions owe the map is the translation test (camera-centre sigma against
    the map's own relative precision).  Collinear observations determine nothing.
    """
    rng = np.random.default_rng(3)
    for box in ([640, 1280, 0, 720], [0, 200, 0, 120]):  # right half; one corner
        pixels = rng.uniform(box[0], box[1], (60, 2))
        points = CAM.backproject(pixels, rng.uniform(3.0, 12.0, 60))
        uv = CAM.project(points) + rng.normal(0, 0.3, (60, 2))
        proposal = _solve(points, _exact(60), uv, 1, 1.0)
        assert proposal.accepted, (box, proposal.reason)
    line = np.column_stack((np.linspace(0, 1280, 60), np.full(60, 360.0)))
    points = CAM.backproject(line, np.full(60, 8.0))
    uv = CAM.project(points) + rng.normal(0, 0.3, (60, 2))
    assert not _solve(points, _exact(60), uv, 1, 1.0).accepted


def test_too_few_associations_and_mismatched_inputs() -> None:
    rng = np.random.default_rng(8)
    points = _scene(rng, 8)
    uv = CAM.project(points)
    proposal = _solve(points, _exact(8), uv, 1, 1.0)
    assert not proposal.accepted and proposal.reason == "too few associations"
    with pytest.raises(ValueError):
        _solve(points, _exact(7), uv, 1, 1.0)


def _distant_scene(rng: np.random.Generator, n: int = 500) -> tuple[F64, F64]:
    """A rotated view of very distant points: translation is not observable."""
    xy = np.column_stack((rng.uniform(-40, 40, n), rng.uniform(-25, 25, n)))
    points = np.column_stack((xy, np.full(n, 1000.0)))
    truth = Rigid(LOCAL_FRAME_ID, 7, rotation_from_vector(np.array([0.0, 0.02, 0.0])), np.zeros(3))
    return points, CAM.project(truth.apply(points)) + rng.normal(0, 0.5, (n, 2))


def test_prior_makes_an_unobservable_pose_a_bounded_map_estimate() -> None:
    """A distant, rotating view leaves translation undetermined; the prior bounds it.

    Without a prior the image alone cannot pick a translation.  With a prior whose width is
    the motion model's measured error, the pose becomes a maximum a posteriori estimate:
    accepted, and never further from the prior than the prior's own sigma.  A prior too wide
    to bound the unobservable direction is refused.
    """
    rng = np.random.default_rng(12)
    points, uv = _distant_scene(rng)
    cov = _exact(points.shape[0])
    alone = _solve(points, cov, uv, 7, 1.0)
    assert not alone.accepted and alone.weakest_rotation_share < 0.01
    identity = Rigid(source=LOCAL_FRAME_ID, target=7, R=np.eye(3), t=np.zeros(3))
    tight = pnp.PosePrior(identity, rotation_sigma=1e-3, centre_sigma=0.05)
    bounded = _solve(points, cov, uv, 7, 1.0, tight)
    assert bounded.accepted and bounded.pose is not None
    assert bounded.image_sigma_px < 1.0 and 0.0 < bounded.prior_share < 0.01
    offset = bounded.pose.origin_in_target() - identity.origin_in_target()
    assert float(np.linalg.norm(offset)) <= 3.0 * tight.centre_sigma
    wide = pnp.PosePrior(identity, rotation_sigma=0.2, centre_sigma=1000.0)
    refused = _solve(points, cov, uv, 7, 1.0, wide)
    assert not refused.accepted and refused.weakest_rotation_share < 0.01
    with pytest.raises(ValueError):
        pnp.PosePrior(identity, rotation_sigma=0.0, centre_sigma=1.0)


def test_pose_acceptance_does_not_depend_on_the_map_origin() -> None:
    """The translation gate asks where the camera *centre* is, which no gauge changes."""
    rng = np.random.default_rng(13)
    points = _scene(rng, 60)
    truth = _pose(7, [0.05, -0.1, 0.02], [0.4, -0.2, 1.0])
    uv = CAM.project(truth.apply(points)) + rng.normal(0.0, 1.0, (60, 2))
    results = []
    for shift in (np.zeros(3), np.array([5719.0, 1715.7, -2859.5])):
        proposal = _solve(points + shift, _exact(60), uv, 7, 1.0)
        assert proposal.accepted, proposal.reason
        assert proposal.pose is not None
        results.append((proposal.pose.origin_in_target() - shift, proposal.image_sigma_px))
    np.testing.assert_allclose(results[1][0], results[0][0], atol=1e-6)
    np.testing.assert_allclose(results[1][1], results[0][1], rtol=1e-3)


def test_loose_prior_does_not_move_a_well_determined_pose() -> None:
    rng = np.random.default_rng(13)
    points = _scene(rng, 300)
    truth = _pose(7, [0.05, -0.1, 0.02], [0.4, -0.2, 1.0])
    uv = CAM.project(truth.apply(points)) + rng.normal(0, 0.5, (300, 2))
    prior = pnp.PosePrior(_pose(7, [0, 0, 0], [0, 0, 0]), 0.2, 5.0)
    plain = _solve(points, _exact(300), uv, 7, 1.0)
    with_prior = _solve(points, _exact(300), uv, 7, 1.0, prior)
    assert plain.accepted and with_prior.accepted
    assert plain.pose is not None and with_prior.pose is not None
    assert with_prior.prior_share < 1e-3
    np.testing.assert_allclose(
        with_prior.pose.origin_in_target(), plain.pose.origin_in_target(), atol=1e-3
    )
