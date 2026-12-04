"""Surface-fusion semantics: unknown/occupied/empty, visibility, duplicates, replay after moves."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sightline.frames import unpack_voxel_keys
from sightline.occupancy import (
    CellUpdate,
    EvidenceGrid,
    ray_update,
    surface_probability,
    voxel_keys,
)

H = 0.1
PARAMS: dict[str, Any] = dict(
    resolution=H,
    trunc_sigmas=3.0,
    max_sigma_voxels=8.0,
)


def _update(origin, ends, sigma=0.005) -> CellUpdate:  # type: ignore[no-untyped-def]
    ends = np.asarray(ends, float).reshape(-1, 3)
    return ray_update(origin, ends, np.full(len(ends), sigma), np.full(len(ends), 0.5), **PARAMS)


def _cell(point) -> int:  # type: ignore[no-untyped-def]
    return int(voxel_keys(np.asarray(point, float)[None], H)[0][0])


def _publish(grid: EvidenceGrid) -> dict[int, float]:
    vm = grid.publish(3.5)
    return dict(zip(vm.keys.tolist(), vm.log_odds.tolist(), strict=True))


def test_a_cell_holds_the_distance_at_its_centre() -> None:
    """Exact rays onto an oblique plane: the fused value is the centre's, counted once per ray.

    The surface is read back by interpolating between cell centres.  A band sample taken at
    the walking step that fell inside the cell (the previous rule) is the distance at some
    other point of it: the same rays then put the zero crossings 0.10 h rms off the plane
    (0.19 h with rays 1.3 h apart) and counted two steps per cell as two measurements.
    """
    from sightline.bench.view import surface_zero_crossings

    origin = np.array([0.3, 0.2, 0.1]) * H
    normal = np.array([-0.3, -0.1, 1.0]) / np.linalg.norm([-0.3, -0.1, 1.0])
    on_plane = np.array([0.0, 0.0, 20.37]) * H
    u = (np.arange(-5.0, 5.0, 0.25) + 0.137) * H
    gx, gy = np.meshgrid(u, u)
    directions = np.column_stack((gx.ravel(), gy.ravel(), np.full(gx.size, 20.37 * H)))
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    ranges = ((on_plane - origin) @ normal) / (directions @ normal)
    sigma = 0.5 * H
    update = ray_update(
        origin,
        origin + directions * ranges[:, None],
        np.full(ranges.size, sigma),
        np.full(ranges.size, 0.5),
        **PARAMS,
    )
    surface = update.weight > 0.0
    cells = unpack_voxel_keys(update.keys[surface])
    crossings, _, _ = surface_zero_crossings(
        cells,
        update.distance[surface].astype(np.float32),
        update.weight[surface].astype(np.float32),
        np.full(int(surface.sum()), 0.5, np.float32),
        H,
        10**8,
        1e9,
        vertices=False,
    )
    central = (np.abs(crossings[:, 0]) < 3 * H) & (np.abs(crossings[:, 1]) < 3 * H)
    assert central.sum() > 30
    off_plane = (crossings[central] - on_plane) @ normal / H
    assert off_plane.std() < 0.03 and abs(off_plane.mean()) < 0.03
    # One sample per ray and cell: 16 rays cross a cell here (4 x 4 at a quarter-cell pitch).
    centres = H * (cells + 0.5) - origin
    depth = np.linalg.norm(centres, axis=1)
    true = depth - ((on_plane - origin) @ normal) / ((centres / depth[:, None]) @ normal)
    near = np.abs(true) < 1.5 * H
    assert np.median(update.weight[surface][near]) == pytest.approx(16.0 * (H / sigma) ** 2)


def test_unknown_empty_and_occupied_are_distinct() -> None:
    u = _update([0.05, 0.05, 0.05], [[0.05, 0.05, 2.05]])
    grid = EvidenceGrid(H)
    grid.add(u)
    lookup = _publish(grid)
    assert lookup[_cell([0.05, 0.05, 2.05])] > 0.0  # endpoint: surface confirmed
    assert lookup[_cell([0.05, 0.05, 1.0])] < 0.0  # in front of the surface: observed empty
    assert _cell([3.0, 3.0, 3.0]) not in lookup  # never observed: unknown (absent)


def test_space_behind_the_band_stays_unknown() -> None:
    sigma = 0.05
    u = _update([0.05, 0.05, 0.05], [[0.05, 0.05, 2.05]], sigma=sigma)
    keys = set(u.keys.tolist())
    behind = {_cell([0.05, 0.05, z]) for z in (2.35, 2.55, 3.05)}
    assert behind.isdisjoint(keys)  # 2.05 + 3 sigma = 2.2 < 2.35


def test_conflicting_views_average_instead_of_cancelling() -> None:
    """Two views disagreeing by 4 sigma pull the fused surface between them, not to zero."""
    grid = EvidenceGrid(H)
    grid.add(_update([0.05, 0.05, 0.05], [[0.05, 0.05, 2.05]], sigma=0.05))
    grid.add(_update([0.05, 0.05, 0.05], [[0.05, 0.05, 2.25]], sigma=0.05))
    lookup = _publish(grid)
    key = _cell([0.05, 0.05, 2.15])  # between the two endpoint cells, inside both bands
    # The old log-odds model left this cell with only free votes (erased surface);
    # fused signed distances must keep it occupied.
    assert lookup[key] > 0.0


def test_repeated_agreeing_views_sharpen_the_posterior() -> None:
    grid = EvidenceGrid(H)
    for _ in range(5):
        grid.add(_update([0.05, 0.05, 0.05], [[0.05, 0.05, 2.05]]))
    lookup = _publish(grid)
    cell = _cell([0.05, 0.05, 2.05])
    assert lookup[cell] > 1.0  # five agreeing views: p > 0.73
    assert abs(lookup[cell]) <= 3.5  # never beyond the clamp by construction


def test_duplicate_rays_update_a_cell_once_per_batch() -> None:
    single = _update([0.05, 0.05, 0.05], [[0.05, 0.05, 2.05]])
    many = _update([0.05, 0.05, 0.05], [[0.05, 0.05, 2.05]] * 25)
    np.testing.assert_array_equal(single.keys, many.keys)
    np.testing.assert_allclose(single.distance, many.distance)
    # A ray passing through another ray's endpoint cell does not overwrite it within the batch.
    crossing = _update([0.05, 0.05, 0.05], [[0.05, 0.05, 1.05], [0.05, 0.05, 2.05]])
    near = _cell([0.05, 0.05, 1.05])
    assert crossing.hit[np.searchsorted(crossing.keys, near)]


def test_vague_endpoints_carry_no_evidence() -> None:
    assert _update([0, 0, 0], [[0, 0, 2.0]], sigma=1.0).keys.size == 0  # sigma > 8 voxels: skipped


def test_replay_after_geometry_moves_leaves_no_duplicate_wall() -> None:
    """Re-deriving a batch from original evidence at corrected poses replaces a surface."""
    rng = np.random.default_rng(0)
    wall = np.column_stack((rng.uniform(-1, 1, 400), rng.uniform(-1, 1, 400), np.full(400, 3.0)))
    committed = EvidenceGrid(H)
    committed.add(_update([0.0, 0.0, 0.0], wall))  # final batch
    # A provisional batch first estimated with a pose error of 0.5 along z ...
    stale = committed.copy()
    stale.add(_update([0.0, 0.0, -0.5], wall - [0, 0, 0.5]))
    # ... re-derived at the corrected pose: the published map is rebuilt from the committed copy.
    corrected = committed.copy()
    corrected.add(_update([0.0, 0.0, 0.0], wall))

    def occupied_z(grid: EvidenceGrid) -> list[int]:
        vm = grid.publish(3.5)
        return sorted(set(unpack_voxel_keys(vm.keys[vm.log_odds > 0])[:, 2].tolist()))

    def runs(zs: list[int]) -> int:
        return int(1 + np.count_nonzero(np.diff(np.asarray(zs)) > 1)) if zs else 0

    assert runs(occupied_z(stale)) == 2  # the stale estimate would show two walls
    assert runs(occupied_z(corrected)) == 1  # the replay shows one
    replay = EvidenceGrid(H)
    replay.add(_update([0.0, 0.0, 0.0], wall))
    replay.add(_update([0.0, 0.0, 0.0], wall))
    np.testing.assert_array_equal(replay.keys, corrected.keys)
    np.testing.assert_allclose(replay.distance, corrected.distance)
    vm_replay, vm_corrected = replay.publish(3.5), corrected.publish(3.5)
    np.testing.assert_allclose(vm_replay.log_odds, vm_corrected.log_odds)


def test_surface_probability_matches_the_gaussian_mass() -> None:
    """P equals the posterior Gaussian's mass over the cell, computed independently."""
    from math import erf, sqrt

    def ndtr(x: float) -> float:
        return 0.5 * (1.0 + erf(x / sqrt(2.0)))

    for distance, weight in ((0.0, 4.0), (0.07, 4.0), (0.1, 1.0), (-0.04, 25.0)):
        sigma = H / np.sqrt(weight)
        expected = ndtr((0.5 * H - distance) / sigma) - ndtr((-0.5 * H - distance) / sigma)
        got = float(surface_probability(np.array([distance]), np.array([weight]), H)[0])
        assert got == pytest.approx(max(expected, 0.0), abs=1e-9)
    # A surface far outside the cell has vanishing mass; zero weight carries none.
    p = surface_probability(np.array([0.0, 5.0, 0.0]), np.array([4.0, 4.0, 0.0]), H)
    assert 0.0 < p[0] < 1.0 and p[1] < 1e-12 and p[2] == 0.0


def test_grid_rejects_unsorted_updates() -> None:
    grid = EvidenceGrid(H)
    bad = CellUpdate(
        np.array([5, 2], np.int64),
        np.zeros(2),
        np.zeros(2),
        np.zeros(2, bool),
        np.zeros(2, bool),
        np.full(2, np.nan),
    )
    try:
        grid.add(bad)
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("unsorted keys must be rejected")


def test_correlated_batches_are_discounted_once_at_publication() -> None:
    """n equicorrelated batches carry the variance of 1 + (n-1) rho independent ones."""
    from sightline.occupancy import EvidenceGrid

    h, n, rho = 0.5, 5, 0.97
    distance = np.zeros(1)
    raw = np.full(1, 16.0)  # 4 independent samples' worth of information
    naive = EvidenceGrid(h)
    naive.keys = np.array([0])
    naive.distance, naive.weight = distance.copy(), raw.copy()
    naive.seen = np.array([n], np.uint32)
    naive.hits, naive.free = np.array([n], np.uint32), np.zeros(1, np.uint32)
    naive.intensity_sum = np.zeros(1)

    independent = naive.publish(clamp=8.0, batch_correlation=0.0)
    correlated = naive.publish(clamp=8.0, batch_correlation=rho)
    factor = 1.0 + (n - 1.0) * rho
    np.testing.assert_allclose(correlated.weight, independent.weight / factor, rtol=1e-6)
    # sigma grows by sqrt(factor): the posterior mass at the cell centre is
    # 2 ndtr(h / (2 sigma)) - 1 with sigma = h / sqrt(raw / factor) (independent math).
    from math import erf, sqrt

    sigma = h / np.sqrt(raw[0] / factor)
    mass = erf((0.5 * h) / (sigma * sqrt(2.0)))
    np.testing.assert_allclose(
        correlated.log_odds,
        np.log(mass / (1.0 - mass)),
        rtol=1e-5,
    )
    # ...and a single batch is unaffected (no correlation to account for).
    naive.seen = np.array([1], np.uint32)
    naive.hits = np.array([1], np.uint32)
    one = naive.publish(clamp=8.0, batch_correlation=rho)
    np.testing.assert_allclose(one.weight, raw.astype(np.float32), rtol=1e-6)


def test_surface_after_traversal_at_the_same_cell_is_not_poisoned() -> None:
    """A traversal-only cell carries D = 0 with W = 0; a later surface sample sets it.

    The weight, not the stored value, says the cell carries no surface.  ray_update
    normalises traversal-only NaN distances to 0.0 (``add`` rejects non-finite values),
    so the later weighted mean is the surface sample itself.
    """
    import numpy as np

    from sightline.occupancy import CellUpdate, EvidenceGrid

    grid = EvidenceGrid(0.5)
    key = np.array([0], np.int64)
    grid.add(
        CellUpdate(
            key,
            np.array([0.0]),
            np.array([0.0]),
            np.array([True]),
            np.array([False]),
            np.array([np.nan]),
        )
    )
    grid.add(
        CellUpdate(
            key,
            np.array([0.2]),
            np.array([4.0]),
            np.array([False]),
            np.array([True]),
            np.array([0.5]),
        )
    )
    published = grid.publish(clamp=8.0, batch_correlation=0.0)
    assert published.weight[0] == np.float32(4.0)
    assert np.isclose(float(published.distance[0]), 0.2, atol=1e-6)
    assert np.isfinite(published.log_odds).all()


def test_a_cell_more_batches_saw_through_than_saw_a_surface_in_is_published_empty() -> None:
    """One surface sample against one traversal stands; against two it is not a surface."""
    surface = _update([0.05, 0.05, 0.05], [[0.05, 0.05, 2.05]])
    through = _update([0.05, 0.05, 0.05], [[0.05, 0.05, 4.05]])
    key = _cell([0.05, 0.05, 2.05])
    grid = EvidenceGrid(H)
    grid.add(surface)
    grid.add(through)
    assert _publish(grid)[key] > 0.0
    grid.add(through)
    published = grid.publish(3.5)
    row = int(np.searchsorted(published.keys, key))
    assert published.weight[row] == 0.0 and published.distance[row] == 0.0
    assert published.log_odds[row] < 0.0
