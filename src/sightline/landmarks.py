"""Struct-of-arrays landmark estimates, sorted by landmark (track) ID.

The store holds only *estimates*: the conditional Gaussian ``N(mean, covariance)``
and the number of keyframes that observed the landmark.  Original pixel
observations live in the estimator's per-frame track history, the single
source every refit and adjustment re-derives estimates from.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from .frames import LandmarkTable

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]


class LandmarkStore:
    """Mutable estimator-owned landmark state.  Never exposed directly to callers."""

    def __init__(self) -> None:
        self.ids: IntArray = np.empty(0, np.int64)
        self.means: FloatArray = np.empty((0, 3))
        self.covariances: FloatArray = np.empty((0, 3, 3))
        self.support: IntArray = np.empty(0, np.int64)
        # Segment (map fragment) each landmark was created in.  A loop-closure correction
        # moves a whole segment, so a landmark must follow the same similarity transform
        # as the keyframes that produced it.
        self.segment: IntArray = np.empty(0, np.int64)

    def __len__(self) -> int:
        return int(self.ids.size)

    def rows(self, ids: npt.ArrayLike) -> IntArray:
        """Row of each ID, -1 where absent."""
        query = np.asarray(ids, np.int64).reshape(-1)
        if self.ids.size == 0:
            return np.full(query.size, -1, np.int64)
        pos = np.minimum(np.searchsorted(self.ids, query), self.ids.size - 1)
        return np.where(self.ids[pos] == query, pos, -1).astype(np.int64)

    def contains(self, ids: npt.ArrayLike) -> BoolArray:
        return self.rows(ids) >= 0

    def insert(
        self,
        ids: npt.ArrayLike,
        means: npt.ArrayLike,
        covariances: npt.ArrayLike,
        support: npt.ArrayLike,
        segment: int,
    ) -> None:
        new_ids = np.asarray(ids, np.int64).reshape(-1)
        if new_ids.size == 0:
            return
        if np.unique(new_ids).size != new_ids.size or np.any(self.contains(new_ids)):
            raise ValueError("landmark IDs must be new and unique")
        new_means = np.asarray(means, np.float64).reshape(-1, 3)
        # A covariance is a property of a distribution: enforce exact symmetry once,
        # at the boundary, instead of trusting every producer.
        new_cov = np.asarray(covariances, np.float64).reshape(-1, 3, 3)
        new_cov = 0.5 * (new_cov + new_cov.transpose(0, 2, 1))
        new_support = np.asarray(support, np.int64).reshape(-1)
        if not (new_means.shape[0] == new_cov.shape[0] == new_support.size == new_ids.size):
            raise ValueError("one mean, covariance and support count per landmark")
        new_segment = np.full(new_ids.size, int(segment), np.int64)
        if not (np.all(np.isfinite(new_means)) and np.all(np.isfinite(new_cov))):
            raise ValueError("landmark estimates must be finite")
        order = np.argsort(np.concatenate((self.ids, new_ids)), kind="stable")
        self.ids = np.concatenate((self.ids, new_ids))[order]
        self.means = np.concatenate((self.means, new_means))[order]
        self.covariances = np.concatenate((self.covariances, new_cov))[order]
        self.support = np.concatenate((self.support, new_support))[order]
        self.segment = np.concatenate((self.segment, new_segment))[order]

    def update(self, rows: npt.ArrayLike, means: npt.ArrayLike, covariances: npt.ArrayLike) -> None:
        index = np.asarray(rows, np.int64).reshape(-1)
        values = np.asarray(means, np.float64).reshape(-1, 3)
        cov = np.asarray(covariances, np.float64).reshape(-1, 3, 3)
        if not (np.all(np.isfinite(values)) and np.all(np.isfinite(cov))):
            raise ValueError("landmark estimates must be finite")
        self.means[index] = values
        self.covariances[index] = cov

    def remove(self, ids: npt.ArrayLike) -> int:
        keep = ~np.isin(self.ids, np.asarray(ids, np.int64))
        removed = int(np.count_nonzero(~keep))
        self.ids, self.means = self.ids[keep], self.means[keep]
        self.covariances, self.support = self.covariances[keep], self.support[keep]
        self.segment = self.segment[keep]
        return removed

    def table(self) -> LandmarkTable:
        return LandmarkTable(
            ids=self.ids, means=self.means, covariances=self.covariances, support=self.support
        )


__all__ = ["LandmarkStore"]
