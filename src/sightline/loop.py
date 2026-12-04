"""Image-verified segment alignment: place map fragments where the images say they are.

A tracking loss splits the run into segments.  A new segment is placed by a prior (the
motion model for its pose, scene-depth continuity for its unit), not by a measurement.
This module recovers the measurement from the images themselves:

* :func:`extract_features` keeps a small thumbnail and ORB keypoints/descriptors per
  keyframe (no full images), so a revisit check works after the run without re-decoding.
* :class:`Vocabulary` and :func:`bow_scores` recognise places: a bag of binary words
  (DBoW2's model) learnt from the run's own keyframes.
* :func:`verify_link` matches two keyframes and returns their relative rotation and
  translation direction if the pair passes cheirality, inlier and parallax gates - the
  same independent two-view evidence the estimator trusts at bootstrap.
* :func:`find_links` finds such pairs among the admissible ones (another segment, or the
  same segment with no track in common): bag-of-words seeds, then expansion along the
  runs of consecutive keyframes a revisit consists of.
* :func:`measure_similarity` measures a revisit's full similarity - scale included - from
  the landmarks both keyframes observe (ORB-SLAM's ComputeSim3): the loop edge of the pose
  graph (:mod:`sightline.posegraph`).
* :func:`solve_alignment` registers each segment to the first by a similarity transform:
  rotation by consensus of the per-link measurements, scale and offset by a linear
  fit of the link directions, with no dependence on the bridged placement.

A link measures a rotation and a unit direction; the essential matrix carries no scale.
Through directions alone a segment's scale is observable only between several distinct
viewpoints on both sides.  The landmarks the two keyframes of a link both observe measure
it directly (Horn / ORB-SLAM's Sim(3) from matched map points): the same physical point in
both segments' coordinates.  Both kinds of evidence enter one linear fit, and the scale is
used only when that fit's own residuals determine it (``loop_max_scale_sigma``).
:func:`predict_link` states the convention once.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace

import cv2
import numpy as np
import numpy.typing as npt
import scipy.sparse as scipy_sparse
from scipy.stats import chi2

from . import posegraph, triangulate
from .camera import Camera
from .frames import GATE_CONFIDENCE, Config
from .rigid import skew

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]
Image = npt.NDArray[np.uint8]

Similarity = tuple[FloatArray, float, FloatArray]  # (Q, s, tau): X' = s Q X + tau
IDENTITY: Similarity = (np.eye(3), 1.0, np.zeros(3))
_THUMB = (32, 18)


# Nearest/second-nearest descriptor distance ratio (Lowe, IJCV 2004, sec. 7.1): at 0.8 the
# test removes 90 % of false matches while discarding under 5 % of correct ones - measured
# there on SIFT, used unchanged for ORB by ORB-SLAM's relocalisation and loop matching.
LOWE_RATIO = 0.8


def ratio_matches(pairs: Sequence[Sequence[cv2.DMatch]]) -> list[cv2.DMatch]:
    """The best match of every k=2 query that passes Lowe's ratio test."""
    return [p[0] for p in pairs if len(p) == 2 and p[0].distance < LOWE_RATIO * p[1].distance]


@dataclass(frozen=True, slots=True)
class KeyframeFeatures:
    """Compact image evidence of one keyframe: a thumbnail and ORB features."""

    keypoints: FloatArray  # (N, 2) pixel coordinates, right/down
    descriptors: npt.NDArray[np.uint8]  # (N, 32)
    thumbnail: FloatArray  # (_THUMB[1] * _THUMB[0],) zero mean, unit norm


@dataclass(frozen=True, slots=True)
class ImageLink:
    """One image-verified relative pose between two keyframes.

    ``X_b = rotation X_a + s direction`` for an unknown baseline ``s > 0``: with camera
    poses ``X_C = R (X - c)`` that is ``rotation = R_b R_a^T`` and ``direction = R_b (c_a -
    c_b) / |c_a - c_b|``, a unit vector in frame ``b`` (see :func:`predict_link`).
    """

    a: int  # frame id
    b: int  # frame id
    rotation: FloatArray
    direction: FloatArray
    inliers: int
    parallax_px: float
    # (n, 2) verified inlier matches: indices into a's and b's KeyframeFeatures keypoints
    matches: npt.NDArray[np.int64] = field(default_factory=lambda: np.zeros((0, 2), np.int64))


@dataclass(frozen=True, slots=True)
class TwoView:
    """A verified relative pose and its inlier matches (convention of :class:`ImageLink`)."""

    rotation: FloatArray
    direction: FloatArray
    parallax_px: float
    points_a: FloatArray  # (n, 2) inlier pixels in image a
    points_b: FloatArray  # (n, 2) the same points in image b
    matches: npt.NDArray[np.int64]  # (n, 2) their keypoint indices in a and in b

    @property
    def inliers(self) -> int:
        return int(self.points_a.shape[0])


@dataclass(frozen=True, slots=True)
class LandmarkPairs:
    """The landmarks both keyframes of one link observe: one physical point, two segments.

    ``points_a`` are in the coordinates of keyframe ``a``'s segment, ``points_b`` in those of
    keyframe ``b``'s; row ``i`` of each is the same point (matched by the descriptors of the
    keyframes' own tracked points).
    """

    points_a: FloatArray  # (n, 3)
    points_b: FloatArray  # (n, 3)

    @classmethod
    def empty(cls) -> LandmarkPairs:
        return cls(np.zeros((0, 3)), np.zeros((0, 3)))


@dataclass(frozen=True, slots=True)
class Alignment:
    """Similarity transform of every segment into the gauge (first) segment's coordinates."""

    transforms: dict[int, Similarity]
    measured: frozenset[int]  # placed by links; every other segment inherits its predecessor's
    inliers: BoolArray  # per link: agrees with the registration of its segments
    # Last registration attempt of each segment: (links into the registered set, links
    # agreeing with the fit, sigma of log s); NaN sigma when no model was found.
    attempts: dict[int, tuple[int, int, float]]


def thumbnail(image: Image) -> FloatArray:
    """Zero-mean, unit-norm grey thumbnail: the place-recognition shortlist signature."""
    small = cv2.resize(image, _THUMB, interpolation=cv2.INTER_AREA).astype(np.float64).ravel()
    small -= small.mean()
    return small / max(float(np.linalg.norm(small)), 1e-9)


def extract_features(image: Image, config: Config) -> KeyframeFeatures:
    """Thumbnail and ORB features of one keyframe image (uint8 grey).

    Keypoints are returned where the feature is in the image.  OpenCV reports a keypoint
    found at ``x`` on pyramid level ``l`` as ``s^l x`` (``s`` the scale factor).  The level
    is the image resized to ``round(W / s^l)`` columns with pixel *centres* aligned, so the
    feature is at ``(x + 1/2) W / round(W / s^l) - 1/2``: half a level pixel further on.
    Measured at 1920x1080 by mirroring an image (a feature at ``x`` must reappear at
    ``W - 1 - x``): the two reports miss each other by 0.2 px on level 1, 0.92 on levels
    2-4 and 2.0 on levels 6-7; corrected, by 0.000 on every level.  Between two views at
    different scales - a revisit from another distance, which is what these features are
    for - the raw positions disagree by 0.2-0.5 px in one direction, against a one-pixel
    verification gate.
    """
    orb = cv2.ORB_create(nfeatures=int(config.loop_features))  # type: ignore[attr-defined]
    keypoints, descriptors = orb.detectAndCompute(image, None)
    if keypoints:
        points = np.array([kp.pt for kp in keypoints], np.float64).reshape(-1, 2)
        level_scale = orb.getScaleFactor() ** np.array([kp.octave for kp in keypoints], float)
        for axis, extent in enumerate((image.shape[1], image.shape[0])):
            level_extent = np.rint(extent / level_scale)
            points[:, axis] = (points[:, axis] / level_scale + 0.5) * extent / level_extent - 0.5
        desc = np.asarray(descriptors, np.uint8).reshape(-1, 32)
    else:
        points = np.zeros((0, 2), np.float64)
        desc = np.zeros((0, 32), np.uint8)
    return KeyframeFeatures(points, desc, thumbnail(image))


def _hamming_nearest(
    descriptors: npt.NDArray[np.uint8], words: npt.NDArray[np.uint8]
) -> npt.NDArray[np.int64]:
    """Index of the nearest word (Hamming) of every descriptor."""
    nearest = np.zeros(descriptors.shape[0], np.int64)
    if descriptors.shape[0] == 0:
        return nearest
    for match in cv2.BFMatcher(cv2.NORM_HAMMING).match(descriptors, words):
        nearest[match.queryIdx] = match.trainIdx
    return nearest


@dataclass(frozen=True, slots=True)
class Vocabulary:
    """Binary visual words: k-majority centres of ORB descriptors (DBoW2's model, one level).

    Learnt from the run's own keyframes, so every word is a pattern the recording contains.
    On a test recording 4,096 words rank the true partner of a revisit (COLMAP-verified pairs) at
    p50 11 of ~700 keyframes, against 130 for a 32x18 grey thumbnail; 16,384 words reach 9
    at twice the cost.
    """

    words: npt.NDArray[np.uint8]  # (K, 32)

    def histogram(self, descriptors: npt.NDArray[np.uint8]) -> FloatArray:
        """Word counts of one image, ``(K,)``."""
        return np.bincount(
            _hamming_nearest(descriptors, self.words), minlength=self.words.shape[0]
        ).astype(np.float64)


def train_vocabulary(
    descriptors: npt.NDArray[np.uint8], size: int, *, iterations: int = 8, seed: int = 0
) -> Vocabulary:
    """k-majority clustering (Grana et al. 2013): Hamming assignment, per-bit majority vote.

    At most 300,000 descriptors are clustered; the result is deterministic for a seed.
    """
    rng = np.random.default_rng(seed)
    sample = descriptors
    if sample.shape[0] > 300_000:
        sample = sample[rng.choice(sample.shape[0], 300_000, replace=False)]
    size = min(int(size), sample.shape[0])
    words = sample[rng.choice(sample.shape[0], size, replace=False)].copy()
    bits = np.unpackbits(sample, axis=1).astype(np.float64)
    for _ in range(iterations):
        label = _hamming_nearest(sample, words)
        members = scipy_sparse.csr_matrix(
            (np.ones(label.size), (label, np.arange(label.size))), shape=(size, label.size)
        )
        counts = np.asarray(members.sum(axis=1)).ravel()
        ones = np.asarray(members @ bits)
        alive = counts > 0
        words[alive] = np.packbits(ones[alive] * 2.0 > counts[alive, None], axis=1)
    return Vocabulary(words)


def bow_scores(tf: FloatArray, rows: Sequence[int] | None = None) -> FloatArray:
    """DBoW2 L1 similarity of tf-idf word vectors (Galvez-Lopez & Tardos 2012).

    ``tf``: ``(n, K)`` word counts, one image per row.  Returns the ``(len(rows), n)`` scores
    of ``rows`` (default: all) against every image.

    ``s(a, b) = 1 - |v_a - v_b|_1 / 2`` for L1-normalised vectors, which equals
    ``sum_w min(v_a, v_b)``: 1 for identical images, 0 for images sharing no word.  The
    inverse document frequency is the images' own, ``log(n / n_w)``.
    """
    count = tf.shape[0]
    idf = np.log(count / np.maximum(np.count_nonzero(tf > 0, axis=0), 1))
    vectors = tf / np.maximum(tf.sum(axis=1, keepdims=True), 1.0) * idf
    vectors /= np.maximum(vectors.sum(axis=1, keepdims=True), 1e-300)
    chosen = range(count) if rows is None else rows
    return np.stack([np.minimum(vectors[i], vectors).sum(axis=1) for i in chosen])


def umeyama(source: FloatArray, target: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Least-squares similarity ``target ~ s R source + t`` (Umeyama 1991), batched.

    ``source``, ``target``: ``(..., k, 3)``.  Returns ``(R (..., 3, 3), t (..., 3), s (...))``;
    a degenerate set (collinear, coincident) gives a zero scale.
    """
    mean_s = source.mean(axis=-2)
    mean_t = target.mean(axis=-2)
    xs = source - mean_s[..., None, :]
    xt = target - mean_t[..., None, :]
    count = source.shape[-2]
    variance = np.sum(xs**2, axis=(-1, -2)) / count
    U, D, Vt = np.linalg.svd(np.einsum("...ki,...kj->...ij", xt, xs) / count)
    sign = np.where(np.linalg.det(U) * np.linalg.det(Vt) < 0.0, -1.0, 1.0)
    E = np.ones((*sign.shape, 3))
    E[..., 2] = sign
    R = np.einsum("...ij,...j,...jk->...ik", U, E, Vt)
    scale = np.where(variance > 1e-300, np.sum(D * E, axis=-1) / np.maximum(variance, 1e-300), 0.0)
    t = mean_t - scale[..., None] * np.einsum("...ij,...j->...i", R, mean_s)
    return R, t, scale


@dataclass(frozen=True, slots=True)
class LoopMeasurement:
    """A revisit's similarity, camera-``a`` to camera-``b`` coordinates, from shared points.

    ``X_b = scale R X_a + t``.  ``information`` is that of a left perturbation
    ``exp(delta) Z`` in :mod:`sightline.posegraph`'s tangent order ``(upsilon, omega,
    sigma)``: the Gauss-Newton matrix of the inliers' Mahalanobis residuals over the
    a-posteriori variance factor, so it states the precision the inliers achieved.
    """

    rotation: FloatArray  # (3, 3)
    translation: FloatArray  # (3,)
    scale: float
    information: FloatArray  # (7, 7)
    inliers: BoolArray  # (n,) which of the input pairs agree with the similarity
    variance_factor: float  # residuals over what the point covariances claim (1 = honest)

    def with_scale_variance(self, variance: float) -> LoopMeasurement:
        """The same measurement with ``variance`` added to its log scale.

        For an error all its points share, which their own covariances cannot contain.
        """
        covariance = np.linalg.inv(self.information)
        covariance[6, 6] += variance
        return replace(self, information=np.linalg.inv(covariance))

    def in_units(self, a: float, b: float) -> LoopMeasurement:
        """The same measurement after the cameras' units changed: new = ``a`` x old, ``b`` x old."""
        per_length = np.diag([1.0 / b] * 3 + [1.0] * 4)  # the tangent's translation is in b's unit
        return replace(
            self,
            translation=b * self.translation,
            scale=self.scale * b / a,
            information=per_length @ self.information @ per_length,
        )


_CHI2_3DOF_MEDIAN = float(chi2.ppf(0.5, 3))  # 2.366
_CHI2_3DOF_99 = float(chi2.ppf(GATE_CONFIDENCE, 3))  # 11.345, the gates' significance


def _mahalanobis(
    points_a: FloatArray,
    cov_a: FloatArray,
    points_b: FloatArray,
    cov_b: FloatArray,
    R: FloatArray,
    t: FloatArray,
    s: FloatArray,
) -> FloatArray:
    """``(h, n)`` squared Mahalanobis residuals of ``X_b - Z X_a`` for ``h`` hypotheses,
    with the covariance of the difference ``C_b + s^2 R C_a R^T``."""
    residual = points_b[None] - (
        s[:, None, None] * np.einsum("hij,nj->hni", R, points_a) + t[:, None]
    )
    covariance = cov_b[None] + (s**2)[:, None, None, None] * np.einsum(
        "hij,njk,hlk->hnil", R, cov_a, R
    )
    solved = np.linalg.solve(covariance, residual[..., None])[..., 0]
    return np.asarray(np.einsum("hni,hni->hn", residual, solved), np.float64)


def measure_similarity(
    points_a: FloatArray,
    cov_a: FloatArray,
    points_b: FloatArray,
    cov_b: FloatArray,
    config: Config,
    seed: int = 0,
    *,
    total: bool = True,
) -> LoopMeasurement | None:
    """Similarity between two keyframes from 3-D point pairs in their camera coordinates.

    Each pair is one physical point reconstructed twice, once in each visit, with its
    covariance.  Least median of squares (Rousseeuw 1984) over minimal 3-point
    Horn/Umeyama fits scores every hypothesis by the median squared Mahalanobis residual,
    which also measures the noise: the robust variance factor ``f`` = median / median of
    chi^2_3, with Rousseeuw's small-sample correction, says how far the point covariances
    understate the real scatter.  Inliers are within the 99 % chi^2_3 quantile of ``f``;
    Gauss-Newton on their Mahalanobis residuals refines the similarity and ``f``, and the
    inliers are gated once more.  The fit needs ``loop_min_inliers`` inliers and an inlier
    majority (the breakdown point of the median).  No pixel threshold is involved: depth
    errors dominate a reconstruction, and the covariances say so.

    ``total`` selects the refinement's linearisation (:func:`_refine_similarity`): at the
    adjusted points, which is unbiased, or at the measured ones.
    """
    count = points_a.shape[0]
    need = max(int(config.loop_min_inliers), 8)
    if count < need:
        return None
    rng = np.random.default_rng(seed)
    picks = np.stack([rng.choice(count, 3, replace=False) for _ in range(300)])
    R, t, s = umeyama(points_a[picks], points_b[picks])
    valid = s > 0.0
    if not np.any(valid):
        return None
    squared = _mahalanobis(points_a, cov_a, points_b, cov_b, R[valid], t[valid], s[valid])
    medians = np.median(squared, axis=1)
    best = int(np.argmin(medians))
    correction = (1.0 + 5.0 / max(count - 7, 1)) ** 2
    factor = float(medians[best]) / _CHI2_3DOF_MEDIAN * correction
    inlier = squared[best] < _CHI2_3DOF_99 * max(factor, 1e-12)
    Z = posegraph.Sim3(R[valid][best], t[valid][best], np.asarray(s[valid][best], np.float64))
    for _ in range(2):
        if inlier.sum() < need or inlier.mean() < 0.5:
            return None
        Z, factor, information = _refine_similarity(
            points_a[inlier], cov_a[inlier], points_b[inlier], cov_b[inlier], Z, total
        )
        squared_now = _mahalanobis(
            points_a, cov_a, points_b, cov_b, Z.R[None], Z.t[None], np.atleast_1d(Z.s)
        )[0]
        inlier = squared_now < _CHI2_3DOF_99 * max(factor, 1e-12)
    if inlier.sum() < need or inlier.mean() < 0.5:
        return None
    return LoopMeasurement(Z.R, Z.t, float(Z.s), information, np.asarray(inlier, np.bool_), factor)


def _refine_similarity(
    points_a: FloatArray,
    cov_a: FloatArray,
    points_b: FloatArray,
    cov_b: FloatArray,
    Z: posegraph.Sim3,
    total: bool,
) -> tuple[posegraph.Sim3, float, FloatArray]:
    """The similarity that minimises ``sum r^T C^-1 r``, ``r = X_b - Z X_a``, over ``exp(delta) Z``.

    Both point sets are measured, so ``C = C_b + Z C_a Z^T`` moves with the similarity and
    the cost's gradient is ``-G(Y^)^T C^-1 r`` with ``G(Y) = [I, -[Y]x, Y]`` taken at the
    *adjusted* point ``Y^ = Z X_a + Z C_a Z^T C^-1 r`` - the model's estimate of where the
    point is - not at the measured ``Z X_a`` (the Gauss-Helmert form of total least
    squares; Neitzel, J. Geod. 84, 2010, for the 2-D similarity).  Linearised at the measured
    point the regressor carries its own noise and the scale is attenuated like any
    regression on a noisy variable: on a test recording a link measured both ways gave
    ``log s_ab + log s_ba`` of -0.6 % with the points known to 3 %, -3.7 % at 6-12 % and
    -21 % beyond, where it must be zero.  Without ``total`` the linearisation is that one,
    at the measured point: the fit the online pass was built and validated with
    (``closure.loop_measurements``).  Returns the similarity, the a-posteriori variance
    factor ``sum r^T C^-1 r / (3n - 7)`` and the information ``G^T C^-1 G / factor`` of the
    left perturbation.
    """
    count = points_a.shape[0]
    information = np.eye(7)
    factor = 1.0
    for _ in range(6):
        Y = Z.act(points_a)
        residual = points_b - Y
        moved = float(Z.s) ** 2 * np.einsum("ij,njk,lk->nil", Z.R, cov_a, Z.R)
        weight = np.linalg.inv(cov_b + moved)
        adjusted = Y + np.einsum("nij,njk,nk->ni", moved, weight, residual) if total else Y
        J = np.zeros((count, 3, 7))
        J[:, :, :3] = -np.eye(3)
        J[:, :, 3:6] = skew(adjusted)
        J[:, :, 6] = -adjusted
        normal = np.einsum("nki,nkl,nlj->ij", J, weight, J)
        gradient = np.einsum("nki,nkl,nl->i", J, weight, residual)
        factor = float(np.einsum("ni,nij,nj->", residual, weight, residual)) / max(3 * count - 7, 1)
        information = normal / max(factor, 1e-12)
        step = np.linalg.solve(normal + 1e-12 * np.eye(7), -gradient)
        Z = posegraph.exp(step) @ Z
        if np.linalg.norm(step) < 1e-10:
            break
    return Z, factor, information


def triangulate_keypoints(
    features: KeyframeFeatures,
    pose: tuple[FloatArray, FloatArray],  # (R, t) of this keyframe, T_CL
    neighbours: Sequence[tuple[KeyframeFeatures, tuple[FloatArray, FloatArray]]],
    camera: Camera,
    config: Config,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Map points at a keyframe's own ORB keypoints, from its neighbours of the same visit.

    Each neighbour's features are matched (ratio test) and the matches gated by the
    epipolar geometry of the two known poses (squared Sampson distance within
    ``chi2_2dof`` pixel variances); every keypoint with matches is triangulated over all
    its views by :func:`triangulate.estimate_points`.  Returns local-frame points
    ``(N, 3)``, covariances ``(N, 3, 3)`` and the worst-axis sigma over the depth ``(N,)``,
    NaN where a keypoint has no determined point.  Every determined point is returned:
    its covariance says how far its depth is known, and a consumer that needs a precise
    position (a pose from few points) gates on the relative sigma itself.
    """
    count = features.keypoints.shape[0]
    points = np.full((count, 3), np.nan)
    covariances = np.full((count, 3, 3), np.nan)
    relative = np.full(count, np.nan)
    if count == 0 or not neighbours:
        return points, covariances, relative
    R, t = pose
    K_inv = np.linalg.inv(camera.K)
    gate = config.chi2_2dof * config.pixel_sigma_px**2
    pixels, rotations, translations, owner = [features.keypoints], [], [], [np.arange(count)]
    rotations.append(np.broadcast_to(R, (count, 3, 3)))
    translations.append(np.broadcast_to(t, (count, 3)))
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    for other, (R_o, t_o) in neighbours:
        if other.descriptors.shape[0] < 2:
            continue
        pairs = matcher.knnMatch(features.descriptors, other.descriptors, k=2)
        kept = ratio_matches(pairs)
        if not kept:
            continue
        query = np.array([m.queryIdx for m in kept], np.int64)
        train = np.array([m.trainIdx for m in kept], np.int64)
        # Essential matrix of the known relative pose, X_o = R_rel X + t_rel.
        R_rel = R_o @ R.T
        t_rel = t_o - R_rel @ t
        F = K_inv.T @ skew(t_rel) @ R_rel @ K_inv
        x = np.column_stack((features.keypoints[query], np.ones(query.size)))
        y = np.column_stack((other.keypoints[train], np.ones(train.size)))
        Fx = x @ F.T
        Fty = y @ F
        algebraic = np.einsum("ni,ni->n", y, Fx)
        sampson = algebraic**2 / np.maximum(
            Fx[:, 0] ** 2 + Fx[:, 1] ** 2 + Fty[:, 0] ** 2 + Fty[:, 1] ** 2, 1e-300
        )
        good = sampson < gate
        pixels.append(other.keypoints[train[good]])
        rotations.append(np.broadcast_to(R_o, (int(good.sum()), 3, 3)))
        translations.append(np.broadcast_to(t_o, (int(good.sum()), 3)))
        owner.append(query[good])
    landmark = np.concatenate(owner)
    views = np.bincount(landmark, minlength=count)
    keep = views[landmark] >= 2
    if not keep.any():
        return points, covariances, relative
    estimate = triangulate.estimate_points(
        camera,
        np.concatenate(pixels)[keep],
        np.concatenate(rotations)[keep],
        np.concatenate(translations)[keep],
        landmark[keep],
        count,
        config,
        max_relative_sigma=float("inf"),
    )
    points[estimate.valid] = estimate.means[estimate.valid]
    covariances[estimate.valid] = estimate.covariances[estimate.valid]
    relative[estimate.valid] = estimate.relative_sigma[estimate.valid]
    return points, covariances, relative


def verify_link(
    a: KeyframeFeatures, b: KeyframeFeatures, camera: Camera, config: Config
) -> TwoView | None:
    """Relative rotation, unit direction, parallax and inlier matches of two images.

    The result is in the convention of :class:`ImageLink` (``X_b = R X_a + s d``, ``d`` in
    frame ``b``), or ``None`` when the pair is not a verified revisit.  ORB
    matches pass a ratio test; the essential matrix is RANSAC-fit at one pixel;
    ``recoverPose`` supplies the sign through cheirality and the inliers, of which there
    must be ``loop_min_inliers``.  Parallax is the median pixel displacement left after
    warping the frame-``a`` matches through the measured rotation alone - the displacement
    that makes the translation direction observable at all.

    There is no coverage gate: it was added against periodic false matches on parquet and
    tiling, a diagnosis later retracted (the links were genuine), and on bag-of-words
    candidates judged by COLMAP it cut recall from 0.97 to 0.26.
    """
    if a.descriptors.shape[0] < 8 or b.descriptors.shape[0] < 8:
        return None
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    pairs = matcher.knnMatch(a.descriptors, b.descriptors, k=2)
    kept = ratio_matches(pairs)
    if len(kept) < max(8, config.loop_min_inliers):
        return None
    pa = np.array([a.keypoints[m.queryIdx] for m in kept], np.float64)
    pb = np.array([b.keypoints[m.trainIdx] for m in kept], np.float64)
    try:
        model, inlier = cv2.findEssentialMat(
            pa, pb, camera.K, method=cv2.RANSAC, prob=0.999, threshold=1.0
        )
        if model is None or inlier is None or model.shape != (3, 3):
            return None
        _, rotation, translation, pose_mask = cv2.recoverPose(model, pa, pb, camera.K, mask=inlier)
    except cv2.error:  # OpenCV 5 asserts on degenerate point sets
        return None
    pose_mask = pose_mask.reshape(-1).astype(bool)
    if np.count_nonzero(pose_mask) < config.loop_min_inliers:
        return None
    rotation = np.asarray(rotation, np.float64).reshape(3, 3)
    translation = np.asarray(translation, np.float64).reshape(3)
    translation /= max(float(np.linalg.norm(translation)), 1e-12)
    # Parallax as the established tool measures it: displacement left after warping the
    # frame-a matches through the measured rotation alone, in pixels.
    rotation_homography = camera.K @ rotation @ np.linalg.inv(camera.K)
    warped = cv2.perspectiveTransform(pa[pose_mask].reshape(-1, 1, 2), rotation_homography).reshape(
        -1, 2
    )
    parallax = (
        float(np.median(np.linalg.norm(pb[pose_mask] - warped, axis=1)))
        if np.any(pose_mask)
        else 0.0
    )
    if parallax < config.loop_min_parallax_px:
        return None
    matches = np.array([(m.queryIdx, m.trainIdx) for m in kept], np.int64).reshape(-1, 2)
    return TwoView(
        np.asarray(rotation, np.float64),
        translation,
        parallax,
        pa[pose_mask],
        pb[pose_mask],
        matches[pose_mask],
    )


def predict_link(
    R_a: FloatArray, c_a: FloatArray, R_b: FloatArray, c_b: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """What ``recoverPose`` measures between two posed cameras: ``(R_b R_a^T, R_b (c_a - c_b))``.

    The translation is expressed in frame ``b`` and is not normalised here.  This is the
    single statement of the convention; a test ties it to OpenCV on projected points with
    large non-commuting rotations (a frame-``a`` reading is wrong by the relative rotation
    itself and passes any test whose cameras only yaw a little).
    """
    return R_b @ R_a.T, R_b @ (c_a - c_b)


def find_links(
    keyframes: Sequence[tuple[int, int, KeyframeFeatures]],  # (frame id, segment, features)
    camera: Camera,
    config: Config,
    covisible: BoolArray,  # (n, n) keyframes sharing a track; True on the diagonal
) -> list[ImageLink]:
    """Verified links between keyframes that are not covisible.

    Seeds, as ORB-SLAM's loop detection chooses them: for every keyframe, the candidates
    ranked by bag-of-words score (a vocabulary learnt from these keyframes' descriptors),
    never a covisible one, grouped so that a candidate's covisible keyframes are one place
    - the ``loop_candidates`` best places each contribute their best keyframe.  A revisit
    is a run of consecutive keyframes on both sides, so every verified pair enqueues its
    eight non-covisible neighbours in keyframe order; the expansion supplies the spread of
    viewpoints that fixes a segment's scale.
    """
    count = len(keyframes)
    if count < 2:
        return []
    descriptors = [item[2].descriptors for item in keyframes]
    vocabulary = train_vocabulary(np.concatenate(descriptors), config.loop_vocabulary_words)
    tf = np.stack([vocabulary.histogram(d) for d in descriptors])
    seeds: set[tuple[int, int]] = set()
    for row, score in enumerate(bow_scores(tf)):
        seeds |= best_places(row, score, ~covisible[row], covisible, config)
    return expand_links(keyframes, seeds, ~covisible, set(), camera, config)


def best_places(
    row: int, score: FloatArray, candidates: BoolArray, covisible: BoolArray, config: Config
) -> set[tuple[int, int]]:
    """Seeds of keyframe ``row``: the best ``candidates`` by score, one per covisible place."""
    open_ = candidates.copy()
    seeds: set[tuple[int, int]] = set()
    for _ in range(config.loop_candidates):
        if not open_.any():
            break
        best = int(np.flatnonzero(open_)[np.argmax(score[open_])])
        seeds.add((min(row, best), max(row, best)))
        open_ &= ~covisible[best]  # the rest of that place
    return seeds


def expand_links(
    keyframes: Sequence[tuple[int, int, KeyframeFeatures]],  # (frame id, segment, features)
    seeds: set[tuple[int, int]],
    allowed: BoolArray,  # (n, n) pairs that may be linked
    tried: set[tuple[int, int]],
    camera: Camera,
    config: Config,
) -> list[ImageLink]:
    """Verify ``seeds`` and, around every verified pair, its neighbours in keyframe order.

    Pairs in ``tried`` are not verified again; every pair verified here is added to it.
    """
    count = len(keyframes)
    seeds = seeds - tried
    tried |= seeds
    # Breadth first, one level at a time: a level's pairs are verified concurrently (each
    # verification is a pure function of its two keyframes, and OpenCV releases the GIL),
    # and their neighbours are enqueued in the level's order - exactly the order a
    # first-in-first-out queue visits them.  The verification is the cost of the global
    # stage (a test recording: 682 of 724 s in findEssentialMat over 10,065 pairs).
    level = sorted(seeds)
    links: list[ImageLink] = []
    with ThreadPoolExecutor() as pool:
        while level:
            results = pool.map(
                lambda pair: verify_link(
                    keyframes[pair[0]][2], keyframes[pair[1]][2], camera, config
                ),
                level,
            )
            following: list[tuple[int, int]] = []
            for (a, b), verified in zip(level, results, strict=True):
                if verified is None:
                    continue
                links.append(
                    ImageLink(
                        keyframes[a][0],
                        keyframes[b][0],
                        verified.rotation,
                        verified.direction,
                        verified.inliers,
                        verified.parallax_px,
                        verified.matches,
                    )
                )
                for da, db in itertools.product((-1, 0, 1), repeat=2):
                    pair = (min(a + da, b + db), max(a + da, b + db))
                    if (
                        pair not in tried
                        and pair[0] >= 0
                        and pair[1] < count
                        and allowed[pair]
                        and keyframes[pair[0]][1] == keyframes[a][1]
                        and keyframes[pair[1]][1] == keyframes[b][1]
                    ):
                        tried.add(pair)
                        following.append(pair)
            level = following
    return links


def _rotation_angle_deg(A: FloatArray, B: FloatArray) -> FloatArray:
    trace = np.einsum("...ij,...ij->...", A, B)
    return np.asarray(np.degrees(np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0))))


def _register(
    M: FloatArray,  # (n, 3, 3) measured rotation, segment -> registered coordinates
    p_new: FloatArray,  # (n, 3) camera centre on the segment side, its own coordinates
    p_fixed: FloatArray,  # (n, 3) camera centre on the registered side
    ray: FloatArray,  # (n, 3) unit ray between the two cameras, in the frame of camera b
    R_b: FloatArray,  # (n, 3, 3) rotation of camera b in its own side's coordinates
    b_is_fixed: npt.NDArray[np.bool_],  # (n,) camera b lies on the registered side
    cameras: npt.NDArray[np.int64],  # (n, 2) frame ids of each link: (segment side, registered)
    config: Config,
    angle_sigma: float,
    points_new: FloatArray | None = None,  # (m, 3) landmarks, segment coordinates
    points_fixed: FloatArray | None = None,  # (m, 3) the same landmarks, registered side
    points_eye: FloatArray | None = None,  # (m, 3) registered camera that observed each
    points_link: npt.NDArray[np.int64] | None = None,  # (m,) the link each came from
) -> tuple[Similarity, BoolArray, float] | None:
    """Similarity of one segment from its links to registered cameras.

    Rotation and translation separate exactly.  Every link measures the segment's
    rotation outright (``M``); the mode of those measurements is found by consensus and
    averaged (chordal mean).  With the rotation known, a link's direction says the
    transformed centre ``s Q p_new + tau`` lies on a ray through ``p_fixed``, which is
    *linear* in ``(s, tau)``: four unknowns, two equations per link, solved by RANSAC over
    link triples and point pairs and a least-squares refit.  Nothing is initialised at the bridged
    placement, so a segment that is 150 deg and a factor 1000 off is found as easily as a
    nearly correct one.

    A matched landmark pair adds three rows linear in the same unknowns,
    ``s Q (X_new - centroid) + shift = X_fixed``, and is gated like a direction: the angle
    the residual subtends at the registered camera that observed the point.  Points measure
    the scale through depth, so they determine it where the link rays are degenerate.

    Returns the transform, the inlier links and the standard deviation of ``log s`` from
    the fit's own residuals; ``None`` when no model with a determinate scale exists.
    """
    agree = _rotation_angle_deg(M[:, None], M[None, :]) < config.loop_rotation_tol_deg
    rotation_inlier = agree[int(np.argmax(agree.sum(axis=1)))]
    U, _, Vt = np.linalg.svd(M[rotation_inlier].sum(axis=0))
    Q = U @ np.diag([1.0, 1.0, float(np.linalg.det(U @ Vt))]) @ Vt
    # Unit ray from the registered camera towards the segment's camera, registered frame:
    # the measured direction is R_b (c_a - c_b), so it points from b to a in b's frame.
    world = np.einsum("nji,nj->ni", R_b, ray)
    u = np.where(b_is_fixed[:, None], world, -(world @ Q.T))
    cross = np.cross(np.eye(3)[None, :, :], u[:, None, :])  # (n, 3, 3): [u]_x
    # Solve for s and the image of the segment's centroid: s Q (p - centroid) + shift.
    # Scale and translation are then decoupled (about the origin of a far-away segment
    # they are almost collinear and the normal matrix is singular to working precision).
    centroid = p_new[rotation_inlier].mean(axis=0)
    moved = (p_new - centroid) @ Q.T
    A = np.concatenate((np.einsum("nij,nj->ni", cross, moved)[:, :, None], cross), axis=2)
    rhs = np.einsum("nij,nj->ni", cross, p_fixed)
    if points_new is None or points_fixed is None or points_eye is None or points_link is None:
        points_new = points_fixed = points_eye = np.zeros((0, 3))
        points_link = np.zeros(0, np.int64)
    has_points = points_new.shape[0] > 0
    moved_points = (points_new - centroid) @ Q.T
    eye_range = np.maximum(np.linalg.norm(points_fixed - points_eye, axis=1), 1e-12)
    no_points = np.zeros(0, np.intp)

    def fit(rows: npt.NDArray[np.intp], point_rows: npt.NDArray[np.intp] = no_points) -> FloatArray:
        design, target = A[rows].reshape(-1, 4), rhs[rows].reshape(-1)
        if has_points and point_rows.size:
            block = np.concatenate(
                (
                    moved_points[point_rows][:, :, None],
                    np.broadcast_to(np.eye(3), (point_rows.size, 3, 3)),
                ),
                axis=2,
            ).reshape(-1, 4)
            design = np.concatenate((design, block))
            target = np.concatenate((target, points_fixed[point_rows].reshape(-1)))
        x, *_ = np.linalg.lstsq(design, target, rcond=None)
        return np.asarray(x, np.float64)

    def agreeing_points(x: FloatArray) -> npt.NDArray[np.intp]:
        if not has_points:
            return no_points
        offset = x[0] * moved_points + x[1:] - points_fixed
        angle = np.degrees(np.arctan2(np.linalg.norm(offset, axis=1), eye_range))
        return np.flatnonzero(angle < config.loop_direction_tol_deg)

    def offsets(x: FloatArray) -> tuple[FloatArray, FloatArray]:
        offset = x[0] * moved + x[1:] - p_fixed
        return offset, np.maximum(np.linalg.norm(offset, axis=1), 1e-300)

    def agreeing(x: FloatArray) -> BoolArray:
        offset, distance = offsets(x)
        cosine = np.sum(offset * u, axis=1) / distance
        angle = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
        return np.asarray(rotation_inlier & (angle < config.loop_direction_tol_deg))

    candidates = np.flatnonzero(rotation_inlier)
    if candidates.size < 3:
        return None
    rng = np.random.default_rng(config.seed)  # a deterministic function of the run's seed
    best: BoolArray | None = None
    voters = no_points
    most = -1
    for draw in range(256):  # 128 of each kind: > 99.9 % for an all-inlier triple at 60 % outliers
        # Three rays, or two point pairs (6 equations, 4 unknowns).  Rays alone leave the scale
        # free when the cameras of both sides lie on one line - a walk along a corridor - and
        # the points, which fix it, would then only refine an arbitrary start.
        if draw % 2 == 0:
            x = fit(rng.choice(candidates, 3, replace=False))
        elif points_new.shape[0] >= 2:
            x = fit(no_points, rng.choice(points_new.shape[0], 2, replace=False))
        else:
            continue
        if x[0] <= 0.0:
            continue
        good = agreeing(x)
        points = agreeing_points(x)
        votes = int(np.count_nonzero(good)) + points.size
        if votes > most:
            best, voters, most = good, points, votes
    if best is None:
        return None
    # Least-squares refit on everything that voted, re-gated.  A refit on the links alone in
    # between would free the scale again wherever the rays do not fix it.
    for _ in range(3):
        if np.count_nonzero(best) < 3:  # 2n - 4 residual degrees of freedom must be positive
            return None
        x = fit(np.flatnonzero(best), voters)
        if x[0] <= 0.0:
            return None
        best, voters = agreeing(x), agreeing_points(x)
    point_rows = agreeing_points(x)
    count = int(np.count_nonzero(best))
    if count < 3:
        return None
    # Uncertainty of log s, with the offset in units of the median range so the normal matrix
    # is well scaled: the sandwich covariance clustered by both cameras of a link.  All
    # residuals of a keyframe share its pose and triangulation, so treating thousands of them
    # as independent claimed 0.9 % where the estimate moved by 1.7 % (28 estimates of seven
    # segments of a test recording, |z| p50 2.2, 39 % beyond 3); clustered, |z| p50 is 0.5,
    # 4 % beyond 3.
    # It has a *measurement* floor: each link's direction comes from two image points, so its
    # angular error is at least ``angle_sigma`` (one tracking pixel over the focal
    # length).  Residual scatter alone cannot see a degenerate design - on nearly
    # parallel rays any scale fits with tiny residuals - while the floor turns that
    # ill-conditioning into the large log-scale sigma it is.
    offset, distance = offsets(x)
    unit = float(np.median(distance[best]))
    jacobian = np.concatenate(
        (np.einsum("nij,nj->ni", cross, x[0] * moved)[:, :, None], cross * unit), axis=2
    )
    jacobian = (jacobian / distance[:, None, None])[best].reshape(-1, 4)
    residual = (np.cross(u, offset) / distance[:, None])[best].reshape(-1)
    if has_points and point_rows.size:
        # Point rows in the same angular units: residual and derivatives over the range
        # from the observing camera (d/d log s = s Q (X - centroid), d/d(shift/unit) = unit).
        scale_range = eye_range[point_rows][:, None, None]
        block = np.concatenate(
            (
                (x[0] * moved_points[point_rows])[:, :, None],
                np.broadcast_to(np.eye(3) * unit, (point_rows.size, 3, 3)),
            ),
            axis=2,
        )
        jacobian = np.concatenate((jacobian, (block / scale_range).reshape(-1, 4)))
        point_offset = x[0] * moved_points[point_rows] + x[1:] - points_fixed[point_rows]
        residual = np.concatenate((residual, (point_offset / scale_range[:, :, 0]).reshape(-1)))
    normal = jacobian.T @ jacobian
    if np.linalg.cond(normal) > 1e12:
        return None  # either side is a single viewpoint: the scale is not observable
    inverse = np.linalg.inv(normal)
    link_of_row = np.repeat(np.concatenate((np.flatnonzero(best), points_link[point_rows])), 3)
    variance = max(
        _clustered_variance(jacobian, residual, inverse, cameras[link_of_row]),
        float(angle_sigma) ** 2 * float(inverse[0, 0]),
    )
    sigma_log_scale = float(np.sqrt(variance))
    return (Q, float(x[0]), x[1:] - x[0] * Q @ centroid), best, sigma_log_scale


def _clustered_variance(
    jacobian: FloatArray, residual: FloatArray, inverse: FloatArray, groups: npt.NDArray[np.int64]
) -> float:
    """Variance of the first parameter when residuals are dependent within two groupings.

    Cameron, Gelbach & Miller (2011): ``V = V_1 + V_2 - V_12`` of the one-way sandwich
    covariances ``N^-1 (sum_g u_g u_g^T) N^-1``, ``u_g = J_g^T r_g``, with the ``G / (G - 1)``
    small-sample factor.  The difference can fall below its parts in a small sample; the
    largest of the three is returned.  A grouping with a single group has no spread to measure
    and gives infinity.  ``groups``: ``(rows, 2)``.
    """

    def one_way(label: npt.NDArray[np.int64]) -> float:
        count = int(label.max()) + 1
        if count < 2:
            return float("inf")
        influence = np.bincount(label, (jacobian @ inverse[:, 0]) * residual, minlength=count)
        return float(np.sum(influence**2)) * count / (count - 1)

    first, second = (np.unique(groups[:, k], return_inverse=True)[1] for k in (0, 1))
    a, b = one_way(first), one_way(second)
    if not np.isfinite(a + b):
        return float("inf")
    pair = np.unique(first * (int(second.max()) + 1) + second, return_inverse=True)[1]
    return max(a, b, a + b - one_way(pair))


def solve_alignment(
    frames: list[tuple[int, int, FloatArray, FloatArray]],  # (frame id, segment, R, centre)
    links: list[ImageLink],
    config: Config,
    angle_sigma: float,
    pairs: Sequence[LandmarkPairs] | None = None,  # per link: points both keyframes see
) -> Alignment:
    """Register every segment to the first one from image links.

    Incremental registration, as in structure from motion: the gauge segment is
    registered; the unregistered segment with the most links into the registered set is
    estimated against *all* of them at once (:func:`_register`) and joins the set when
    its links agree and fix its scale to ``loop_max_scale_sigma``.  How far that moves
    the segment from its bridge does not matter: the bridge is a prior (its unit a
    scene-depth guess, ~0.3 in log), the registration a measurement.  (A bound to the
    run's depth range vetoed a segment of a test recording that its bridge had scaled 4x off;
    the bound dated from links read in the wrong camera frame.)  A segment no link
    reaches keeps its bridged placement relative to its predecessor.
    """
    by_frame = {frame_id: (segment, R, centre) for frame_id, segment, R, centre in frames}
    segments = sorted({segment for _, segment, _, _ in frames})
    transforms: dict[int, Similarity] = {segments[0]: IDENTITY}
    inliers = np.zeros(len(links), bool)
    ends = [(by_frame[link.a], by_frame[link.b]) for link in links]
    attempts: dict[int, tuple[int, int, float]] = {}
    failed: set[int] = set()
    while True:
        reach: dict[int, list[int]] = {}
        for index, ((seg_a, _, _), (seg_b, _, _)) in enumerate(ends):
            for new, fixed in ((seg_a, seg_b), (seg_b, seg_a)):
                if new not in transforms and new not in failed and fixed in transforms:
                    reach.setdefault(new, []).append(index)
        if not reach:
            break
        segment = max(reach, key=lambda g: (len(reach[g]), -g))
        rows = reach[segment]
        M, p_new, p_fixed, ray, R_cam, b_is_fixed = [], [], [], [], [], []
        cameras: list[tuple[int, int]] = []
        x_link: list[npt.NDArray[np.int64]] = []
        x_new: list[FloatArray] = []
        x_fixed: list[FloatArray] = []
        x_eye: list[FloatArray] = []
        for index in rows:
            (seg_a, R_a, c_a), (seg_b, R_b, c_b) = ends[index]
            fixed_is_b = seg_b != segment
            Q_f, s_f, tau_f = transforms[seg_b if fixed_is_b else seg_a]
            if fixed_is_b:  # camera b registered: R_b' = R_b Q_f^T
                R_fixed, c_fixed = R_b @ Q_f.T, s_f * Q_f @ c_b + tau_f
                M.append(R_fixed.T @ links[index].rotation @ R_a)
                p_new.append(c_a)
                R_cam.append(R_fixed)
            else:  # camera a registered
                R_fixed, c_fixed = R_a @ Q_f.T, s_f * Q_f @ c_a + tau_f
                M.append(R_fixed.T @ links[index].rotation.T @ R_b)
                p_new.append(c_b)
                R_cam.append(R_b)
            p_fixed.append(c_fixed)
            ray.append(links[index].direction)
            b_is_fixed.append(fixed_is_b)
            link = links[index]
            cameras.append((link.a, link.b) if fixed_is_b else (link.b, link.a))
            if pairs is not None and pairs[index].points_a.shape[0]:
                new_points, fixed_points = (
                    (pairs[index].points_a, pairs[index].points_b)
                    if fixed_is_b
                    else (pairs[index].points_b, pairs[index].points_a)
                )
                x_new.append(new_points)
                x_link.append(np.full(new_points.shape[0], len(cameras) - 1))
                x_fixed.append(s_f * fixed_points @ Q_f.T + tau_f)
                x_eye.append(np.broadcast_to(c_fixed, fixed_points.shape))
        result = _register(
            np.array(M),
            np.array(p_new),
            np.array(p_fixed),
            np.array(ray),
            np.array(R_cam),
            np.array(b_is_fixed),
            np.array(cameras, np.int64),
            config,
            angle_sigma,
            np.concatenate(x_new) if x_new else None,
            np.concatenate(x_fixed) if x_fixed else None,
            np.concatenate(x_eye) if x_eye else None,
            np.concatenate(x_link) if x_link else None,
        )
        if result is None:
            attempts[segment] = (len(rows), 0, float("nan"))
            failed.add(segment)
            continue
        transform, agreeing, sigma_log_scale = result
        count = int(np.count_nonzero(agreeing))
        attempts[segment] = (len(rows), count, sigma_log_scale)
        if count < config.loop_min_links or sigma_log_scale > config.loop_max_scale_sigma:
            failed.add(segment)
            continue
        transforms[segment] = transform
        inliers[np.array(rows)[agreeing]] = True
        failed.clear()  # a larger registered set may now reach a segment that failed
    measured = frozenset(transforms)
    for previous, segment in itertools.pairwise(segments):
        transforms.setdefault(segment, transforms[previous])
    return Alignment(transforms, measured, inliers, attempts)


__all__ = [
    "IDENTITY",
    "Alignment",
    "ImageLink",
    "KeyframeFeatures",
    "LandmarkPairs",
    "LoopMeasurement",
    "Similarity",
    "TwoView",
    "Vocabulary",
    "best_places",
    "bow_scores",
    "expand_links",
    "extract_features",
    "find_links",
    "link_residuals",
    "measure_similarity",
    "predict_link",
    "solve_alignment",
    "thumbnail",
    "train_vocabulary",
    "transform_covariances",
    "transform_points",
    "transform_pose",
    "triangulate_keypoints",
    "umeyama",
    "verify_link",
]


def transform_pose(
    rotation: FloatArray, translation: FloatArray, transform: Similarity
) -> tuple[FloatArray, FloatArray]:
    """Pose ``(R, t)`` of ``T_CL`` in the corrected frame ``X' = s Q X + tau``.

    Camera coordinates scale with the map (projections are unchanged by a uniform scale
    of the whole scene): ``X_C' = s X_C`` gives ``R' = R Q^T`` and ``t' = s t - R' tau``.
    """
    Q, scale, tau = transform
    rotation_new = rotation @ Q.T
    translation_new = scale * translation - rotation_new @ tau
    return rotation_new, translation_new


def transform_points(points: FloatArray, transform: Similarity) -> FloatArray:
    Q, scale, tau = transform
    return np.asarray(scale * points @ Q.T + tau, np.float64)


def transform_covariances(covariances: FloatArray, transform: Similarity) -> FloatArray:
    Q, scale, _ = transform
    cov = np.einsum("ij,njk,lk->nil", Q, covariances, Q) * (scale * scale)
    return np.asarray(0.5 * (cov + cov.transpose(0, 2, 1)), np.float64)


def link_residuals(
    frames: list[tuple[int, int, FloatArray, FloatArray]],
    links: list[ImageLink],
    transforms: dict[int, Similarity],
) -> tuple[FloatArray, FloatArray]:
    """Rotation [deg] and translation-direction [deg] residual of every link.

    ``transforms`` maps segment -> ``(Q, scale, tau)``; segments absent from it use the
    identity (the map as it stands).
    """
    by_id = {frame_id: (segment, R, centre) for frame_id, segment, R, centre in frames}
    rotations: list[float] = []
    directions: list[float] = []
    for link in links:
        seg_a, R_a, c_a = by_id[link.a]
        seg_b, R_b, c_b = by_id[link.b]
        Q_a, s_a, tau_a = transforms.get(seg_a, IDENTITY)
        Q_b, s_b, tau_b = transforms.get(seg_b, IDENTITY)
        predicted, offset = predict_link(
            R_a @ Q_a.T, s_a * Q_a @ c_a + tau_a, R_b @ Q_b.T, s_b * Q_b @ c_b + tau_b
        )
        rotations.append(
            float(
                np.degrees(
                    np.arccos(
                        np.clip((np.trace(link.rotation @ predicted.T) - 1.0) / 2.0, -1.0, 1.0)
                    )
                )
            )
        )
        norm = float(np.linalg.norm(offset))
        if norm <= 0.0:
            directions.append(90.0)
            continue
        directions.append(
            float(np.degrees(np.arccos(np.clip(offset @ link.direction / norm, -1.0, 1.0))))
        )
    return np.asarray(rotations, np.float64), np.asarray(directions, np.float64)
