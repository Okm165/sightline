"""The measurement-noise model every gate is expressed in.

A tracked pixel is ``u = pi(X) + e`` with ``e ~ N(0, sigma^2 I_2)``.  Each inlier gate is a
chi-square quantile of that model, so thresholds are statistics of the measured noise, not
tuned pixel values: 99 % for inliers, 99.9 % for removals (which run every frame, so the
compound false-removal rate of a valid landmark stays small over its lifetime).
"""

from __future__ import annotations

import math
from statistics import NormalDist

CONFIDENCE = 0.99
CHI2_2DOF = -2.0 * math.log1p(-CONFIDENCE)  # one reprojected pixel (2 dof): 9.21
CHI2_2DOF_REJECT = -2.0 * math.log1p(-0.999)  # removal: 13.82
CHI2_1DOF = NormalDist().inv_cdf(0.5 + 0.5 * CONFIDENCE) ** 2  # epipolar distance (1 dof): 6.63
CHI2_3DOF = 11.344866730144373  # a camera centre (3 dof) at the same 99 % confidence
RAYLEIGH_MEDIAN = math.sqrt(2.0 * math.log(2.0))  # median |r| / sigma of a 2-D Gaussian r
HALF_NORMAL_MEDIAN = 0.6744897501960817  # median |x| for x ~ N(0, 1)


def reprojection_gate(sigma_px: float) -> float:
    """Largest accepted 2-D reprojection error [px]."""
    return math.sqrt(CHI2_2DOF) * sigma_px


def epipolar_gate(sigma_px: float) -> float:
    """Largest accepted epipolar (Sampson) distance [px]."""
    return math.sqrt(CHI2_1DOF) * sigma_px


__all__ = [
    "CHI2_1DOF",
    "CHI2_2DOF",
    "CHI2_2DOF_REJECT",
    "CHI2_3DOF",
    "CONFIDENCE",
    "HALF_NORMAL_MEDIAN",
    "RAYLEIGH_MEDIAN",
    "epipolar_gate",
    "reprojection_gate",
]
