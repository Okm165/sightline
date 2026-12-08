"""Shared fixtures: the rendered room sequence every end-to-end test runs on."""

from __future__ import annotations

import cv2
import pytest

from synthetic import Sequence, render_sequence


@pytest.fixture(scope="session")
def room_sequence() -> Sequence:
    """120 frames (4 s at 30 fps) of the textured room, 640x360, 70 degree field of view."""
    return render_sequence(120)


@pytest.fixture(autouse=True)
def _deterministic_ransac() -> None:
    """OpenCV's RANSAC draws from one global generator: seed it for every test."""
    cv2.setRNGSeed(12345)
