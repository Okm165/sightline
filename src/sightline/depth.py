"""Depth from one image: the map's measurement of scale.

A monocular map has no scale of its own: it is handed from landmark to landmark through
the baselines between keyframes, and every hand-over loses some (apartment video: x1.7 inside one
unbroken stretch; house video: x25).  A single-image depth model measures each image's depth in
one unit, independently of every other image, so its error does not accumulate.  Against
points triangulated from the run's own trajectory (an apartment and a house video) the model
(MoGe-2, ViT-L) is within 3 % inside an image and each image's scale within 5 % of its
neighbours', from grey images as well as from colour.

The depth is a measurement like a keypoint, with that noise: the window adjustment takes
it as depth rows (:mod:`sightline.adjust`), the pose graph as each keyframe's scale.

MoGe is not on PyPI; ``just depth-model`` installs it (MIT; the weights are downloaded from
Hugging Face on first use).
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import numpy.typing as npt

from .camera import Camera

WORKING_LONG_SIDE = 960  # the model resamples to its own token grid; more only costs time


def reduced(image: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
    """The image at the model's working size (unchanged when it is already that small)."""
    scale = WORKING_LONG_SIDE / max(image.shape[:2])
    if scale >= 1.0:
        return image
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return np.asarray(small, np.uint8)


class DepthModel:
    """``model(image, points)``: the log depth of each pixel position (NaN: none)."""

    def __init__(self, checkpoint: str, device: Any, camera: Camera, quarter_turns: int) -> None:
        try:
            from moge.model.v2 import MoGeModel  # type: ignore[import-not-found,import-untyped,unused-ignore]
        except ImportError as error:  # pragma: no cover - an installation message
            raise RuntimeError(
                "the depth model needs MoGe: run `just depth-model` (or set "
                "frontend.depth_model to an empty string to map without depth)"
            ) from error
        self.device = device
        self.model = MoGeModel.from_pretrained(checkpoint).to(device).eval()
        # The model was trained on upright images (its error doubles on rolled ones): it is
        # shown the image as it is displayed, and told the field of view the run uses, so
        # its depth is the depth along this camera's optical axis.
        self.turns = (-quarter_turns) % 4  # counter-clockwise quarter turns: stored -> upright
        width, focal = (camera.height, camera.fy) if self.turns % 2 else (camera.width, camera.fx)
        self.fov_x = float(np.degrees(2.0 * np.arctan(0.5 * width / focal)))
        self.size = (camera.width, camera.height)

    def __call__(
        self, image: npt.NDArray[np.uint8], points: npt.NDArray[np.float32]
    ) -> npt.NDArray[np.float32]:
        import torch

        upright = np.ascontiguousarray(np.rot90(reduced(image), self.turns))
        x = torch.from_numpy(upright).to(self.device).float().div_(255.0)
        x = x[None].expand(3, -1, -1) if x.ndim == 2 else x.permute(2, 0, 1)
        with torch.no_grad():
            result = self.model.infer(x, fov_x=self.fov_x)
        depth = result["depth"].float()
        depth = torch.where(result["mask"] & (depth > 0), depth.log(), torch.nan)
        stored = np.rot90(depth.cpu().numpy(), -self.turns)  # back to the stored orientation
        # The keypoint's pixel (centres at integers) in the reduced image.
        u = np.round((points[:, 0] + 0.5) * stored.shape[1] / self.size[0] - 0.5)
        v = np.round((points[:, 1] + 0.5) * stored.shape[0] / self.size[1] - 0.5)
        u = np.clip(u, 0, stored.shape[1] - 1).astype(np.int64)
        v = np.clip(v, 0, stored.shape[0] - 1).astype(np.int64)
        return np.asarray(stored[v, u], np.float32)


__all__ = ["DepthModel", "reduced"]
