"""Watch the estimator work: every frame's prior and posterior beside the live and the final map.

    sightline live-view RUN --video VIDEO --camera CAMERA [--every 5] [--from 0] [--to N]

Writes RUN/live_view.mp4.  RUN holds ``online.pkl`` (the online pass as it ended:
``sightline map ... --dump RUN/online.pkl``) and ``map.npz`` (the finished map).
Left: the video with each tracked landmark's *prior* (red: where the motion model put it) joined to
where it was *measured* (white) and its *posterior* (green: where the accepted pose puts it); grey
dots are tracks without a landmark. Right, from above: the **live** map - the camera path as it was
published, landmarks where the online pass left them - and the **final** map, each drawn up to the
shown frame at one fixed scale, so a scale that drifts or is guessed after a loss shows as parts of
different size. Colour is the online map segment.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import av
import cv2
import numpy as np
import numpy.typing as npt

from ..frames import Snapshot
from .archive import load_result
from .video import iter_frames, load_calibration, load_online, probe_rotation
from .view import to_display

Image = npt.NDArray[np.uint8]
FloatArray = npt.NDArray[np.float64]
PANEL = 640  # edge of one map panel; the video is as tall as both maps
PRIOR, MEASURED, POSTERIOR = (60, 60, 255), (255, 255, 255), (80, 230, 80)  # BGR


def _colours(segment: npt.NDArray[np.int64]) -> Image:
    """One BGR colour per segment, equally spaced hues (OpenCV hue range 0..179)."""
    count = max(int(segment.max(initial=0)) + 1, 1)
    hsv = np.stack(
        (segment * 180 // count, np.full_like(segment, 190), np.full_like(segment, 255)), axis=-1
    )
    return np.asarray(cv2.cvtColor(hsv.astype(np.uint8)[None], cv2.COLOR_HSV2BGR)[0], np.uint8)


class TopView:
    """A fixed orthographic view from above, of points that appear as their frame is reached."""

    def __init__(
        self, title: str, points: FloatArray, born: npt.NDArray[np.int64], colour: Image,
        path: FloatArray, path_colour: Image, turns: int,
    ) -> None:  # fmt: skip
        self.title, self.born = title, born
        ground = to_display(points, turns)[:, :2]
        route = to_display(path, turns)[:, :2]
        # The whole path and the central 98 % of the points fit, in one scale for the whole video.
        shown = np.concatenate((route[np.isfinite(route[:, 0])], np.percentile(ground, [1, 99], 0)))
        low, high = shown.min(axis=0), shown.max(axis=0)
        scale = 0.9 * PANEL / float((high - low).max())
        centre = 0.5 * (low + high)

        def place(xz: FloatArray) -> FloatArray:
            return np.asarray((xz - centre) * np.array([scale, -scale]) + 0.5 * PANEL, np.float64)

        self.pixels, self.colour = place(ground), colour
        self.route, self.route_colour = place(route), path_colour

    def draw(self, frame: int) -> Image:
        canvas = np.full((PANEL, PANEL, 3), 18, np.uint8)
        seen = self.born <= frame
        at = np.rint(self.pixels[seen]).astype(np.int64)
        inside = np.all((at >= 0) & (at < PANEL), axis=1)
        canvas[at[inside, 1], at[inside, 0]] = self.colour[seen][inside] // 2
        for a, b, colour in zip(
            self.route[:frame], self.route[1 : frame + 1], self.route_colour[1 : frame + 1],
            strict=True,
        ):  # fmt: skip
            if np.isfinite(a).all() and np.isfinite(b).all():
                start, end = (tuple(int(v) for v in np.rint(p)) for p in (a, b))
                cv2.line(canvas, start, end, tuple(int(v) for v in colour), 1, cv2.LINE_AA)
        if np.isfinite(self.route[frame]).all():
            here = tuple(int(v) for v in np.rint(self.route[frame]))
            cv2.circle(canvas, here, 6, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.putText(canvas, self.title, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        return canvas


def annotate(image: Image, snapshot: Snapshot) -> Image:
    """The frame with prior -> measurement -> posterior of every landmark it tracked."""
    out = (0.6 * image).astype(np.uint8)
    view = snapshot.tracks
    if view is None:
        return out
    if view.predicted is not None and view.reprojected is not None:
        known = np.isfinite(view.predicted).all(1) & np.isfinite(view.reprojected).all(1)
        for before, seen, after in zip(
            view.predicted[known], view.pixels[known], view.reprojected[known], strict=True
        ):
            p, m, q = (tuple(int(v) for v in np.rint(x)) for x in (before, seen, after))
            cv2.line(out, p, m, PRIOR, 2, cv2.LINE_AA)
            cv2.circle(out, m, 5, MEASURED, 1, cv2.LINE_AA)
            cv2.circle(out, q, 3, POSTERIOR, -1, cv2.LINE_AA)
    for x, y in view.pixels[~view.mapped]:  # tracks that are not landmarks (yet)
        cv2.circle(out, (int(x), int(y)), 2, (160, 160, 160), -1, cv2.LINE_AA)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="sightline live-view", description=(__doc__ or "").split("\n\n")[0]
    )
    parser.add_argument("run", type=Path)
    parser.add_argument("--video", type=Path, required=True, help="the video the run was made from")
    parser.add_argument("--camera", type=Path, required=True, help="its calibration JSON")
    parser.add_argument("--every", type=int, default=5, help="show every n-th frame")
    parser.add_argument("--from", dest="first", type=int, default=0)
    parser.add_argument("--to", dest="last", type=int, default=10**9)
    args = parser.parse_args(argv)
    final = load_result(args.run / "map.npz")
    online = load_online(args.run / "online.pkl")
    rows = [snapshot for snapshot, _ in online.rows]
    if [s.frame_id for s in rows] != list(range(len(rows))):
        raise SystemExit("the run does not start at frame 0 of the video")
    turns = probe_rotation(args.video)
    trajectory, store = online.estimator._trajectory, online.estimator._landmarks
    first_seen: dict[int, int] = {}
    for keyframe in trajectory.keyframes:
        for track in keyframe.ids:
            first_seen.setdefault(int(track), keyframe.frame_id)
    segment = np.array([int(dict(r.diagnostics).get("segment", 0)) for r in rows])
    live_path = np.array(
        [np.full(3, np.nan) if r.pose is None else r.pose.origin_in_target() for r in rows]
    )

    def view(
        title: str, ids: npt.NDArray[np.int64], means: FloatArray, path: FloatArray
    ) -> TopView:
        born = np.array([first_seen.get(int(i), 0) for i in ids], np.int64)
        return TopView(title, means, born, _colours(segment)[born], path, _colours(segment), turns)

    panels = (
        view("live map (path as published)", store.ids, store.means, live_path),
        view("final map", final.landmark_ids, final.landmark_means, final.history.centres),
    )
    calibration = load_calibration(args.camera, 1920, 1080)
    last = min(args.last, len(rows) - 1)
    target = args.run / "live_view.mp4"
    with av.open(str(target), mode="w") as container:
        stream = None
        for index, _, _, rgb in iter_frames(args.video, calibration, last + 1):
            if index < args.first or (index - args.first) % args.every:
                continue
            snapshot = rows[index]
            image = np.rot90(annotate(rgb[:, :, ::-1], snapshot), -turns)
            height = 2 * PANEL
            width = round(image.shape[1] * height / image.shape[0] / 2) * 2
            image = np.asarray(
                cv2.resize(
                    np.ascontiguousarray(image), (width, height), interpolation=cv2.INTER_AREA
                ),
                np.uint8,
            )
            text = (
                f"frame {index}  segment {segment[index]}  {snapshot.status.value}",
                snapshot.reason,
            )
            cv2.rectangle(image, (0, 0), (width, 62), (0, 0, 0), -1)
            for line, words in enumerate(text):
                cv2.putText(
                    image, words, (10, 24 + 26 * line), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255) if snapshot.accepted else PRIOR, 1, cv2.LINE_AA,
                )  # fmt: skip
            canvas = np.hstack((image, np.vstack([panel.draw(index) for panel in panels])))
            if stream is None:
                stream = container.add_stream("libx264", rate=30)
                stream.width, stream.height, stream.pix_fmt = canvas.shape[1], height, "yuv420p"
                stream.options = {"crf": "23"}
            shown = av.VideoFrame.from_ndarray(
                np.ascontiguousarray(canvas[:, :, ::-1]), format="rgb24"
            )
            container.mux(stream.encode(shown))
        if stream is not None:
            container.mux(stream.encode())
    print(target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
