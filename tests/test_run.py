"""A run end to end: an H.264 video of the room in, a run directory out; and the CLI."""

from __future__ import annotations

import json
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sightline import cli, health, video
from sightline.config import Settings
from sightline.rigid import LOCAL_FRAME_ID, Rigid
from sightline.run import quaternion, run, write_tum
from synthetic import FPS, HFOV_DEG, Sequence, absolute_trajectory_error, path_length, write_video

FRAMES = 90
SETTINGS = Settings().updated(
    {"device.threads": 4, "dense.enabled": False, "video.hfov_deg": HFOV_DEG}
)


@dataclass
class Run:
    folder: Path
    video: Path
    summary: dict[str, Any]


@pytest.fixture(scope="module")
def finished(room_sequence: Sequence, tmp_path_factory: pytest.TempPathFactory) -> Run:
    root = tmp_path_factory.mktemp("run")
    path = root / "room.mp4"
    write_video(path, room_sequence.images[:FRAMES])
    folder = root / "out"
    summary = run(path, folder, SETTINGS, quiet=True)
    return Run(folder, path, summary)


def _frames(folder: Path) -> list[dict[str, Any]]:
    lines = [json.loads(line) for line in (folder / "log.jsonl").read_text().splitlines()]
    return [line for line in lines if "f" in line]


def test_the_video_is_read_back_as_written(room_sequence: Sequence, finished: Run) -> None:
    info = video.probe(finished.video)
    assert (info.width, info.height) == (640, 360) and info.fps == pytest.approx(FPS)
    assert info.frames == FRAMES and info.quarter_turns == 0
    calib = video.calibration(info, SETTINGS.video)
    assert calib.assumed and calib.distortion.size == 0
    np.testing.assert_allclose(calib.camera.K, room_sequence.camera.K)
    decoded = list(video.frames(info, SETTINGS.video, calib))
    assert [index for index, _, _ in decoded] == list(range(FRAMES))
    first = decoded[0][2]
    assert first.dtype == np.uint8 and first.shape == (360, 640)
    error = np.abs(first.astype(float) - room_sequence.images[0].astype(float))
    assert float(np.mean(error)) < 3.0  # H.264 at a low crf: close to lossless


def test_a_run_writes_its_directory(finished: Run) -> None:
    folder, summary = finished.folder, finished.summary
    for name in (
        "log.jsonl", "run.json", "settings.toml", "trajectory.tum", "keyframes.tum",
        "landmarks.ply", "verify.json", "health.txt", "health.json",
    ):  # fmt: skip
        assert (folder / name).is_file(), name
    assert summary["frames"] == FRAMES and summary["segments"] == 1
    assert summary["tracked_share"] > 0.85 and not summary["failed_stages"]
    meta = json.loads((folder / "run.json").read_text())
    assert meta["status"] == "done" and meta["processed"] == [640, 360]
    assert tomllib.loads((folder / "settings.toml").read_text())["video"]["hfov_deg"] == HFOV_DEG


def test_every_frame_s_line_has_its_prior_and_its_posterior(finished: Run) -> None:
    frames = _frames(finished.folder)
    assert [line["f"] for line in frames] == list(range(FRAMES))
    posed = [line for line in frames if "c" in line]
    assert len(posed) > 0.85 * FRAMES
    predicted = [line for line in posed if "pc" in line]
    assert len(predicted) >= len(posed) - 3
    for line in predicted:
        assert len(line["pc"]) == 3 and len(line["pq"]) == 4 and len(line["q"]) == 4
        assert line["s"] == "tracking" and "inliers" in line["m"]
    # The posterior stays near the prior: a constant-velocity camera, measured every frame.
    miss = [np.linalg.norm(np.subtract(line["c"], line["pc"])) for line in predicted]
    step = np.linalg.norm(np.diff([line["c"] for line in posed], axis=0), axis=1)
    assert np.median(miss) < np.median(step)


def test_the_trajectory_is_the_true_path(room_sequence: Sequence, finished: Run) -> None:
    rows = np.loadtxt(finished.folder / "trajectory.tum", ndmin=2)
    frames = np.round(rows[:, 0] * FPS).astype(int)
    truth = np.array([room_sequence.poses[f].origin_in_target() for f in frames])
    error, _ = absolute_trajectory_error(rows[:, 1:4], truth)
    assert error < 0.005 * path_length(truth)
    np.testing.assert_allclose(np.linalg.norm(rows[:, 4:8], axis=1), 1.0, atol=1e-6)


def test_the_external_check_and_the_report_agree_the_run_is_sound(finished: Run) -> None:
    """The trajectory explains the video's own SIFT matches as well as the images do, the
    estimator's account of itself is consistent with that, and the verdict says so."""
    values = health.report(finished.folder)
    external = values["external"]
    assert external["local_px"] < 2.0 * external["images_own_px"] + 0.5
    assert values["measurement"]["explained_share"] > 0.8
    assert values["measurement"]["adjustment_rms_px"] < 0.5
    assert values["verdict"]["level"] == "ok", values["verdict"]
    text = health.render(values)
    assert "external check" in text and "prior -> posterior" in text


def test_a_run_measures_its_field_of_view_and_then_reads_the_whole_video(
    room_sequence: Sequence, tmp_path: Path
) -> None:
    """Without a given field of view the first stretch is mapped at a guess and measured;
    the run proper then starts again from the first frame."""
    path = tmp_path / "room.mp4"
    write_video(path, room_sequence.images)
    settings = SETTINGS.updated(
        {"video.hfov_deg": 0.0, "video.calibrate_keyframes": 10, "output.verify": False}
    )
    summary = run(path, tmp_path / "out", settings, quiet=True)
    meta = json.loads((tmp_path / "out" / "run.json").read_text())
    assert meta["focal_calibration"]["determined"]
    assert abs(meta["focal_calibration"]["hfov_deg"] - HFOV_DEG) < 4.0
    assert summary["frames"] == len(room_sequence.images) and summary["tracked_share"] > 0.85


def test_the_landmarks_are_a_binary_ply(finished: Run) -> None:
    from sightline.ply import read_ply

    data = read_ply(finished.folder / "landmarks.ply")
    assert len(data["xyz"]) == finished.summary["landmarks_written"] > 500
    assert np.all(np.isfinite(data["xyz"]))


def test_the_config_command_prints_every_setting(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["config"]) == 0
    assert tomllib.loads(capsys.readouterr().out)["mapping"]["ba_window"] == 10


def test_the_run_command_refuses_a_missing_video(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["run", "no-such-video.mp4"]) == 2
    assert "no such video" in capsys.readouterr().err


def test_a_nonfinite_row_is_not_written_to_the_trajectory(tmp_path: Path) -> None:
    good = Rigid(LOCAL_FRAME_ID, 0, np.eye(3), np.zeros(3))
    assert write_tum(tmp_path / "t.tum", [(0.0, good), (float("nan"), good)]) == 1
    assert len((tmp_path / "t.tum").read_text().splitlines()) == 2
    assert quaternion(np.eye(3)) == [0.0, 0.0, 0.0, 1.0]
