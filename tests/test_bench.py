"""Bench workflow: core import isolation, archive round trip, commands and viewer (headless)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from sightline import Estimator, Frame, MapState
from sightline.bench.archive import StepHistory, load_result, save_result
from sightline.bench.demo import build_scene, demo_config


def test_core_imports_without_decoder_or_gui() -> None:
    code = (
        "import sys\n"
        "class Block:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] in ('av', 'matplotlib'):\n"
        "            raise ImportError('blocked ' + name)\n"
        "sys.meta_path.insert(0, Block())\n"
        "import sightline, sightline.pipeline\n"
        "assert not any(m.split('.')[0] in ('av', 'matplotlib') for m in sys.modules)\n"
        "print('ok')\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "ok"


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, MapState, StepHistory]:
    folder = tmp_path_factory.mktemp("run")
    camera, images, _ = build_scene(folder, frames=24, width=640, height=480, seed=7)
    est = Estimator(demo_config(False))
    rows = []
    snap = None
    for i, img in enumerate(images):
        snap = est.step(Frame(frame_id=i, timestamp_s=i / 30, image=img, camera=camera))
        rows.append((snap, 0.01))
    assert snap is not None
    history = StepHistory.from_snapshots(rows)
    path = save_result(folder / "map.npz", snap.map, history, metadata={"note": "test"})
    return path, snap.map, history


def test_archive_round_trip_without_pickle(run) -> None:  # type: ignore[no-untyped-def]
    path, state, history = run
    with np.load(path, allow_pickle=False) as raw:
        assert int(raw["format_version"]) == 3
    loaded = load_result(path)
    np.testing.assert_array_equal(loaded.landmark_ids, state.landmarks.ids)
    np.testing.assert_allclose(loaded.landmark_covariances, state.landmarks.covariances)
    np.testing.assert_array_equal(loaded.voxel_indices, state.occupancy.indices())
    np.testing.assert_array_equal(loaded.voxel_log_odds, state.occupancy.log_odds)
    np.testing.assert_allclose(loaded.keyframe_centres, state.keyframe_centres)
    np.testing.assert_array_equal(loaded.history.frame_ids, history.frame_ids)
    assert loaded.history.statuses == history.statuses and loaded.metadata == {"note": "test"}


def test_viewer_renders_empty_populated_and_filtered_maps(run, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from sightline.bench.review import result_from_map
    from sightline.bench.view import build_figure, draw_scene, ellipsoid, main

    path, _, _ = run
    figure, axis = build_figure(load_result(path), show_landmarks=True)
    counts = draw_scene(
        axis, load_result(path), threshold=0.999999, colour="probability"
    )  # a voxel threshold that selects nothing
    assert counts["voxels"] == 0
    plt.close(figure)
    figure, _ = build_figure(result_from_map(MapState.empty()))
    plt.close(figure)
    colours = ("intensity", "probability", "uncertainty", "surface", "surface-sigma", "surface-mix")
    for colour in colours:
        figure, _ = build_figure(load_result(path), colour=colour)
        plt.close(figure)
    assert (
        main(
            [
                str(path),
                "--save",
                str(tmp_path / "preview.png"),
                "--landmarks",
                "--colour",
                "uncertainty",
            ]
        )
        == 0
    )
    assert (tmp_path / "preview.png").stat().st_size > 10_000
    cov = np.diag([4.0, 1.0, 0.25])
    pts = ellipsoid(np.zeros(3), cov, max_axis=100.0)
    assert pts is not None
    np.testing.assert_allclose(
        np.max(np.abs(pts), axis=0), np.sqrt(7.815 * np.diag(cov)), rtol=0.05
    )


def test_video_command_and_reload(tmp_path: Path) -> None:
    pytest.importorskip("av")
    from sightline.bench.video import encode_video, process_video

    _, images, _ = build_scene(tmp_path, frames=20, width=640, height=480, seed=7)
    video = encode_video(tmp_path / "scene.mp4", images, fps=30.0)
    # A folder that does not exist yet is made before the first frame (the files are
    # written after the last one).
    summary = process_video(
        video,
        tmp_path / "decoded.npz",
        camera_path=tmp_path / "camera.json",
        config=demo_config(True),
        review=tmp_path / "review",
        dump=tmp_path / "run" / "dump" / "online.pkl",
    )
    assert summary["input_frames"] == 20 and summary["accepted_frames"] > 10
    assert (tmp_path / "run" / "dump" / "online.pkl").stat().st_size > 0
    loaded = load_result(tmp_path / "decoded.npz")
    assert loaded.history.frame_ids.size == 20 and loaded.metadata["decoded_size"] == [640, 480]
    assert (tmp_path / "review" / "diagnostics.png").exists()
    assert np.isfinite(loaded.history.timestamps_s).all() and np.all(
        np.diff(loaded.history.timestamps_s) > 0
    )

    # Live/review artifacts: one log line per frame, one prior/posterior panel per revision.
    review = tmp_path / "review"
    frames_log = (review / "frames.jsonl").read_text().splitlines()
    updates_log = (review / "updates.jsonl").read_text().splitlines()
    assert len(frames_log) == 20
    # The offline global refinement commits one extra revision after the last
    # frame, which the per-frame update log does not contain.
    assert len(updates_log) in (loaded.map_revision, loaded.map_revision - 1)
    update_panels = len(list((review / "updates").glob("rev_*.png")))
    assert update_panels in (loaded.map_revision, loaded.map_revision - 1)
    assert (review / "live.png").exists() and (review / "map_updates.mp4").exists()
    # Mid-run view (self-refreshing page + rolling health chart) and the 3D growth animation.
    assert "live_health.png" in (review / "live.html").read_text()
    assert (review / "live_health.png").stat().st_size > 5_000
    assert len(list((review / "surface").glob("rev_*.npz"))) == update_panels
    assert (review / "map_growth.mp4").stat().st_size > 5_000

    # The frame log reads back whole with ``keys=None``; the default keeps the browser's keys.
    from sightline.bench.review import frame_records

    records = frame_records(review, keys=None)
    assert len(records) == 20 and "t" in records[0] and "t" not in frame_records(review)[0]

    from sightline.bench.report import main as report_main

    assert report_main([str(tmp_path / "decoded.npz"), "--review", str(review)]) == 0
    text = (tmp_path / "REPORT.md").read_text()
    for heading in ("## 2. Outcome", "## 4. Timeline", "## 6. Gaps", "## 7. Selected prior"):
        assert heading in text
    assert "](review/updates/rev_" in text  # links are relative to the report
    account = (review / "FRAMES.md").read_text()
    # One table row per frame, one section per per-frame revision, the decision spelled out.
    assert account.count("](frames/frame_") == 20
    assert account.count("## Revision ") == update_panels
    assert "translational flow" in account or "total flow" in account
    assert "{" not in text.split("## 3.")[1].split("## 4.")[0]  # every parameter was filled in


def test_scaled_video_carries_intrinsics_and_clears_stale_panels(tmp_path: Path) -> None:
    """--scale resizes frames with their intrinsics; a rerun drops an older run's panels."""
    pytest.importorskip("av")
    from sightline.bench.review import update_counts
    from sightline.bench.video import encode_video, load_calibration, process_video

    _, images, _ = build_scene(tmp_path, frames=14, width=640, height=480, seed=7)
    video = encode_video(tmp_path / "scene.mp4", images, fps=30.0)
    review = tmp_path / "review"
    (review / "updates").mkdir(parents=True)
    stale = review / "updates" / "rev_00999.png"
    stale.write_bytes(b"stale panel of an earlier, longer run")
    process_video(
        video,
        tmp_path / "half.npz",
        camera_path=tmp_path / "camera.json",
        config=demo_config(True),
        review=review,
        scale=0.5,
    )
    assert not stale.exists()
    loaded = load_result(tmp_path / "half.npz")
    full = load_calibration(tmp_path / "camera.json", 640, 480).camera
    assert loaded.metadata["processed_size"] == [320, 240] and loaded.metadata["scale"] == 0.5
    k = np.asarray(loaded.metadata["K"])
    # u' = (u + 1/2) s - 1/2: focal lengths scale, the principal point keeps its pixel-centre.
    np.testing.assert_allclose(k[0, 0], 0.5 * full.fx)
    np.testing.assert_allclose(k[0, 2], (full.cx + 0.5) * 0.5 - 0.5)
    with pytest.raises(ValueError):
        process_video(video, tmp_path / "bad.npz", camera_path=tmp_path / "camera.json", scale=2.0)
    # Surface counts are read from the current keys.
    assert update_counts({"surface_prior": 5, "surface_posterior": 7, "surface_new": 3}) == (
        5,
        7,
        3,
        0,
    )


def test_surface_vertices_lie_on_the_surface_and_off_the_voxel_lattice() -> None:
    """Per-cell vertices of a planar field stay on the plane and leave the centre lattice."""
    from sightline.bench.view import surface_zero_crossings

    h = 0.5
    grid = np.stack(np.meshgrid(*(np.arange(-6, 7),) * 3, indexing="ij"), axis=-1).reshape(-1, 3)
    centres = h * (grid + 0.5)
    normal = np.array([0.36, 0.48, 0.8])
    distance = (centres @ normal - 0.3).astype(np.float32)
    near = np.abs(distance) < 2.0 * h
    args = (grid[near], distance[near], np.ones(near.sum(), np.float32))
    grey = np.full(near.sum(), 0.5, np.float32)

    def lattice_share(points: np.ndarray) -> float:
        offset = np.abs(points / h - 0.5 - np.rint(points / h - 0.5))
        return float(np.mean(np.sum(offset < 1e-9, axis=1) >= 2))

    raw, _, _ = surface_zero_crossings(*args, grey, h, 10**6, 1e9, vertices=False)
    merged, sigma, _ = surface_zero_crossings(*args, grey, h, 10**6, 1e9)
    for points in (raw, merged):  # linear field: interpolation and averaging are exact
        np.testing.assert_allclose(points @ normal - 0.3, 0.0, atol=1e-6)
    assert lattice_share(raw) == 1.0 and lattice_share(merged) < 0.05
    assert merged.shape[0] > 0 and np.allclose(sigma, 1.0)
    # A lone crossing has no cell to be merged in and is passed through exactly once.
    pair = np.array([[0, 0, 0], [1, 0, 0]])
    lone, _, _ = surface_zero_crossings(
        pair, np.array([-0.1, 0.3], np.float32), np.ones(2, np.float32), grey[:2], h, 10, 1e9
    )
    np.testing.assert_allclose(lone, [[h * 0.5 + h * 0.25, 0.25, 0.25]])


def test_posterior_sigma_is_the_estimation_sigma_in_voxel_edges() -> None:
    """1/sqrt(W) for surface evidence; cells without evidence are inf."""
    from sightline.occupancy import posterior_sigma_voxels

    sigma = posterior_sigma_voxels(np.array([0.0, 1.0, 4.0]))
    assert np.isinf(sigma[0])
    np.testing.assert_allclose(sigma[1:], [1.0, 0.5])


def test_surface_mesh_of_a_sphere_is_closed_manifold_and_on_the_surface() -> None:
    """Surface nets on a sphere field: every edge in two quads, Euler characteristic 2."""
    from sightline.bench.view import surface_mesh

    h, radius = 0.25, 2.0
    grid = np.stack(np.meshgrid(*(np.arange(-12, 12),) * 3, indexing="ij"), axis=-1).reshape(-1, 3)
    distance = (np.linalg.norm(h * (grid + 0.5), axis=1) - radius).astype(np.float32)
    near = np.abs(distance) < 2.0 * h
    ones = np.ones(near.sum(), np.float32)
    grey = np.full(ones.size, 0.5, np.float32)
    vertices, quads, _, _ = surface_mesh(grid[near], distance[near], ones, grey, h, 1e9)
    used = np.unique(quads)
    edges = np.sort(np.stack([quads, np.roll(quads, -1, axis=1)], axis=2).reshape(-1, 2), axis=1)
    unique_edges, uses = np.unique(edges, axis=0, return_counts=True)
    assert np.all(uses == 2)  # closed and manifold: no border, no fin
    assert used.size - unique_edges.shape[0] + quads.shape[0] == 2  # V - E + F of a sphere
    np.testing.assert_allclose(np.linalg.norm(vertices[used], axis=1), radius, atol=0.05 * h)


def test_frame_browser_inlines_every_record() -> None:
    from sightline.bench.review import build_frame_page

    rows = [{"frame": 3, "status": "tracking", "reason": "pose accepted", "keyframe": False}]
    page = build_frame_page(rows)
    assert "__ROWS__" not in page
    assert '"frame": 3' in page
    assert "frames/frame_" in page  # the image pattern the browser resolves per frame


def test_segment_runs_split_a_recurring_label() -> None:
    """A segment returned to later is two runs: its passes are never joined by a drawn line."""
    from sightline.bench.view import segment_runs

    runs = segment_runs([0, 0, 1, 1, 1, 0, 2])
    assert runs == [(0, slice(0, 2)), (1, slice(2, 5)), (0, slice(5, 6)), (2, slice(6, 7))]
    assert segment_runs([]) == []


def test_frame_records_select_keys_and_skip_blank_lines(tmp_path: Path) -> None:
    from sightline.bench.review import frame_records

    log = tmp_path / "frames.jsonl"
    log.write_text('{"frame": 0, "status": "tracking", "x_private": 1}\n\n{"frame": 1}\n')
    assert frame_records(tmp_path) == [{"frame": 0, "status": "tracking"}, {"frame": 1}]
    assert frame_records(tmp_path, keys=None)[0]["x_private"] == 1


def test_settings_file_round_trips_and_bad_settings_are_named(tmp_path: Path) -> None:
    """The printed settings file loads back to the defaults; a wrong name or type is an error."""
    from sightline.bench.video import load_settings, settings_toml
    from sightline.frames import Config

    path = tmp_path / "settings.toml"
    path.write_text(settings_toml(), encoding="utf-8")
    assert load_settings(path, []) == Config()
    changed = load_settings(path, ["ba_window=12", "dense=false", "pixel_sigma_px=0.8"])
    assert (changed.ba_window, changed.dense, changed.pixel_sigma_px) == (12, False, 0.8)
    for wrong in (["no_such_setting=1"], ["ba_window=1.5"], ["dense=maybe"], ["ba_window"]):
        with pytest.raises(ValueError):
            load_settings(None, wrong)
    with pytest.raises(ValueError):
        load_settings(None, ["ba_window=0"])  # the constructor's own validation


def test_one_command_reaches_every_tool(capsys: pytest.CaptureFixture[str]) -> None:
    """`sightline` lists its commands, each importable with a main; unknown names are errors."""
    import importlib

    from sightline.bench.cli import COMMANDS, main

    assert main([]) == 2 and main(["--help"]) == 0
    listed = capsys.readouterr().out
    assert all(name in listed for name in COMMANDS)
    for module, _ in COMMANDS.values():
        assert callable(importlib.import_module(f"sightline.bench.{module}").main)
    assert main(["settings"]) == 0 and "pixel_sigma_px = " in capsys.readouterr().out
    assert main(["no-such-command"]) == 2
