"""Settings: TOML round trips, command-line text, validation and pickling."""

from __future__ import annotations

import dataclasses
import pickle
import tomllib
from pathlib import Path

import pytest

from sightline import config
from sightline.config import SECTIONS, Dense, Mapping, Settings

CHANGED = {
    "video.max_size": 960,
    "mapping.smooth_path": False,
    "tracking.pixel_sigma_px": 0.75,
    "device.exclude": 'a "quoted" \\ value',
}


def test_defaults_round_trip_through_toml() -> None:
    for docs in (True, False):
        text = Settings().to_toml(docs=docs)
        parsed = tomllib.loads(text)
        assert set(parsed) == set(SECTIONS)
        assert Settings().updated(parsed) == Settings()
    documented = Settings().to_toml()
    # Every field is documented in the file the ``config`` command prints.
    for name, section in SECTIONS.items():
        assert f"[{name}]" in documented
        for item in dataclasses.fields(section):
            assert item.metadata.get("doc"), f"{name}.{item.name} has no documentation"
            assert f"# {item.metadata['doc']}" in documented


def test_changed_values_round_trip_through_toml() -> None:
    settings = Settings().updated(CHANGED)
    assert settings.changed() == CHANGED
    assert Settings().updated(tomllib.loads(settings.to_toml())) == settings
    assert Settings().changed() == {}


def test_load_applies_file_then_assignments(tmp_path: Path) -> None:
    path = tmp_path / "settings.toml"
    path.write_text("[video]\nmax_size = 720\nmax_fps = 15.0\n\n[frontend]\nmax_features = 900\n")
    settings = config.load(path, ["video.max_size=1280", " dense.window = 21 "])
    assert settings.video.max_size == 1280  # the command line wins
    assert settings.video.max_fps == 15.0 and settings.frontend.max_features == 900
    assert settings.dense.window == 21
    assert config.load() == Settings()
    assert config.load(None, ["mapping.global_ba=false"]).mapping.global_ba is False
    with pytest.raises(ValueError, match=r"SECTION\.FIELD=VALUE"):
        config.load(None, ["video.max_size"])
    with pytest.raises(FileNotFoundError):
        config.load(tmp_path / "missing.toml")


def test_text_is_read_as_the_fields_type() -> None:
    settings = Settings().updated(
        {
            "frontend.max_features": "500",
            "video.max_size": "1e3",
            "tracking.pixel_sigma_px": "0.5",
            "video.max_fps": "30",
            "mapping.smooth_path": "FALSE",
            "mapping.global_ba": "1",
            "dense.device": "cuda:1",
        }
    )
    assert settings.frontend.max_features == 500 and type(settings.frontend.max_features) is int
    assert settings.video.max_size == 1000 and type(settings.video.max_size) is int
    assert settings.tracking.pixel_sigma_px == 0.5
    assert settings.video.max_fps == 30.0 and type(settings.video.max_fps) is float
    assert settings.mapping.smooth_path is False and settings.mapping.global_ba is True
    # Nested mappings (a parsed TOML file) and dotted keys mix.
    nested = Settings().updated({"video": {"max_size": 640}, "frontend.max_features": 300})
    assert nested.video.max_size == 640 and nested.frontend.max_features == 300


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"frontend.nope": 1}, "unknown setting frontend.nope"),
        ({"nosection.x": 1}, "unknown section"),
        ({"frontend": 1}, "SECTION.FIELD"),
        ({"frontend.max_features": "many"}, "is a int"),
        ({"frontend.max_features": "2.5"}, "is an int"),
        ({"frontend.max_features": True}, "is a int"),
        ({"mapping.smooth_path": "yes"}, "true or false"),
        ({"mapping.smooth_path": 1}, "true or false"),
        ({"tracking.pixel_sigma_px": "nan"}, "NaN"),
        ({"dense.window": 20}, "dense.window"),  # an even window has no centre pixel
        ({"frontend.max_features": 10}, "max_features"),
        ({"tracking.init_min_inliers": 500}, "init inliers"),
        ({"mapping.ba_window": 1}, "ba_window"),
    ],
)
def test_unknown_keys_and_invalid_values_are_named(values: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Settings().updated(values)


def test_sections_are_type_checked() -> None:
    with pytest.raises(TypeError, match="planes"):
        Settings(dense=Dense(planes=2.0))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="smooth_path"):
        Settings(mapping=Mapping(smooth_path="false"))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        Settings(frontend=config.Tracking())  # type: ignore[arg-type]
    with pytest.raises(dataclasses.FrozenInstanceError):
        Settings().video.max_size = 3  # type: ignore[misc]


def test_settings_pickle_by_name() -> None:
    """A pickle survives fields being added or removed (slots dataclasses pickle by position)."""
    settings = Settings().updated(CHANGED)
    assert pickle.loads(pickle.dumps(settings)) == settings
    rebuild, (values,) = settings.__reduce__()
    del values["dense"]["planes"]  # a field the pickling code did not have yet
    values["frontend"]["retired_parameter"] = 0.85  # one this code no longer has
    values["retired_section"] = {"x": 1}
    restored = rebuild(values)
    assert restored.tracking.pixel_sigma_px == 0.75
    assert restored.dense.planes == Dense().planes
    assert restored.mapping.smooth_path is False
