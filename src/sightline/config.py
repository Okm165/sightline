"""Settings: nested sections of typed, documented fields, read from TOML and ``key=value``.

Every field carries its documentation (``option(default, doc)``), so ``sightline config``
prints a complete, commented TOML file and nothing about a setting lives anywhere else.
A run resolves its settings once - defaults, then a TOML file, then command-line
assignments - and writes the result into the run directory, so a run states exactly what
produced it.

    [device]            where the work runs (GPU/CPU, threads)
    [video]             what is read (resize, frame rate, range, camera)
    [frontend]          the measurements (SIFT keypoints, the depth model)
    [tracking]          per-frame pose
    [keyframes]         when a frame becomes a keyframe
    [mapping]           landmarks and the sliding-window bundle adjustment
    [dense]             dense depth and surface fusion
    [output]            what the run does beyond its map (the external check)
"""

from __future__ import annotations

import dataclasses
import tomllib
from collections.abc import Iterable
from collections.abc import Mapping as MappingType
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any, TypeVar, get_type_hints

T = TypeVar("T")


def option(default: T, doc: str) -> T:
    """A settings field with its documentation."""
    return field(default=default, metadata={"doc": doc})


@dataclass(frozen=True, slots=True)
class Device:
    """The host: which GPUs the dense surface may use, and how many CPU threads."""

    exclude: str = option(
        "",
        'GPUs never used, comma-separated: indices ("1") or, robustly, PCI buses ("pci:3b") - '
        "runtimes number GPUs differently, the bus is the physical card",
    )
    threads: int = option(
        8, "CPU threads: feature extraction workers, OpenCV and BLAS (0 = library default)"
    )


@dataclass(frozen=True, slots=True)
class Video:
    """What is read: the image size, frame rate, time range and camera of the video."""

    max_size: int = option(
        0, "downscale so the longer image side is at most this (0 = full decoded resolution)"
    )
    max_fps: float = option(
        0.0, "skip frames so at most this many per second are processed (0 = every frame)"
    )
    start_s: float = option(0.0, "first second of the video to process")
    duration_s: float = option(0.0, "seconds to process from start_s (0 = to the end)")
    camera: str = option(
        "", "calibration JSON (fx, fy, cx, cy, width, height[, distortion]); empty = assume hfov"
    )
    hfov_deg: float = option(
        0.0,
        "horizontal field of view without a calibration file; 0 = measure it from the video "
        "(a short first pass whose adjusted reprojection cost is profiled over the focal length)",
    )
    distortion_k1: float = option(
        0.0,
        "radial distortion of the lens without a calibration file (one coefficient, "
        "x_d = x_u (1 + k1 r^2) in normalised coordinates); measured with the field of view "
        "when hfov_deg = 0.  Frames are undistorted before tracking",
    )
    calibrate_keyframes: int = option(
        100,
        "keyframes the focal-length pass maps (hfov_deg = 0).  Forty left the cost profile "
        "flat (an apartment video: 77 deg; 100 keyframes gave 80.4-81.5, and the room height in "
        "map units stays constant only at 81 - at 77 it grew x7 in 100 s)",
    )
    calibrate_max_s: float = option(90.0, "longest stretch of video the focal-length pass reads")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True, slots=True)
class Frontend:
    """The measurements: SIFT keypoints of every frame, and a depth for each keyframe's."""

    max_features: int = option(
        2000, "keypoints kept per frame (the strongest; more is slower and denser)"
    )
    depth_model: str = option(
        "Ruicheng/moge-2-vitl-normal",
        "the single-image depth model that measures the map's scale (a MoGe-2 checkpoint: a "
        "Hugging Face id or a local path; needs a GPU); empty maps without it",
    )
    depth_point_sigma: float = option(
        0.03, "noise of the model's depth within one image, relative (measured: 3 %)"
    )
    depth_image_sigma: float = option(
        0.05, "noise of one image's depth scale, relative (measured: 5 % between keyframes)"
    )

    def check(self) -> None:
        _require(self.max_features >= 50, "frontend.max_features >= 50")
        _require(self.depth_point_sigma > 0 and self.depth_image_sigma > 0, "depth sigmas > 0")


@dataclass(frozen=True, slots=True)
class Tracking:
    """Per-frame pose: the posterior of the matched landmarks and bearings under a
    constant-velocity prior; and the two-view start of a map."""

    pixel_sigma_px: float = option(
        1.0,
        "keypoint noise [px] before the run measures it from the window adjustment's residuals",
    )
    pose_sigma_factor: float = option(
        2.0, "a pose is accepted when its own image uncertainty is at most this many pixel sigmas"
    )
    min_inliers: int = option(12, "PnP inliers a pose needs (the covariance test decides the rest)")
    reinit_after_s: float = option(
        0.6,
        "seconds without a pose before a new map segment is initialised; the SIFT+PnP "
        "relocalisation runs on every lost frame, so a longer wait is more chances to keep "
        "the map and its gauge (0.3 s was 18 frames at 60 fps, fewer than the attempts one "
        "solve takes on a contended host)",
    )
    init_min_tracks: int = option(150, "tracks a two-view initialisation needs")
    init_min_inliers: int = option(100, "essential-matrix inliers it needs")
    init_min_parallax_deg: float = option(1.0, "median rotation-compensated ray angle it needs")

    def check(self) -> None:
        _require(self.pixel_sigma_px > 0 and self.pose_sigma_factor > 0, "tracking sigmas > 0")
        _require(self.min_inliers >= 6, "tracking.min_inliers >= 6")
        _require(self.reinit_after_s >= 0, "tracking.reinit_after_s >= 0")
        _require(8 <= self.init_min_inliers <= self.init_min_tracks, "init inliers in [8, tracks]")


@dataclass(frozen=True, slots=True)
class Keyframes:
    """When a frame becomes a keyframe (any criterion; flows are fractions of the diagonal)."""

    translation_flow: float = option(0.025, "rotation-compensated RMS flow since the keyframe")
    total_flow: float = option(0.06, "total RMS flow since the keyframe")
    min_support: float = option(
        0.5, "landmarks the pose explains, as a share of the first frame's after the keyframe"
    )

    def check(self) -> None:
        _require(0 < self.translation_flow <= self.total_flow, "0 < translation_flow <= total")
        _require(0 < self.min_support < 1, "keyframes.min_support in (0, 1)")


@dataclass(frozen=True, slots=True)
class Mapping:
    """Landmarks and the sliding-window bundle adjustment."""

    ba_window: int = option(10, "newest keyframes adjusted at every keyframe")
    ba_fixed: int = option(
        10, "older keyframes held fixed as the window's gauge (only those sharing its points)"
    )
    ba_iterations: int = option(10, "Levenberg-Marquardt iterations per window adjustment")
    min_landmark_views: int = option(2, "keyframe views a new landmark needs")
    max_relative_sigma: float = option(
        0.1,
        "a pose's centre sigma relative to its depth must be below this (PnP weighs "
        "landmarks by their covariance)",
    )
    insert_relative_sigma: float = option(
        0.2,
        "a new landmark's depth sigma relative to its depth must be below this to enter the "
        "map (looser than a pose's bound: the covariance carries the extra uncertainty into "
        "PnP and BA, and the alternative was a map covering ~10 % of what the tracker sees - "
        "the starvation behind the losses, failed relocalisations and 24 gauge resets)",
    )
    global_ba: bool = option(
        True, "after the last frame, a sweep of window adjustments over every keyframe"
    )
    close_loops: bool = option(
        True,
        "after the last frame, link keyframes that see the same place again (the video is "
        "read a second time) and correct the map over a Sim(3) pose graph",
    )
    smooth_path: bool = option(
        True,
        "smooth the final path: each frame's PnP precision against a constant-velocity model "
        "whose acceleration noise is measured from the path (removes per-frame jitter)",
    )

    def check(self) -> None:
        _require(self.ba_window >= 2 and self.ba_fixed >= 2, "mapping: ba_window, ba_fixed >= 2")
        _require(self.ba_iterations >= 1, "mapping.ba_iterations >= 1")
        _require(self.min_landmark_views >= 2, "mapping.min_landmark_views >= 2")
        _require(self.max_relative_sigma > 0, "mapping.max_relative_sigma > 0")
        _require(self.insert_relative_sigma > 0, "mapping.insert_relative_sigma > 0")


@dataclass(frozen=True, slots=True)
class Dense:
    """The dense surface: GPU plane-sweep stereo between keyframes at their final poses,
    fused into a TSDF field."""

    enabled: bool = option(True, "build the dense surface (needs PyTorch and a GPU)")
    device: str = option(
        "auto", '"auto" (the allowed GPU with the most memory and idle time to give) or "cuda:N"'
    )
    min_free_gb: float = option(
        2.0, "the least free memory a GPU may have and still get the surface"
    )
    max_size: int = option(
        0,
        "keyframes are downscaled so the long side is at most this (0 = the video's own "
        "resolution)",
    )
    sources: int = option(4, "neighbouring keyframes each depth map is matched against")
    planes: int = option(64, "inverse-depth hypotheses")
    window: int = option(0, "ZNCC window [px, odd]; 0 = 7 px per 960 px of image (scale-invariant)")
    min_consistent: int = option(2, "source views whose depth must agree for a pixel to be kept")
    voxels_per_depth: float = option(
        300.0,
        "voxel size = median scene depth / this (the mesh's detail: 2x this is 4x the "
        "voxels; the budget dense.max_voxels caps the memory, so a small card prunes "
        "instead of failing)",
    )
    trunc_voxels: float = option(4.0, "TSDF truncation [voxels]")
    max_voxels: int = option(
        0,
        "voxel budget (lowest weight pruned beyond it); 0 = fitted to the surface GPU's free "
        "memory (~52 B/voxel plus the sweep), so a roomy card stores a much fuller field",
    )

    def check(self) -> None:
        _require(self.sources >= 1 and self.planes >= 8, "dense: sources >= 1, planes >= 8")
        _require(
            self.window == 0 or (self.window >= 3 and self.window % 2 == 1),
            "dense.window 0 or odd >= 3",
        )
        _require(self.voxels_per_depth > 0 and self.trunc_voxels > 0, "dense voxel settings > 0")
        _require(self.max_voxels >= 0, "dense.max_voxels >= 0")
        _require(self.max_size >= 0, "dense.max_size >= 0")


@dataclass(frozen=True, slots=True)
class Output:
    """What a run does beyond its map."""

    verify: bool = option(
        True,
        "after the run, score the trajectory against the video itself (frames are read and "
        "matched again, independently of the map): verify.json, and the health verdict",
    )


@dataclass(frozen=True, slots=True)
class Settings:
    """Every section: ``settings.video.max_size``.  Immutable; see :meth:`updated`."""

    device: Device = field(default_factory=Device)
    video: Video = field(default_factory=Video)
    frontend: Frontend = field(default_factory=Frontend)
    tracking: Tracking = field(default_factory=Tracking)
    keyframes: Keyframes = field(default_factory=Keyframes)
    mapping: Mapping = field(default_factory=Mapping)
    dense: Dense = field(default_factory=Dense)
    output: Output = field(default_factory=Output)

    def __post_init__(self) -> None:
        for f in fields(self):
            section = getattr(self, f.name)
            expected = type(f.default_factory())  # type: ignore[operator]
            if not isinstance(section, expected):
                raise TypeError(f"[{f.name}] must be a {expected.__name__}")
            _validate(f.name, section)

    def __reduce__(self) -> tuple[Any, ...]:
        return (_from_dict, (self.as_dict(),))

    def as_dict(self) -> dict[str, dict[str, Any]]:
        return {f.name: dataclasses.asdict(getattr(self, f.name)) for f in fields(self)}

    def updated(self, values: MappingType[str, Any]) -> Settings:
        """A copy with values replaced; keys are ``"section.field"`` or nested mappings.

        A value may be text (from a command line); it is read as the field's type.
        """
        nested: dict[str, dict[str, Any]] = {}
        for key, value in values.items():
            if isinstance(value, MappingType):
                nested.setdefault(key, {}).update(value)
                continue
            section, dot, name = key.partition(".")
            if not dot:
                raise ValueError(f"a setting is SECTION.FIELD, not {key!r}")
            nested.setdefault(section, {})[name] = value
        sections = {f.name: getattr(self, f.name) for f in fields(self)}
        for section, changes in nested.items():
            if section not in SECTIONS:
                raise ValueError(f"unknown section [{section}]; sections: {', '.join(SECTIONS)}")
            current = sections[section]
            known = [f.name for f in fields(current)]
            unknown = sorted(set(changes) - set(known))
            if unknown:
                raise ValueError(
                    f"unknown setting {section}.{', '.join(unknown)}; "
                    f"[{section}] has {', '.join(known)}"
                )
            hints = get_type_hints(type(current))
            sections[section] = replace(
                current,
                **{
                    name: _coerce(f"{section}.{name}", hints[name], value)
                    for name, value in changes.items()
                },
            )
        return Settings(**sections)

    def changed(self) -> dict[str, Any]:
        """Every value that differs from its default, as ``section.field: value``."""
        default = Settings().as_dict()
        return {
            f"{name}.{key}": value
            for name, section in self.as_dict().items()
            for key, value in section.items()
            if default[name][key] != value
        }

    def to_toml(self, *, docs: bool = True) -> str:
        lines: list[str] = []
        for f in fields(self):
            section = getattr(self, f.name)
            doc = type(section).__doc__ or ""
            if docs and doc and not doc.startswith(type(section).__name__ + "("):
                lines += [f"# {line.strip()}".rstrip() for line in doc.strip().splitlines()]
            lines.append(f"[{f.name}]")
            for item in fields(section):
                if docs:
                    lines.append(f"# {item.metadata.get('doc', '')}")
                lines.append(f"{item.name} = {_toml_value(getattr(section, item.name))}")
            lines.append("")
        return "\n".join(lines)


def _from_dict(values: dict[str, dict[str, Any]]) -> Settings:
    """Unpickle by name: unknown fields are dropped, missing ones take their defaults."""
    sections = {}
    for name, cls in SECTIONS.items():
        known = {f.name for f in fields(cls)}
        sections[name] = cls(**{k: v for k, v in values.get(name, {}).items() if k in known})
    return Settings(**sections)


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(value, tuple | list):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    return repr(value)


def _coerce(name: str, kind: Any, value: Any) -> Any:
    """``value`` as a field of type ``kind`` (bool, int, float, str or a tuple of them)."""
    if kind is bool:
        if isinstance(value, str):
            truth = {"true": True, "false": False, "1": True, "0": False}.get(value.strip().lower())
            if truth is None:
                raise ValueError(f"{name} is true or false, not {value!r}")
            return truth
        if not isinstance(value, bool):
            raise ValueError(f"{name} is true or false, not {value!r}")
        return value
    if kind is str:
        return str(value)
    if kind in (int, float):
        if isinstance(value, bool):
            raise ValueError(f"{name} is a {kind.__name__}, not {value!r}")
        try:
            number = float(value) if isinstance(value, str) else value
        except ValueError:
            raise ValueError(f"{name} is a {kind.__name__}, not {value!r}") from None
        if not isinstance(number, int | float):
            raise ValueError(f"{name} is a {kind.__name__}, not {value!r}")
        if kind is int:
            if not float(number).is_integer():
                raise ValueError(f"{name} is an int, not {value!r}")
            return int(number)
        return float(number)
    origin = getattr(kind, "__origin__", None)
    if origin is tuple:
        item = kind.__args__[0]
        items = value.split(",") if isinstance(value, str) else list(value)
        return tuple(_coerce(name, item, v) for v in items if str(v).strip() != "")
    return value


def _validate(name: str, section: Any) -> None:
    hints = get_type_hints(type(section))
    for f in fields(section):
        value = getattr(section, f.name)
        kind = hints[f.name]
        ok = (
            isinstance(value, bool)
            if kind is bool
            else isinstance(value, int) and not isinstance(value, bool)
            if kind is int
            else isinstance(value, int | float) and not isinstance(value, bool)
            if kind is float
            else isinstance(value, str)
            if kind is str
            else True
        )
        if not ok:
            kind_name = getattr(kind, "__name__", kind)
            raise TypeError(f"{name}.{f.name} must be a {kind_name}, got {value!r}")
        if isinstance(value, float) and value != value:
            raise ValueError(f"{name}.{f.name} is NaN")
    check = getattr(section, "check", None)
    if check is not None:
        check()


SECTIONS: dict[str, type] = {f.name: type(getattr(Settings(), f.name)) for f in fields(Settings)}


def load(path: str | Path | None = None, assignments: Iterable[str] = ()) -> Settings:
    """Defaults, then a TOML file of ``[section]`` tables, then ``section.field=value`` items."""
    settings = Settings()
    if path is not None:
        with Path(path).open("rb") as stream:
            settings = settings.updated(tomllib.load(stream))
    values: dict[str, Any] = {}
    for assignment in assignments:
        key, sep, value = assignment.partition("=")
        if not sep:
            raise ValueError(f"a setting is SECTION.FIELD=VALUE, not {assignment!r}")
        values[key.strip()] = value.strip()
    return settings.updated(values) if values else settings


__all__ = [
    "SECTIONS",
    "Dense",
    "Device",
    "Frontend",
    "Keyframes",
    "Mapping",
    "Output",
    "Settings",
    "Tracking",
    "Video",
    "load",
    "option",
]
