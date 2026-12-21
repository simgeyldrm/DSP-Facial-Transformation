"""Validated local presets derived from the original MATLAB catalog."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass
from numbers import Real
from typing import Literal, get_args

from dsp_facial_studio.effects.contracts import LipstickParams, TintParams, _unit_value

EffectType = Literal["lipstick", "eyeshadow", "blush", "hair_tint"]


@dataclass(frozen=True)
class EffectPreset:
    """A stable ID and the complete color parameters for one local swatch."""

    identifier: str
    display_name: str
    effect_type: EffectType
    target_rgb: tuple[float, float, float]
    default_intensity: float

    def __post_init__(self) -> None:
        if not isinstance(self.identifier, str) or not re.fullmatch(
            r"[a-z][a-z0-9]*(?:[.-][a-z0-9]+)*", self.identifier
        ):
            raise ValueError("Preset identifier must use lowercase ASCII segments.")
        if not isinstance(self.display_name, str) or not self.display_name.strip():
            raise ValueError("Preset display name must be nonempty.")
        if self.effect_type not in get_args(EffectType):
            raise ValueError(f"Unsupported effect type: {self.effect_type!r}.")
        params = TintParams(self.target_rgb, self.default_intensity)
        object.__setattr__(self, "display_name", self.display_name.strip())
        object.__setattr__(self, "target_rgb", params.target_rgb)
        object.__setattr__(self, "default_intensity", params.intensity)

    def parameters(self, intensity: float | None = None) -> TintParams:
        """Resolve a preset to renderer parameters with an optional strength override."""
        kind = LipstickParams if self.effect_type == "lipstick" else TintParams
        return kind(self.target_rgb, self.default_intensity if intensity is None else intensity)


def validate_catalog(entries: Iterable[EffectPreset]) -> tuple[EffectPreset, ...]:
    """Return a stable, immutable catalog after rejecting malformed entries and duplicate IDs."""
    presets = tuple(entries)
    identifiers = set()
    for entry in presets:
        if not isinstance(entry, EffectPreset):
            raise TypeError("Each catalog entry must be an EffectPreset.")
        if entry.identifier in identifiers:
            raise ValueError(f"Duplicate preset identifier: {entry.identifier!r}.")
        identifiers.add(entry.identifier)
    return presets


PRESETS = validate_catalog(
    (
        EffectPreset("lipstick.classic-red", "Classic Red", "lipstick", (0.72, 0.10, 0.15), 0.85),
        EffectPreset("lipstick.nude-pink", "Nude Pink", "lipstick", (0.80, 0.50, 0.52), 0.85),
        EffectPreset("lipstick.burgundy", "Burgundy", "lipstick", (0.42, 0.06, 0.14), 0.85),
        EffectPreset("lipstick.coral", "Coral", "lipstick", (0.93, 0.42, 0.36), 0.85),
        EffectPreset("eyeshadow.plum", "Plum", "eyeshadow", (0.60, 0.40, 0.55), 0.60),
        EffectPreset("eyeshadow.bronze", "Bronze", "eyeshadow", (0.75, 0.50, 0.30), 0.60),
        EffectPreset("eyeshadow.smoky-gray", "Smoky Gray", "eyeshadow", (0.45, 0.45, 0.50), 0.60),
        EffectPreset("blush.rose", "Rose", "blush", (0.90, 0.45, 0.50), 0.25),
        EffectPreset("blush.peach", "Peach", "blush", (0.98, 0.60, 0.45), 0.25),
        EffectPreset("hair.honey-blonde", "Honey Blonde", "hair_tint", (0.78, 0.58, 0.32), 0.90),
        EffectPreset("hair.auburn", "Auburn", "hair_tint", (0.70, 0.22, 0.10), 0.90),
        EffectPreset("hair.ash-blonde", "Ash Blonde", "hair_tint", (0.80, 0.74, 0.60), 0.90),
        EffectPreset("hair.black", "Black", "hair_tint", (0.08, 0.07, 0.07), 0.90),
        EffectPreset("hair.copper", "Copper", "hair_tint", (0.74, 0.37, 0.19), 0.90),
        EffectPreset("hair.silver", "Silver", "hair_tint", (0.73, 0.75, 0.78), 0.90),
    )
)
_PRESET_BY_ID = {preset.identifier: preset for preset in PRESETS}


def get_preset(identifier: str) -> EffectPreset:
    """Look up a local swatch by exact ID."""
    return _PRESET_BY_ID[identifier]


def _frame_number(value: Real, lower: float, upper: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number.")
    if not math.isfinite(value) or not lower <= value <= upper:
        raise ValueError(f"{name} must be in [{lower}, {upper}].")
    return float(value)


@dataclass(frozen=True)
class GlassesPreset:
    """Local procedural frame specification in reference-eye coordinates."""

    identifier: str
    display_name: str
    frame_rgb: tuple[float, float, float]
    lens_rgb: tuple[float, float, float]
    lens_radii: tuple[float, float]
    rim: float
    reference_eyes: tuple[tuple[float, float], tuple[float, float]] = ((-0.5, 0.0), (0.5, 0.0))
    temple_length: float = 0.17
    lens_opacity: float = 0.18
    default_scale: float = 1.0
    scale_range: tuple[float, float] = (0.80, 1.20)
    default_opacity: float = 0.90

    def __post_init__(self) -> None:
        if not isinstance(self.identifier, str) or not re.fullmatch(
            r"glasses\.[a-z][a-z0-9]*(?:-[a-z0-9]+)*", self.identifier
        ):
            raise ValueError("Glasses preset identifier must use the glasses namespace.")
        if not isinstance(self.display_name, str) or not self.display_name.strip():
            raise ValueError("Glasses display name must be nonempty.")
        left, right = self.reference_eyes
        lx, ly = (_frame_number(v, -1.5, 1.5, "reference eye") for v in left)
        rx, ry = (_frame_number(v, -1.5, 1.5, "reference eye") for v in right)
        if ly != ry or not 0.5 <= rx - lx <= 2.0:
            raise ValueError("Reference eyes must be horizontal, ordered and separated.")
        a, b = (_frame_number(v, 0.10, 0.80, "lens radius") for v in self.lens_radii)
        rim = _frame_number(self.rim, 0.012, 0.10, "rim")
        temple = _frame_number(self.temple_length, rim, 0.40, "temple_length")
        if 2 * (a + rim) >= rx - lx:
            raise ValueError("Reference rims must leave room for the bridge.")
        lower, upper = (_frame_number(v, 0.65, 1.40, "scale bound") for v in self.scale_range)
        if lower >= upper:
            raise ValueError("Scale range must have positive width.")
        object.__setattr__(self, "display_name", self.display_name.strip())
        object.__setattr__(self, "frame_rgb", TintParams(self.frame_rgb).target_rgb)
        object.__setattr__(self, "lens_rgb", TintParams(self.lens_rgb).target_rgb)
        object.__setattr__(self, "reference_eyes", ((lx, ly), (rx, ry)))
        object.__setattr__(self, "lens_radii", (a, b))
        object.__setattr__(self, "rim", rim)
        object.__setattr__(self, "temple_length", temple)
        object.__setattr__(
            self, "lens_opacity", _frame_number(self.lens_opacity, 0.0, 0.35, "lens_opacity")
        )
        object.__setattr__(self, "scale_range", (lower, upper))
        object.__setattr__(self, "default_scale", self.validate_scale(self.default_scale))
        object.__setattr__(self, "default_opacity", _unit_value(self.default_opacity, "opacity"))

    def validate_scale(self, value: Real) -> float:
        return _frame_number(value, *self.scale_range, "glasses scale")


def validate_glasses_catalog(entries: Iterable[GlassesPreset]) -> tuple[GlassesPreset, ...]:
    presets = tuple(entries)
    if any(not isinstance(entry, GlassesPreset) for entry in presets):
        raise TypeError("Each glasses entry must be a GlassesPreset.")
    ids = {entry.identifier for entry in presets}
    if len(ids) != len(presets) or ids.intersection(_PRESET_BY_ID):
        raise ValueError("Duplicate glasses preset identifier.")
    return presets


GLASSES_PRESETS = validate_glasses_catalog(
    (
        GlassesPreset(
            "glasses.black-frame",
            "Black Frame",
            (0.08, 0.08, 0.08),
            (0.20, 0.25, 0.30),
            (0.40, 0.40),
            0.029,
        ),
        GlassesPreset(
            "glasses.gold-frame",
            "Gold Frame",
            (0.80, 0.65, 0.30),
            (0.35, 0.25, 0.15),
            (0.42, 0.31),
            0.025,
        ),
    )
)
_GLASSES_BY_ID = {entry.identifier: entry for entry in GLASSES_PRESETS}


def get_glasses_preset(identifier: str) -> GlassesPreset:
    """Look up a procedural glasses style by its stable local ID."""
    return _GLASSES_BY_ID[identifier]
