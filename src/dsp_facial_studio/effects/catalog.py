"""Validated local presets derived from the original MATLAB catalog."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal, get_args

from dsp_facial_studio.effects.contracts import LipstickParams, TintParams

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
    )
)
_PRESET_BY_ID = {preset.identifier: preset for preset in PRESETS}


def get_preset(identifier: str) -> EffectPreset:
    """Look up a local swatch by exact ID."""
    return _PRESET_BY_ID[identifier]
