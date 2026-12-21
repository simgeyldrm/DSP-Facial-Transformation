"""Parameters and results for headless, non-destructive portrait effects."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real

import numpy as np


def _unit_value(value: Real, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number.")
    validated = float(value)
    if not math.isfinite(validated) or not 0.0 <= validated <= 1.0:
        raise ValueError(f"{name} must be finite and in [0, 1].")
    return validated


@dataclass(frozen=True)
class TintParams:
    """A display-referred sRGB swatch and continuous intensity in [0, 1]."""

    target_rgb: tuple[float, float, float]
    intensity: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.target_rgb, (tuple, list, np.ndarray)):
            raise TypeError("target_rgb must be an RGB triplet.")
        try:
            red, green, blue = self.target_rgb
        except (TypeError, ValueError) as exc:
            raise ValueError("target_rgb must have exactly three channels.") from exc
        color = (
            _unit_value(red, "target_rgb red"),
            _unit_value(green, "target_rgb green"),
            _unit_value(blue, "target_rgb blue"),
        )
        object.__setattr__(self, "target_rgb", color)
        object.__setattr__(self, "intensity", _unit_value(self.intensity, "intensity"))


@dataclass(frozen=True)
class LipstickParams(TintParams):
    """Parameters for the existing lipstick entry point."""


@dataclass(frozen=True)
class TintResult:
    """Owned RGB float32 image, effective float32 alpha and gamut diagnostics.

    Both arrays are in source-image coordinates. Alpha is measured before gamut
    limiting. A positive alpha may request a shift that the gamut cannot realize.
    """

    image: np.ndarray
    effective_mask: np.ndarray
    gamut_limited_pixels: int


@dataclass(frozen=True)
class LipstickResult(TintResult):
    """Result of the existing lipstick entry point."""
