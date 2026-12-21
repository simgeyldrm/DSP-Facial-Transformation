"""Explicit sRGB transfer, relative D65 luminance and CIELAB lightness.

RGB arrays use a final RGB channel axis. Encoded and linear values are in [0, 1].
Calculations use float64 and keep the input's spatial coordinates intact.
"""

from __future__ import annotations

import numpy as np

_SRGB_D65_Y_WEIGHTS = (0.2126, 0.7152, 0.0722)


def srgb_to_linear(encoded: np.ndarray) -> np.ndarray:
    """Decode normalized, display-referred sRGB to relative linear RGB."""
    encoded = np.asarray(encoded, dtype=np.float64)
    return np.where(encoded <= 0.04045, encoded / 12.92, ((encoded + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    """Encode in-gamut relative linear RGB as normalized sRGB."""
    linear = np.asarray(linear, dtype=np.float64)
    return np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1.0 / 2.4) - 0.055)


def linear_luminance(linear: np.ndarray) -> np.ndarray:
    """Compute relative D65 Y from linear sRGB, normalized to white at Y = 1."""
    return np.sum(linear * _SRGB_D65_Y_WEIGHTS, axis=-1, dtype=np.float64)


def cie_lightness(luminance: np.ndarray) -> np.ndarray:
    """Convert relative luminance Y to CIELAB L* in [0, 100]."""
    delta = 6.0 / 29.0
    return np.where(
        luminance > delta**3,
        116.0 * np.cbrt(luminance) - 16.0,
        (29.0 / 3.0) ** 3 * luminance,
    )
