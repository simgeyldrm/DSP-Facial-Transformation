"""Analytic color references for the Phase 3 sRGB working space."""

import numpy as np

from dsp_facial_studio.effects.color import (
    cie_lightness,
    linear_luminance,
    linear_to_srgb,
    srgb_to_linear,
)


def test_srgb_reference_values_and_breakpoints() -> None:
    encoded = np.array([0.0, 0.04045, 0.5, 1.0])
    linear = np.array([0.0, 0.0031308049535603713, 0.21404114048223255, 1.0])
    np.testing.assert_allclose(srgb_to_linear(encoded), linear, rtol=0, atol=1e-14)
    np.testing.assert_allclose(linear_to_srgb(linear), encoded, rtol=0, atol=3e-8)


def test_encoded_float32_round_trip_and_d65_lightness() -> None:
    encoded = np.linspace(0.0, 1.0, 4097, dtype=np.float32)
    restored = linear_to_srgb(srgb_to_linear(encoded)).astype(np.float32)
    np.testing.assert_allclose(restored, encoded, rtol=0, atol=2e-7)
    np.testing.assert_allclose(linear_luminance(np.eye(3)), [0.2126, 0.7152, 0.0722])
    luminance = np.array([0.0, (6.0 / 29.0) ** 3, 0.125, 1.0])
    np.testing.assert_allclose(cie_lightness(luminance), [0, 8, 42, 100], rtol=0, atol=1e-12)
