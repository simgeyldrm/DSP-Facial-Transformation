"""Deterministic mathematical tests for spatial DSP filtering."""

from __future__ import annotations

import numpy as np
import pytest

from dsp_facial_studio.core.spatial_dsp import (
    gaussian_blur,
    gaussian_kernel_1d,
    gaussian_kernel_2d,
    high_boost_filter,
    high_pass_residual,
)


@pytest.mark.parametrize("sigma", [0.5, 1.0, 2.5, 5.0])
def test_gaussian_kernel_normalization_and_symmetry(sigma: float) -> None:
    k1d = gaussian_kernel_1d(sigma)
    k2d = gaussian_kernel_2d(sigma)
    assert k1d.dtype == np.float64
    assert k1d.ndim == 1 and k1d.size % 2 == 1
    assert np.isclose(np.sum(k1d), 1.0, atol=1e-12)
    assert np.allclose(k1d, k1d[::-1], atol=1e-15)
    assert np.all(k1d > 0.0)

    assert k2d.shape == (k1d.size, k1d.size)
    assert np.isclose(np.sum(k2d), 1.0, atol=1e-12)
    assert np.allclose(k2d, k2d.T, atol=1e-15)


@pytest.mark.parametrize("boundary", ["reflect", "nearest"])
def test_constant_image_preservation(boundary: str) -> None:
    const = np.full((32, 40, 3), 0.42, dtype=np.float32)
    blurred = gaussian_blur(const, sigma=3.0, boundary=boundary)
    assert blurred.dtype == np.float32
    assert blurred.shape == const.shape
    # float32 arithmetic after float64 normalized kernel convolution is exact to ~1e-6
    assert np.allclose(blurred, const, atol=1e-6)

    hp = high_pass_residual(const, sigma=3.0, boundary=boundary)
    assert np.allclose(hp, 0.0, atol=1e-6)

    hb = high_boost_filter(const, sigma=3.0, boost_gain=2.0, boundary=boundary)
    assert np.allclose(hb, const, atol=1e-6)


def test_impulse_response_matches_analytical_2d_kernel() -> None:
    sigma = 2.0
    size = 31
    center = size // 2
    impulse = np.zeros((size, size), dtype=np.float32)
    impulse[center, center] = 1.0

    response = gaussian_blur(impulse, sigma=sigma, boundary="reflect")
    expected = gaussian_kernel_2d(sigma)
    radius = expected.shape[0] // 2
    patch = response[
        center - radius : center + radius + 1,
        center - radius : center + radius + 1,
    ]
    assert np.allclose(patch, expected.astype(np.float32), atol=1e-6)
    assert np.isclose(float(np.sum(response)), 1.0, atol=1e-5)


def test_zero_intensity_identity_behavior() -> None:
    rng = np.random.default_rng(42)
    img = rng.random((24, 30, 3), dtype=np.float32)

    # sigma == 0 -> exact identity for blur, zero residual for high-pass
    b0 = gaussian_blur(img, sigma=0.0)
    assert np.array_equal(b0, img)
    assert b0 is not img

    hp0 = high_pass_residual(img, sigma=0.0)
    assert np.array_equal(hp0, np.zeros_like(img))

    # boost_gain == 0 -> exact identity for high-boost
    hb0 = high_boost_filter(img, sigma=2.5, boost_gain=0.0)
    assert np.array_equal(hb0, img)


def test_low_pass_plus_high_pass_exact_reconstruction() -> None:
    rng = np.random.default_rng(7)
    img = rng.random((48, 48, 3), dtype=np.float32)
    sigma = 2.5

    lp = gaussian_blur(img, sigma=sigma)
    hp = high_pass_residual(img, sigma=sigma)
    reconstructed = lp + hp
    # Signed residual allows full additive reconstruction within float32 precision
    assert np.allclose(reconstructed, img, atol=1e-6)


def test_high_boost_amplifies_step_contrast() -> None:
    img = np.full((32, 32), 0.25, dtype=np.float32)
    img[:, 16:] = 0.75
    hp = high_pass_residual(img, sigma=1.5)
    # High-pass residual must contain both negative (left of step) and positive (right) values
    assert float(hp[:, 15].min()) < 0.0
    assert float(hp[:, 16].max()) > 0.0

    hb_unclipped = high_boost_filter(img, sigma=1.5, boost_gain=3.0, clip=False)
    assert float(hb_unclipped.min()) < 0.0
    assert float(hb_unclipped.max()) > 1.0

    hb_clipped = high_boost_filter(img, sigma=1.5, boost_gain=3.0, clip=True)
    assert float(hb_clipped.min()) >= 0.0
    assert float(hb_clipped.max()) <= 1.0
    assert float(hb_clipped[:, 16].max()) > 0.75
    assert float(hb_clipped[:, 15].min()) < 0.25


def test_invalid_spatial_dsp_parameters() -> None:
    img = np.zeros((16, 16, 3), dtype=np.float32)
    with pytest.raises(ValueError):
        gaussian_kernel_1d(0.0)
    with pytest.raises(ValueError):
        gaussian_kernel_1d(-1.0)
    with pytest.raises(ValueError):
        gaussian_blur(img, sigma=-0.5)
    with pytest.raises(ValueError):
        gaussian_blur(img, sigma=np.nan)
    with pytest.raises(TypeError):
        gaussian_blur(img, sigma=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        gaussian_blur(img, sigma=1.0, boundary="invalid")
    with pytest.raises(ValueError):
        high_boost_filter(img, sigma=1.0, boost_gain=-0.1)
