"""Deterministic tests for 2D FFT reconstruction, comparable scaling, and energy metrics."""

from __future__ import annotations

import math

import numpy as np
import pytest

from dsp_facial_studio.core.spatial_dsp import gaussian_blur, high_boost_filter
from dsp_facial_studio.core.spectral import (
    comparable_log_spectra,
    compute_fft2,
    reconstruct_ifft2,
    spectral_energy_metrics,
)


def test_fft_ifft_reconstruction_and_parseval() -> None:
    rng = np.random.default_rng(123)
    img = rng.random((64, 80, 3), dtype=np.float32)

    from dsp_facial_studio.core.image_io import to_grayscale

    gray = to_grayscale(img).astype(np.float64)
    spec = compute_fft2(img)
    reconstructed, max_imag = reconstruct_ifft2(spec)

    assert max_imag < 1e-12
    assert np.allclose(reconstructed, gray, atol=1e-12)

    # Parseval check: mean(|f|^2) == sum(|F|^2) / (H*W)^2
    spatial_mean_energy = float(np.mean(gray**2))
    rep = spectral_energy_metrics(spec, spec, cutoff_ratio=0.15)
    assert np.isclose(rep.original_total_energy, spatial_mean_energy, rtol=1e-12, atol=1e-14)
    assert np.isclose(rep.total_energy_retention, 1.0, atol=1e-12)
    assert np.isclose(rep.hf_energy_retention, 1.0, atol=1e-12)


def test_analytical_dc_and_nyquist_spectral_energy() -> None:
    # Constant signal -> all energy at DC (rho == 0), zero high-frequency energy
    dc_img = np.full((32, 32), 0.5, dtype=np.float32)
    dc_spec = compute_fft2(dc_img)
    dc_rep = spectral_energy_metrics(dc_spec, dc_spec, cutoff_ratio=0.15)
    assert np.isclose(dc_rep.original_total_energy, 0.25, atol=1e-12)
    assert dc_rep.original_hf_ratio < 1e-12
    assert np.isclose(dc_rep.total_energy_retention, 1.0, atol=1e-12)
    assert math.isnan(dc_rep.hf_energy_retention)
    assert math.isnan(dc_rep.hf_attenuation_db)

    # Zero-energy image -> undefined spectral ratios must be NaN (never fabricated as 1.0)
    zero_img = np.zeros((32, 32), dtype=np.float32)
    zero_spec = compute_fft2(zero_img)
    zero_rep = spectral_energy_metrics(zero_spec, zero_spec, cutoff_ratio=0.15)
    assert zero_rep.original_total_energy == 0.0
    assert zero_rep.processed_total_energy == 0.0
    assert math.isnan(zero_rep.original_hf_ratio)
    assert math.isnan(zero_rep.processed_hf_ratio)
    assert math.isnan(zero_rep.total_energy_retention)
    assert math.isnan(zero_rep.hf_energy_retention)
    assert math.isnan(zero_rep.hf_attenuation_db)

    # Checkerboard (-1)^(x+y) oscillates at Nyquist corners (rho == sqrt(2) > cutoff)
    yy, xx = np.indices((32, 32))
    checker = (((xx + yy) % 2) == 0).astype(np.float32)
    chk_spec = compute_fft2(checker)
    chk_rep = spectral_energy_metrics(chk_spec, chk_spec, cutoff_ratio=0.15)
    # Checkerboard has mean 0.5 (DC=0.25) and alternating +-0.5 at Nyquist (E=0.25), total=0.5
    assert np.isclose(chk_rep.original_total_energy, 0.5, atol=1e-6)
    assert np.isclose(chk_rep.original_hf_ratio, 0.5, atol=1e-6)


def test_gaussian_high_frequency_attenuation_is_monotonic() -> None:
    rng = np.random.default_rng(99)
    img = rng.random((64, 64, 3), dtype=np.float32)
    orig_spec = compute_fft2(img)

    retentions = []
    for sigma in (1.0, 2.5, 5.0):
        blurred = gaussian_blur(img, sigma=sigma)
        proc_spec = compute_fft2(blurred)
        rep = spectral_energy_metrics(orig_spec, proc_spec, cutoff_ratio=0.15)
        retentions.append(rep.hf_energy_retention)
        assert rep.hf_attenuation_db < 0.0
        assert rep.processed_hf_ratio < rep.original_hf_ratio

    assert retentions[0] > retentions[1] > retentions[2]


def test_high_boost_increases_high_frequency_energy() -> None:
    yy, xx = np.indices((64, 64))
    pattern = 0.5 + 0.15 * np.sin(0.9 * xx) * np.cos(0.9 * yy)
    img = pattern.astype(np.float32)
    orig_spec = compute_fft2(img)

    boosted = high_boost_filter(img, sigma=2.0, boost_gain=1.5, clip=True)
    proc_spec = compute_fft2(boosted)
    rep = spectral_energy_metrics(orig_spec, proc_spec, cutoff_ratio=0.15)
    assert rep.hf_energy_retention > 1.0
    assert rep.hf_attenuation_db > 0.0


def test_comparable_log_spectra_shared_scale() -> None:
    rng = np.random.default_rng(11)
    img = rng.random((48, 48, 3), dtype=np.float32)
    orig_spec = compute_fft2(img)
    blur_spec = compute_fft2(gaussian_blur(img, sigma=4.0))

    s_orig, s_blur, shared_max = comparable_log_spectra(orig_spec, blur_spec)
    assert s_orig.dtype == np.float32 and s_blur.dtype == np.float32
    assert shared_max > 0.0
    assert 0.0 <= float(s_orig.min()) <= float(s_orig.max()) <= 1.0
    assert 0.0 <= float(s_blur.min()) <= float(s_blur.max()) <= 1.0
    # Comparable scaling ensures blurred spectrum has strictly lower mean log-magnitude
    assert float(s_blur.mean()) < float(s_orig.mean())


def test_invalid_spectral_inputs() -> None:
    s1 = np.zeros((16, 16), dtype=np.complex128)
    s2 = np.zeros((16, 20), dtype=np.complex128)
    with pytest.raises(ValueError):
        reconstruct_ifft2(np.zeros((4, 4, 2), dtype=np.complex128))
    with pytest.raises(ValueError):
        comparable_log_spectra(s1, s2)
    with pytest.raises(ValueError):
        spectral_energy_metrics(s1, s2)
    with pytest.raises(ValueError):
        spectral_energy_metrics(s1, s1, cutoff_ratio=1.2)
    with pytest.raises(ValueError):
        spectral_energy_metrics(s1, s1, cutoff_ratio=0.0)
