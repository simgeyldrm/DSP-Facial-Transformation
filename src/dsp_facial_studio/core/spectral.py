"""2D DFT/FFT spectral analysis, comparable log-magnitude scaling, and energy metrics.

Mathematical Conventions
------------------------
- The 2D Discrete Fourier Transform is computed in ``float64`` over 2D luminance
  using ``scipy.fft.fft2`` and centered via ``scipy.fft.fftshift``.
- Parseval's Theorem for an unnormalized ``fft2`` gives spatial energy:
  ``sum(|f(x, y)|^2) == (1 / (H * W)) * sum(|F(u, v)|^2)``.
  We report ``E = (1 / (H * W)) * sum(|F(u, v)|^2)`` (or mean spatial energy
  ``E_mean = E / (H * W)``) consistently across original and processed spectra.
- Radial frequency cutoff ``cutoff_ratio`` is dimensionless in **Nyquist-normalized
  units**, where ``1.0`` equals the 1D Nyquist frequency (``0.5 cycles/pixel``,
  or ``pi rad/sample``), and ``rho = sqrt(fx^2 + fy^2) in [0, sqrt(2)]``.
  For example, ``cutoff_ratio = 0.15`` corresponds to ``0.075 cycles/pixel``
  (``0.15 * pi rad/sample``).
- Undefined spectral ratios (``0 / 0`` on zero-energy or pure-DC images) are
  explicitly returned as ``float('nan')`` rather than fabricated as ``1.0`` or ``0.0``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.fft import fft2, fftfreq, fftshift, ifft2, ifftshift

from dsp_facial_studio.core.image_io import to_grayscale


@dataclass(frozen=True)
class SpectralEnergyReport:
    """Normalized 2D spectral energy comparison between original and processed images."""

    cutoff_ratio: float
    original_total_energy: float
    processed_total_energy: float
    original_hf_ratio: float
    processed_hf_ratio: float
    total_energy_retention: float
    hf_energy_retention: float
    hf_attenuation_db: float


def compute_fft2(img: np.ndarray) -> np.ndarray:
    """Compute the centered 2D FFT (complex128) of an RGB or grayscale image."""
    gray = to_grayscale(img).astype(np.float64)
    return fftshift(fft2(gray))


def reconstruct_ifft2(spectrum_shifted: np.ndarray) -> tuple[np.ndarray, float]:
    """Reconstruct a real spatial signal (float64) from a centered 2D spectrum.

    Returns ``(real_spatial_f64, max_abs_imaginary_residual)``.
    """
    if not isinstance(spectrum_shifted, np.ndarray) or spectrum_shifted.ndim != 2:
        raise ValueError("spectrum_shifted must be a 2D numpy.ndarray.")
    if spectrum_shifted.size == 0:
        raise ValueError("spectrum_shifted must not be empty.")
    if not np.all(np.isfinite(spectrum_shifted)):
        raise ValueError("spectrum_shifted contains NaN or Inf values.")

    spatial = ifft2(ifftshift(spectrum_shifted))
    max_imag = float(np.max(np.abs(spatial.imag)))
    return np.ascontiguousarray(spatial.real, dtype=np.float64), max_imag


def comparable_log_spectra(
    original_spectrum: np.ndarray,
    processed_spectrum: np.ndarray,
    *,
    eps: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute log-magnitude spectra normalized on an identical shared scale.

    Returns ``(orig_scaled_f32, proc_scaled_f32, shared_log_max)`` in ``[0.0, 1.0]``.
    """
    if original_spectrum.ndim != 2 or processed_spectrum.ndim != 2:
        raise ValueError("Both spectra must be 2D arrays.")
    if original_spectrum.shape != processed_spectrum.shape:
        raise ValueError(
            f"Spectrum shapes must match: {original_spectrum.shape} vs {processed_spectrum.shape}."
        )
    if not (np.all(np.isfinite(original_spectrum)) and np.all(np.isfinite(processed_spectrum))):
        raise ValueError("Spectra contain NaN or Inf values.")

    log_orig = np.log1p(np.abs(original_spectrum))
    log_proc = np.log1p(np.abs(processed_spectrum))
    shared_max = float(max(np.max(log_orig), np.max(log_proc), eps))

    orig_norm = np.clip(log_orig / shared_max, 0.0, 1.0).astype(np.float32)
    proc_norm = np.clip(log_proc / shared_max, 0.0, 1.0).astype(np.float32)
    return orig_norm, proc_norm, shared_max


_ENERGY_EPS = 1e-18


def _normalized_frequency_radius(height: int, width: int) -> np.ndarray:
    """Return shifted normalized radial frequency ``rho in [0, sqrt(2)]``.

    Units are dimensionless Nyquist-normalized frequency (1.0 == 0.5 cycles/pixel).
    """
    fy = fftshift(fftfreq(height)) * 2.0
    fx = fftshift(fftfreq(width)) * 2.0
    fy_grid, fx_grid = np.meshgrid(fy, fx, indexing="ij")
    return np.hypot(fx_grid, fy_grid)


def spectral_energy_metrics(
    original_spectrum: np.ndarray,
    processed_spectrum: np.ndarray,
    *,
    cutoff_ratio: float = 0.15,
) -> SpectralEnergyReport:
    """Compute Parseval-normalized total and high-frequency spectral energy metrics.

    Parameters
    ----------
    original_spectrum, processed_spectrum:
        Centered 2D FFT arrays of identical shape ``(H, W)``.
    cutoff_ratio:
        Normalized radial Nyquist fraction ``rho_0 in (0, 1)`` separating
        low frequencies (``rho <= rho_0``) from high frequencies (``rho > rho_0``).
    """
    if original_spectrum.ndim != 2 or processed_spectrum.ndim != 2:
        raise ValueError("Both spectra must be 2D arrays.")
    if original_spectrum.shape != processed_spectrum.shape:
        raise ValueError(
            f"Spectrum shapes must match: {original_spectrum.shape} vs {processed_spectrum.shape}."
        )
    if not math.isfinite(cutoff_ratio) or not (0.0 < cutoff_ratio < 1.0):
        raise ValueError(f"cutoff_ratio must be in (0, 1), got {cutoff_ratio}.")

    height, width = original_spectrum.shape
    num_pixels = float(height * width)
    rho = _normalized_frequency_radius(height, width)
    hf_mask = rho > cutoff_ratio

    # Parseval energy per pixel: (1 / (H*W)^2) * sum(|F|^2) == mean(|f|^2)
    norm_factor = num_pixels * num_pixels
    p_orig = (original_spectrum.real**2 + original_spectrum.imag**2) / norm_factor
    p_proc = (processed_spectrum.real**2 + processed_spectrum.imag**2) / norm_factor

    e_orig = float(np.sum(p_orig))
    e_proc = float(np.sum(p_proc))
    hf_orig = float(np.sum(p_orig[hf_mask]))
    hf_proc = float(np.sum(p_proc[hf_mask]))

    orig_hf_ratio = hf_orig / e_orig if e_orig > _ENERGY_EPS else math.nan
    proc_hf_ratio = hf_proc / e_proc if e_proc > _ENERGY_EPS else math.nan
    total_retention = e_proc / e_orig if e_orig > _ENERGY_EPS else math.nan
    if hf_orig > _ENERGY_EPS:
        hf_retention = hf_proc / hf_orig
        hf_db = 10.0 * math.log10(max(hf_retention, 1e-15))
    else:
        hf_retention = math.nan
        hf_db = math.nan

    return SpectralEnergyReport(
        cutoff_ratio=cutoff_ratio,
        original_total_energy=e_orig,
        processed_total_energy=e_proc,
        original_hf_ratio=orig_hf_ratio,
        processed_hf_ratio=proc_hf_ratio,
        total_energy_retention=total_retention,
        hf_energy_retention=hf_retention,
        hf_attenuation_db=hf_db,
    )
