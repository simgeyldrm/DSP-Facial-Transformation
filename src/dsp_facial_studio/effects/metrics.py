"""Spatial, linear-color and Phase 1 spectral diagnostics for still composition."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from dsp_facial_studio.core.spectral import (
    SpectralEnergyReport,
    comparable_log_spectra,
    compute_fft2,
    spectral_energy_metrics,
)

from .color import linear_luminance, srgb_to_linear
from .composition import RenderResult


@dataclass(frozen=True, eq=False)
class StillDiagnostics:
    absolute_rgb_difference: np.ndarray
    changed_pixel_count: int
    outside_support_max: float
    mean_luminance_shift: float
    rms_luminance_shift: float
    rms_chrominance_shift: float
    original_log_spectrum: np.ndarray
    final_log_spectrum: np.ndarray
    spectrum_log_max: float
    spectrum: SpectralEnergyReport


def analyze_still(
    original: np.ndarray, render: RenderResult, *, cutoff_ratio: float = 0.15
) -> StillDiagnostics:
    """Compare source and output rasters at their shared working resolution."""
    if original.shape != render.image.shape:
        raise ValueError("Compare images in the same working raster.")
    delta = np.max(np.abs(render.image - original), axis=2)
    rgb = srgb_to_linear(render.image) - srgb_to_linear(original)
    dy = linear_luminance(rgb)
    chroma = rgb - dy[..., None]
    start, finish = compute_fft2(original), compute_fft2(render.image)
    start_log, finish_log, peak = comparable_log_spectra(start, finish)
    return StillDiagnostics(
        delta,
        int(np.count_nonzero(delta)),
        float(delta[~render.effective_support].max(initial=0)),
        float(dy.mean()),
        float(np.sqrt(np.mean(dy**2))),
        float(np.sqrt(np.mean(chroma**2))),
        start_log,
        finish_log,
        peak,
        spectral_energy_metrics(start, finish, cutoff_ratio=cutoff_ratio),
    )
