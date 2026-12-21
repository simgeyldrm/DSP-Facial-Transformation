"""Numerical results and local evidence for the DSP Laboratory."""

from __future__ import annotations

import io
import json
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter_ns
from typing import Literal
from zipfile import ZipFile

import numpy as np
from scipy.fft import fft2, fftfreq, fftshift

from dsp_facial_studio.core.image_io import to_grayscale, to_luma_raw
from dsp_facial_studio.core.spatial_dsp import (
    gaussian_blur,
    gaussian_kernel_1d,
    high_boost_filter,
    high_pass_residual,
)
from dsp_facial_studio.core.spectral import (
    SpectralEnergyReport,
    comparable_log_spectra,
    compute_fft2,
    spectral_energy_metrics,
)
from dsp_facial_studio.effects.composition import EffectRecipe, RenderResult
from dsp_facial_studio.effects.metrics import (
    QualityMeasurements,
    StillDiagnostics,
    analyze_still,
    measure_quality,
    measurement_payload,
)
from dsp_facial_studio.vision.contracts import FaceGeometry, SegmentationMasks

FilterMode = Literal["gaussian", "high_pass", "high_boost"]


@dataclass(frozen=True, eq=False)
class StillSnapshot:
    source_id: int
    revision: int
    name: str
    original: np.ndarray
    rendered: RenderResult
    geometry: FaceGeometry | None
    masks: SegmentationMasks | None
    requested_provider: str
    recipe: EffectRecipe

    @property
    def key(self) -> tuple[int, int]:
        return self.source_id, self.revision


@dataclass(frozen=True)
class VerticalSliceResult:
    original: np.ndarray
    processed: np.ndarray
    display_processed: np.ndarray
    original_spectrum_log: np.ndarray
    processed_spectrum_log: np.ndarray
    shared_log_max: float
    energy_report: SpectralEnergyReport
    elapsed_ms: float
    mode: FilterMode
    sigma: float
    boost_gain: float
    original_fft: np.ndarray
    processed_fft: np.ndarray
    clip_boost: bool
    clipped_components: int
    filter_ms: float
    spectrum_ms: float


def evaluate_filter(
    image: np.ndarray,
    original_fft: np.ndarray,
    *,
    mode: FilterMode,
    sigma: float,
    boost_gain: float,
    cutoff_ratio: float,
    clip_boost: bool = True,
) -> VerticalSliceResult:
    """Run the Phase 1 operators and keep raw and display rasters separate."""
    start = perf_counter_ns()
    clipped_components = 0
    if mode == "gaussian":
        processed = display = gaussian_blur(image, sigma=sigma)
    elif mode == "high_pass":
        processed = high_pass_residual(image, sigma=sigma)
        display = np.clip(processed + 0.5, 0, 1)
    elif mode == "high_boost":
        processed = high_boost_filter(image, sigma=sigma, boost_gain=boost_gain, clip=False)
        if clip_boost:
            clipped_components = int(np.count_nonzero((processed < 0) | (processed > 1)))
            np.clip(processed, 0, 1, out=processed)
            display = processed
        else:
            display = np.clip(processed, 0, 1)
    else:
        raise ValueError(f"Unsupported filter mode: {mode}")
    filtered = perf_counter_ns()
    raw = mode == "high_pass" or (mode == "high_boost" and not clip_boost)
    processed_fft = fftshift(fft2(to_luma_raw(processed))) if raw else compute_fft2(processed)
    a, b, ceiling = comparable_log_spectra(original_fft, processed_fft)
    energy = spectral_energy_metrics(original_fft, processed_fft, cutoff_ratio=cutoff_ratio)
    end = perf_counter_ns()
    return VerticalSliceResult(
        image,
        processed,
        display,
        a,
        b,
        ceiling,
        energy,
        (end - start) / 1e6,
        mode,
        float(sigma),
        float(boost_gain),
        original_fft,
        processed_fft,
        clip_boost,
        clipped_components,
        (filtered - start) / 1e6,
        (end - filtered) / 1e6,
    )


@dataclass(frozen=True, eq=False)
class FilterResponse:
    cycles_per_pixel: np.ndarray
    actual: np.ndarray
    ideal: np.ndarray


def filter_response(mode: FilterMode, sigma: float, gain: float) -> FilterResponse:
    """Horizontal response at fy=0. The vertical separable factor is unity."""
    f = np.linspace(0.0, 0.5, 257)
    kernel = gaussian_kernel_1d(sigma) if sigma else np.ones(1)
    offsets = np.arange(kernel.size) - kernel.size // 2
    finite = np.cos(2 * np.pi * f[:, None] * offsets) @ kernel
    ideal = np.exp(-2 * (np.pi * sigma * f) ** 2)
    if mode == "high_pass":
        finite, ideal = 1 - finite, 1 - ideal
    elif mode == "high_boost":
        finite, ideal = 1 + gain * (1 - finite), 1 + gain * (1 - ideal)
    return FilterResponse(f, finite, ideal)


@dataclass(frozen=True, eq=False)
class SpectralDetail:
    phase: tuple[np.ndarray, np.ndarray]
    radial_edges: np.ndarray
    radial_energy: tuple[np.ndarray, np.ndarray]
    dc_energy: tuple[float, float]
    parseval_error: tuple[float, float]
    undefined_phase_bins: tuple[int, int]


def spectral_detail(
    a: np.ndarray, b: np.ndarray, signals: tuple[np.ndarray, np.ndarray]
) -> SpectralDetail:
    """Use identical radial bins and a shared phase threshold for both spectra."""
    h, w = a.shape
    radius = np.hypot(fftshift(fftfreq(h))[:, None], fftshift(fftfreq(w))[None, :])
    edges = np.linspace(0, math.sqrt(0.5), 65)
    indices = np.searchsorted(edges[1:-1], radius, side="right").ravel()
    threshold = np.finfo(np.float64).eps * max(1.0, float(np.abs(a).max()), float(np.abs(b).max()))
    phases, radial, dc, errors, undefined = [], [], [], [], []
    for spectrum, signal in zip((a, b), signals, strict=True):
        magnitude = np.abs(spectrum)
        present = magnitude > threshold
        phases.append(np.where(present, np.angle(spectrum), np.nan).astype(np.float32))
        undefined.append(int(np.count_nonzero(~present)))
        power = (magnitude / (h * w)) ** 2
        energy = float(power.sum(dtype=np.float64))
        errors.append(abs(energy - float(np.mean(signal**2, dtype=np.float64))))
        dc.append(float(power[h // 2, w // 2]))
        power[h // 2, w // 2] = 0.0
        radial.append(np.bincount(indices, weights=power.ravel(), minlength=64))
    return SpectralDetail(
        tuple(phases), edges, tuple(radial), tuple(dc), tuple(errors), tuple(undefined)
    )


@dataclass(frozen=True, eq=False)
class LabResult:
    mode: str
    label: str
    original: np.ndarray
    processed: np.ndarray
    display_processed: np.ndarray
    fft: tuple[np.ndarray, np.ndarray]
    magnitude: tuple[np.ndarray, np.ndarray]
    shared_log_max: float
    energy: SpectralEnergyReport
    detail: SpectralDetail
    snapshot: StillSnapshot | None = None
    filtering: VerticalSliceResult | None = None
    residual: np.ndarray | None = None
    residual_luma: np.ndarray | None = None
    residual_display_peak: float = 0.0
    response: FilterResponse | None = None
    comparison: StillDiagnostics | None = None
    quality: QualityMeasurements | None = None


def filter_diagnostics(
    filtered: VerticalSliceResult, mode: str, label: str, snapshot: StillSnapshot | None = None
) -> LabResult:
    a, b = filtered.original, filtered.processed
    residual = (
        b
        if filtered.mode == "high_pass"
        else a - b
        if filtered.mode == "gaussian"
        else high_pass_residual(a, filtered.sigma)
    )
    raw = filtered.mode == "high_pass" or (
        filtered.mode == "high_boost" and not filtered.clip_boost
    )
    fft = (filtered.original_fft, filtered.processed_fft)
    signals = (
        to_grayscale(a).astype(np.float64),
        to_luma_raw(b) if raw else to_grayscale(b).astype(np.float64),
    )
    presentation = to_luma_raw(residual).astype(np.float32)
    return LabResult(
        mode,
        label,
        a,
        b,
        filtered.display_processed,
        fft,
        (filtered.original_spectrum_log, filtered.processed_spectrum_log),
        filtered.shared_log_max,
        filtered.energy_report,
        spectral_detail(*fft, signals),
        snapshot=snapshot,
        filtering=filtered,
        residual=residual,
        residual_luma=presentation,
        residual_display_peak=max(1e-8, float(np.abs(presentation).max())),
        response=filter_response(filtered.mode, filtered.sigma, filtered.boost_gain),
    )


def compare_snapshot(snapshot: StillSnapshot) -> LabResult:
    """Compare the pinned Still Studio render, independently of any filter settings."""
    a, b = snapshot.original, snapshot.rendered.image
    fft = compute_fft2(a), compute_fft2(b)
    comparison = analyze_still(a, snapshot.rendered, spectra=fft)
    return LabResult(
        "pair",
        snapshot.name,
        a,
        b,
        b,
        fft,
        (comparison.original_log_spectrum, comparison.final_log_spectrum),
        comparison.spectrum_log_max,
        comparison.spectrum,
        spectral_detail(*fft, tuple(to_grayscale(im).astype(np.float64) for im in (a, b))),
        snapshot=snapshot,
        comparison=comparison,
        quality=measure_quality(a, b, snapshot.geometry),
    )


def _number_state(value: float) -> dict:
    if math.isnan(value):
        return {"value": None, "status": "undefined"}
    if math.isinf(value):
        return {"value": None, "status": "positive_infinity" if value > 0 else "negative_infinity"}
    return {"value": value, "status": "valid"}


def lab_manifest(result: LabResult) -> dict:
    snapshot, filtered = result.snapshot, result.filtering
    provenance = (
        {
            "source_id": snapshot.source_id,
            "render_revision": snapshot.revision,
            "requested_provider": snapshot.requested_provider,
            "geometry": (
                {
                    "provider": snapshot.geometry.provider_name,
                    "source_box_xywh": snapshot.geometry.bbox,
                    "landmarks_xy": snapshot.geometry.landmarks,
                    "landmark_provenance": snapshot.geometry.landmark_sources,
                }
                if snapshot.geometry
                else None
            ),
            "source_masks_available": snapshot.masks is not None,
            "accepted_recipe": asdict(snapshot.recipe),
            "output_eye_anchors": (
                asdict(snapshot.rendered.output_eyes)
                if snapshot.rendered.output_eyes is not None
                else None
            ),
        }
        if snapshot
        else None
    )
    comparison = result.comparison
    return {
        "schema_version": 1,
        "mode": result.mode,
        "source": result.label,
        "working_shape_hw": result.original.shape[:2],
        "still_provenance": provenance,
        "representation": {
            "rgb": "display-referred RGB; float32, signed where applicable",
            "fft": "centered complex128; forward unnormalized; inverse divides by H*W",
            "fft_luma": "encoded BT.601 coefficients 0.299, 0.587, 0.114",
            "frequency": "cycles per working pixel; Nyquist-normalized cutoff is twice radius",
            "spectral_energy": "squared FFT magnitude divided by (H*W)^2",
            "shared_log_magnitude_max": result.shared_log_max,
            "dc": "included in band totals; separated from the radial display",
            "phase": "radians; NaN in the NPZ denotes a bin below the shared phase threshold",
            "support": "effective composed write support in the compared output raster",
        },
        "filter": {
            "mode": filtered.mode,
            "sigma_px": filtered.sigma,
            "boost_gain": filtered.boost_gain,
            "boundary": "reflect (half-sample symmetric)",
            "truncate": 3,
            "clip_boost": filtered.clip_boost if filtered.mode == "high_boost" else None,
            "clipped_rgb_components": filtered.clipped_components,
        }
        if filtered
        else None,
        "energy": {key: _number_state(value) for key, value in asdict(result.energy).items()},
        "parseval_abs_error": result.detail.parseval_error,
        "undefined_phase_bins": result.detail.undefined_phase_bins,
        "dc_mean_square_energy": result.detail.dc_energy,
        "spatial_comparison": {
            "exact_changed_pixels": comparison.changed_pixel_count,
            "max_outside_support": comparison.outside_support_max,
            "mean_linear_luminance_shift": comparison.mean_luminance_shift,
            "rms_linear_luminance_shift": comparison.rms_luminance_shift,
            "rms_linear_opponent_chroma_shift": comparison.rms_chrominance_shift,
        }
        if comparison is not None
        else None,
        "quality": measurement_payload(result.quality) if result.quality else None,
    }


def export_lab(
    path: Path, result: LabResult, *, cancelled: Callable[[], bool] | None = None
) -> None:
    """Explicit lossless numerical evidence bundle, with a strict JSON manifest."""
    if path.suffix.lower() != ".zip":
        raise ValueError("Select a ZIP scientific evidence bundle.")
    manifest = json.dumps(lab_manifest(result), allow_nan=False, indent=2)
    arrays = {
        "original": result.original,
        "processed": result.processed,
        "original_fft": result.fft[0],
        "processed_fft": result.fft[1],
        "original_phase": result.detail.phase[0],
        "processed_phase": result.detail.phase[1],
        "original_log_magnitude": result.magnitude[0],
        "processed_log_magnitude": result.magnitude[1],
        "radial_edges_cycles_per_pixel": result.detail.radial_edges,
        "original_radial_energy": result.detail.radial_energy[0],
        "processed_radial_energy": result.detail.radial_energy[1],
    }
    if result.response and result.residual is not None:
        arrays.update(
            signed_residual=result.residual,
            response_frequency=result.response.cycles_per_pixel,
            discrete_response=result.response.actual,
            ideal_response=result.response.ideal,
        )
    if result.comparison is not None and result.snapshot is not None:
        arrays.update(
            absolute_rgb_difference=result.comparison.absolute_rgb_difference,
            effective_support=result.snapshot.rendered.effective_support,
        )
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    if cancelled is not None and cancelled():
        raise ValueError("The Still Studio revision changed before evidence was saved.")
    with ZipFile(path, "x") as bundle:
        bundle.writestr("analysis.json", manifest + "\n")
        bundle.writestr("rasters.npz", buffer.getvalue())
