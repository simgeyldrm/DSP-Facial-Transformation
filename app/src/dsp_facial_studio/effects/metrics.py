"""Spatial, linear-color and Phase 1 spectral diagnostics for still composition."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import floor, log10, sqrt
from typing import Literal

import cv2
import numpy as np

from dsp_facial_studio.core.image_io import validate_image
from dsp_facial_studio.core.spectral import (
    SpectralEnergyReport,
    comparable_log_spectra,
    compute_fft2,
    spectral_energy_metrics,
)
from dsp_facial_studio.vision.contracts import (
    BoundingBoxOutsideImageError,
    FaceGeometry,
    clip_bbox_to_image,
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
    original: np.ndarray,
    render: RenderResult,
    *,
    cutoff_ratio: float = 0.15,
    spectra: tuple[np.ndarray, np.ndarray] | None = None,
) -> StillDiagnostics:
    """Compare source and output rasters at their shared working resolution."""
    if original.shape != render.image.shape:
        raise ValueError("Compare images in the same working raster.")
    delta = np.max(np.abs(render.image - original), axis=2)
    rgb = srgb_to_linear(render.image) - srgb_to_linear(original)
    dy = linear_luminance(rgb)
    chroma = rgb - dy[..., None]
    start, finish = (
        spectra if spectra is not None else (compute_fft2(original), compute_fft2(render.image))
    )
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


CHANGE_THRESHOLD = 0.03
GRAY_RGB = (0.298936021293775, 0.587043074451121, 0.114020904255103)
SSIM_SIZE = 11
SSIM_SIGMA = 1.5
SSIM_K1, SSIM_K2 = 0.01, 0.03

MetricStatus = Literal[
    "valid",
    "positive_infinity",
    "zero_variance",
    "missing_geometry",
    "invalid_geometry",
    "empty_roi",
    "insufficient_roi",
]
Bounds = tuple[int, int, int, int]


@dataclass(frozen=True)
class Metric:
    value: float | None
    units: str
    sample_count: int
    status: MetricStatus = "valid"


@dataclass(frozen=True)
class FaceRegion:
    source_box_xywh: tuple[float, float, float, float] | None = None
    bounds_xyxy: Bounds | None = None
    geometry_provider: str | None = None
    pixel_count: int = 0
    status: MetricStatus = "missing_geometry"


@dataclass(frozen=True)
class QualityMeasurements:
    working_shape_hw: tuple[int, int]
    changed_pixel_count: int
    exact_changed_pixel_count: int
    rgb8_changed_pixel_count: int
    changed_pixel_ratio: Metric
    mse: Metric
    psnr: Metric
    face_region: FaceRegion
    face_ssim: Metric
    face_correlation: Metric


def face_region(
    shape: tuple[int, int],
    box: tuple[float, float, float, float] | None,
    provider: str | None = None,
) -> FaceRegion:
    """Map a zero-based source XYWH box to the legacy inclusive crop, as XYXY slices."""
    if box is None:
        return FaceRegion()
    try:
        x, y, w, h = clip_bbox_to_image(box, *shape)
    except BoundingBoxOutsideImageError:
        return FaceRegion(box, geometry_provider=provider, status="empty_roi")
    except ValueError:
        return FaceRegion(geometry_provider=provider, status="invalid_geometry")
    height, width = shape
    # Clipped coordinates are nonnegative. floor(z+0.5) follows MATLAB tie handling.
    x0, y0 = floor(x + 0.5), floor(y + 0.5)
    x1, y1 = min(width, floor(x + w + 0.5) + 1), min(height, floor(y + h + 0.5) + 1)
    if x0 >= x1 or y0 >= y1:
        return FaceRegion(box, geometry_provider=provider, status="empty_roi")
    return FaceRegion(box, (x0, y0, x1, y1), provider, (x1 - x0) * (y1 - y0), "valid")


def pixel_changes(absolute_delta: np.ndarray) -> tuple[int, int]:
    """Return legacy thresholded and exact spatial counts for a float64 RGB delta."""
    peak = absolute_delta.max(axis=2)
    return int(np.count_nonzero(peak > CHANGE_THRESHOLD)), int(np.count_nonzero(peak))


def mse_psnr(delta: np.ndarray) -> tuple[Metric, Metric]:
    """Reduce equally weighted RGB component errors with float64 accumulation."""
    mse = float(np.einsum("ijk,ijk->", delta, delta, dtype=np.float64) / delta.size)
    psnr = -10.0 * log10(mse) if mse else float("inf")
    return (
        Metric(mse, "normalized RGB squared", delta.size),
        Metric(psnr, "dB", delta.size, "valid" if mse else "positive_infinity"),
    )


def gray_crop(rgb: np.ndarray) -> np.ndarray:
    """MATLAB R'G'B' grayscale coefficients with no transfer-function decoding."""
    return np.einsum("ijk,k->ij", rgb, GRAY_RGB, dtype=np.float64)


def face_correlation(a: np.ndarray, b: np.ndarray) -> Metric:
    # Translating first gives exactly zero centered values on a constant crop.
    ac, bc = a - a[0, 0], b - b[0, 0]
    ac -= ac.mean()
    bc -= bc.mean()
    aa = float(np.einsum("ij,ij->", ac, ac))
    bb = float(np.einsum("ij,ij->", bc, bc))
    if aa == 0 or bb == 0:
        return Metric(None, "coefficient", a.size, "zero_variance")
    r = float(np.einsum("ij,ij->", ac, bc)) / (sqrt(aa) * sqrt(bb))
    return Metric(min(1.0, max(-1.0, r)), "coefficient", a.size)


def face_ssim(a: np.ndarray, b: np.ndarray) -> Metric:
    """Mean over complete 11x11 Gaussian windows with population moments."""
    if min(a.shape) < SSIM_SIZE:
        return Metric(None, "index", 0, "insufficient_roi")
    r = SSIM_SIZE // 2

    def local_mean(image: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(
            image, (SSIM_SIZE, SSIM_SIZE), SSIM_SIGMA, borderType=cv2.BORDER_CONSTANT
        )[r:-r, r:-r]

    ma, mb = local_mean(a), local_mean(b)
    va = np.maximum(0, local_mean(a * a) - ma * ma)
    vb = np.maximum(0, local_mean(b * b) - mb * mb)
    cov = local_mean(a * b) - ma * mb
    # Keep moment roundoff within the covariance bound, including flat windows.
    bound = np.sqrt(va * vb)
    cov = np.clip(cov, -bound, bound)
    c1, c2 = SSIM_K1**2, SSIM_K2**2
    local = ((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2))
    return Metric(float(local.mean()), "index", local.size)


def measure_quality(
    original: np.ndarray, processed: np.ndarray, geometry: FaceGeometry | None = None
) -> QualityMeasurements:
    """Measure a matching pair of nonempty finite float32 working sRGB rasters."""
    for image in (original, processed):
        validate_image(image, allow_gray=False, require_unit_range=True)
        if image.dtype != np.float32:
            raise ValueError("Quality measurements require float32 RGB working images.")
    if original.shape != processed.shape:
        raise ValueError("Quality measurements require matching working image dimensions.")
    shape = original.shape[:2]
    delta = np.subtract(original, processed, dtype=np.float64)
    mse, psnr = mse_psnr(delta)
    np.abs(delta, out=delta)
    changed, exact = pixel_changes(delta)
    del delta
    # Same float32 quantization rule as PNG/JPEG input, before the encoder runs.
    quantized = int(
        np.count_nonzero(np.any(np.rint(original * 255.0) != np.rint(processed * 255.0), axis=2))
    )
    if geometry is None:
        region = FaceRegion()
    elif geometry.image_shape != shape:
        region = FaceRegion(geometry_provider=geometry.provider_name, status="invalid_geometry")
    else:
        region = face_region(shape, geometry.bbox, geometry.provider_name)
    if region.bounds_xyxy is None:
        ssim = Metric(None, "index", 0, region.status)
        correlation = Metric(None, "coefficient", 0, region.status)
    else:
        x0, y0, x1, y1 = region.bounds_xyxy
        a, b = (gray_crop(image[y0:y1, x0:x1]) for image in (original, processed))
        ssim, correlation = face_ssim(a, b), face_correlation(a, b)
    return QualityMeasurements(
        shape,
        changed,
        exact,
        quantized,
        Metric(changed / (shape[0] * shape[1]), "ratio", shape[0] * shape[1]),
        mse,
        psnr,
        region,
        ssim,
        correlation,
    )


def measurement_payload(measurements: QualityMeasurements) -> dict:
    """Make a strict-JSON schema. PSNR infinity has a null value and explicit status."""
    payload = asdict(measurements)
    if measurements.psnr.status == "positive_infinity":
        payload["psnr"]["value"] = None
    payload["conventions"] = {
        "domain": "in-memory original and processed working rasters",
        "representation": "float32 RGB, display-referred sRGB assumption",
        "range": [0.0, 1.0],
        "comparison": "identical raster coordinates; no alignment or resizing",
        "roi": (
            "source face XYWH; clipped legacy inclusive rounded endpoints "
            "as zero-based half-open XYXY"
        ),
        "changed_threshold": CHANGE_THRESHOLD,
        "changed_reduction": "max absolute encoded RGB channel delta, strictly greater",
        "rgb8_counts": "round-to-nearest-even RGB8 counts before encoding",
        "mse": "float64 mean over all RGB components",
        "psnr_peak": 1.0,
        "face_gray_weights_rgb": GRAY_RGB,
        "face_correlation": "Pearson correlation over paired grayscale pixels",
        "face_ssim": {
            "window": [SSIM_SIZE, SSIM_SIZE],
            "sigma": SSIM_SIGMA,
            "k1": SSIM_K1,
            "k2": SSIM_K2,
            "range": 1.0,
            "moments": "Gaussian-weighted population",
            "aggregation": "mean over complete windows; no padded window contributes",
        },
    }
    return payload
