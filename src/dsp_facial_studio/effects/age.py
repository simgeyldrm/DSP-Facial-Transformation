"""Headless multiscale skin texture effects in source pixel coordinates.

RGB is normalized display-referred sRGB. All filtering is on linear D65
relative luminance Y, in float64, using Phase 1 Gaussian kernels.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from numbers import Real
from time import perf_counter_ns

import numpy as np
from scipy.ndimage import convolve1d, maximum_filter, minimum_filter

from dsp_facial_studio.core.image_io import validate_image
from dsp_facial_studio.core.spatial_dsp import gaussian_kernel_1d
from dsp_facial_studio.vision.contracts import SegmentationMasks, mask_support_slices

from .color import linear_luminance, linear_to_srgb, srgb_to_linear
from .contracts import _unit_value
from .tint import PROTECTED_CORE_THRESHOLD

SKIN_EXCLUSIONS = ("eyes", "eyelids", "eyebrows", "outer_lips", "inner_mouth_exclusion", "hair")
MAX_DELTA = 0.045
_MIN_WEIGHT = 1e-6
_ROUNDOFF = 1e-14


class SkinEffect(StrEnum):
    AGING = "aging"
    REJUVENATION = "rejuvenation"


def _bounded(value: Real, low: float, high: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number.")
    result = float(value)
    if not math.isfinite(result) or not low <= result <= high:
        raise ValueError(f"{name} must be finite and in [{low}, {high}].")
    return result


@dataclass(frozen=True)
class SkinScales:
    """Ordered Gaussian sigmas in working-image pixels."""

    fine_sigma: float
    medium_sigma: float

    def __post_init__(self) -> None:
        fine = _bounded(self.fine_sigma, 0.45, 8.0, "fine_sigma")
        medium = _bounded(self.medium_sigma, 0.45, 8.0, "medium_sigma")
        if medium <= fine:
            raise ValueError("medium_sigma must be greater than fine_sigma.")
        object.__setattr__(self, "fine_sigma", fine)
        object.__setattr__(self, "medium_sigma", medium)


@dataclass(frozen=True)
class SkinTextureParams:
    """Independent residual gains, strength, and optional rejuvenation lift."""

    effect: SkinEffect
    intensity: float = 0.5
    fine_gain: float | None = None
    medium_gain: float | None = None
    tone_lift: float = 0.0

    def __post_init__(self) -> None:
        effect = SkinEffect(self.effect)
        aging = effect == SkinEffect.AGING
        fine = self.fine_gain if self.fine_gain is not None else (1.35 if aging else 0.55)
        medium = self.medium_gain if self.medium_gain is not None else (1.18 if aging else 0.82)
        object.__setattr__(self, "effect", effect)
        object.__setattr__(self, "intensity", _unit_value(self.intensity, "intensity"))
        object.__setattr__(
            self, "fine_gain", _bounded(fine, *((1.0, 1.70) if aging else (0.35, 1.0)), "fine_gain")
        )
        object.__setattr__(
            self,
            "medium_gain",
            _bounded(medium, *((1.0, 1.40) if aging else (0.65, 1.0)), "medium_gain"),
        )
        maximum = 0.0 if aging else 0.025
        object.__setattr__(self, "tone_lift", _bounded(self.tone_lift, 0.0, maximum, "tone_lift"))


@dataclass(frozen=True, eq=False)
class LuminanceBands:
    base: np.ndarray
    fine: np.ndarray
    medium: np.ndarray
    edge_weight: np.ndarray


def _smoothstep(value: np.ndarray) -> np.ndarray:
    t = np.clip(value, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _normalized_blur(weighted: np.ndarray, original: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    # Axis 0 separates numerator and denominator. Filter spatial axes only.
    vertical = convolve1d(weighted, kernel, axis=1, mode="reflect")
    numerator, coverage = convolve1d(vertical, kernel, axis=2, mode="reflect")
    return np.divide(numerator, coverage, out=original.copy(), where=coverage >= _MIN_WEIGHT)


def decompose_luminance(
    luminance: np.ndarray,
    coverage: np.ndarray,
    scales: SkinScales,
    *,
    timings_ns: dict[str, int] | None = None,
) -> LuminanceBands:
    """Return a masked Gaussian base and two signed residual bands.

    Reflect uses half-sample symmetry. Weights below 1e-6 have zero influence.
    The detail gate fades from full pass at a local Y range of 0.12 to zero
    at 0.32, using only eligible samples in the broader kernel footprint.
    """
    if not isinstance(scales, SkinScales):
        raise TypeError("Expected SkinScales.")
    y = np.asarray(luminance, dtype=np.float64)
    weights = np.asarray(coverage, dtype=np.float64)
    if y.ndim != 2 or y.size == 0 or y.shape != weights.shape:
        raise ValueError("Luminance and coverage must be nonempty, same-sized 2D arrays.")
    if not all(np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1 for v in (y, weights)):
        raise ValueError("Luminance and coverage must be finite and in [0, 1].")
    start = perf_counter_ns()
    weights = np.where(weights >= _MIN_WEIGHT, weights, 0.0)
    weighted = np.stack((weights * y, weights))
    fine_kernel = gaussian_kernel_1d(scales.fine_sigma)
    medium_kernel = gaussian_kernel_1d(scales.medium_sigma)
    narrow = _normalized_blur(weighted, y, fine_kernel)
    broad = _normalized_blur(weighted, y, medium_kernel)
    fine, medium = y - narrow, narrow - broad
    _record(timings_ns, "gaussian_decomposition", start)
    start = perf_counter_ns()
    valid = weights > 0.0
    footprint = len(medium_kernel)
    upper = maximum_filter(np.where(valid, y, -np.inf), size=footprint, mode="reflect")
    lower = minimum_filter(np.where(valid, y, np.inf), size=footprint, mode="reflect")
    edge_weight = 1.0 - _smoothstep((upper - lower - 0.12) / 0.20)
    _record(timings_ns, "edge_guard", start)
    return LuminanceBands(broad, fine, medium, edge_weight)


@dataclass(frozen=True, eq=False)
class PreparedSkinTexture:
    """Owned source snapshot and analysis reusable across strengths and gains.

    A new source image, mask set or sigma pair requires a fresh preparation.
    Bands, coverage and linear pixels are stored in the padded ROI.
    """

    source: np.ndarray
    coverage: np.ndarray
    protected: np.ndarray
    roi: tuple[slice, slice] | None
    scales: SkinScales
    bands: LuminanceBands | None
    luminance: np.ndarray | None
    linear_pixels: np.ndarray | None


@dataclass(frozen=True)
class SkinLimits:
    active_pixels: int = 0
    detail_capped_pixels: int = 0
    luminance_limited_pixels: int = 0
    chroma_headroom_limited_pixels: int = 0
    range_limited_pixels: int = 0
    minimum_range_retention: float = 1.0
    mean_range_retention_limited: float = 1.0

    @property
    def range_limited_percent(self) -> float:
        return 100.0 * self.range_limited_pixels / max(1, self.active_pixels)


@dataclass(frozen=True, eq=False)
class SkinTextureResult:
    image: np.ndarray
    limits: SkinLimits


def _effective_skin(masks: SegmentationMasks) -> tuple[np.ndarray, np.ndarray, SkinScales]:
    exclusion = np.maximum.reduce([getattr(masks, name) for name in SKIN_EXCLUSIONS])
    protected = (exclusion >= PROTECTED_CORE_THRESHOLD) | (masks.face_oval == 0)
    factor = 1.0 - _smoothstep(exclusion / PROTECTED_CORE_THRESHOLD)
    coverage = np.minimum(masks.face_oval, masks.skin) * factor
    coverage[protected | (coverage < _MIN_WEIGHT)] = 0.0
    face_box = mask_support_slices(masks.face_oval >= 0.5)
    width = 0 if face_box is None else face_box[1].stop - face_box[1].start
    scales = SkinScales(
        float(np.clip(0.006 * width, 0.65, 3.0)), float(np.clip(0.017 * width, 1.4, 8.0))
    )
    return coverage, protected, scales


def _record(timings: dict[str, int] | None, stage: str, since: int) -> None:
    if timings is not None:
        timings[stage] = timings.get(stage, 0) + perf_counter_ns() - since


def _inputs(image: np.ndarray, masks: SegmentationMasks) -> None:
    if not isinstance(image, np.ndarray) or image.dtype != np.float32:
        raise TypeError("Expected an RGB float32 image.")
    validate_image(image, allow_gray=False, require_unit_range=True)
    if not isinstance(masks, SegmentationMasks):
        raise TypeError("Expected Phase 2 SegmentationMasks.")
    if image.shape[:2] != masks.image_shape:
        raise ValueError("Image and skin masks must have matching dimensions.")


def prepare_skin_texture(
    image: np.ndarray,
    masks: SegmentationMasks,
    *,
    scales: SkinScales | None = None,
    timings_ns: dict[str, int] | None = None,
) -> PreparedSkinTexture:
    """Snapshot RGB and compute shared decomposition over a support-bounded ROI."""
    _inputs(image, masks)
    if scales is not None and not isinstance(scales, SkinScales):
        raise TypeError("Expected SkinScales.")
    source = image.copy(order="C")
    start = perf_counter_ns()
    coverage, protected, adapted = _effective_skin(masks)
    scales = scales if scales is not None else adapted
    roi = mask_support_slices(coverage, pad=math.ceil(3 * scales.medium_sigma))
    _record(timings_ns, "effective_mask", start)
    source.setflags(write=False)
    coverage.setflags(write=False)
    protected.setflags(write=False)
    if roi is None:
        return PreparedSkinTexture(source, coverage, protected, None, scales, None, None, None)

    active = coverage[roi] > 0
    start = perf_counter_ns()
    rgb = srgb_to_linear(source[roi][active])
    luminance = np.zeros(active.shape, dtype=np.float64)
    luminance[active] = linear_luminance(rgb)
    _record(timings_ns, "color_conversion", start)
    bands = decompose_luminance(luminance, coverage[roi], scales, timings_ns=timings_ns)
    for data in (bands.base, bands.fine, bands.medium, bands.edge_weight, luminance, rgb):
        data.setflags(write=False)
    return PreparedSkinTexture(source, coverage, protected, roi, scales, bands, luminance, rgb)


def apply_skin_texture(
    prepared: PreparedSkinTexture,
    params: SkinTextureParams,
    *,
    timings_ns: dict[str, int] | None = None,
) -> SkinTextureResult:
    """Render from the immutable analysis without accumulating previous edits."""
    if not isinstance(params, SkinTextureParams):
        raise TypeError("Expected SkinTextureParams.")
    out = prepared.source.copy(order="C")
    if prepared.roi is None or params.intensity == 0.0:
        return SkinTextureResult(out, SkinLimits())
    assert prepared.bands is not None
    assert prepared.luminance is not None and prepared.linear_pixels is not None
    assert params.fine_gain is not None and params.medium_gain is not None
    start = perf_counter_ns()
    coverage = prepared.coverage[prepared.roi]
    active = coverage > 0.0
    y = prepared.luminance[active]
    bands = prepared.bands
    residual = (params.fine_gain - 1.0) * bands.fine[active] + (
        params.medium_gain - 1.0
    ) * bands.medium[active]
    detail = bands.edge_weight[active] * residual
    tone = params.tone_lift * 4.0 * y * (1.0 - y)
    requested = detail + tone
    alpha = params.intensity * coverage[active]
    delta = alpha * np.clip(requested, -MAX_DELTA, MAX_DELTA)
    _record(timings_ns, "detail_recombination", start)

    start = perf_counter_ns()
    pixels = prepared.linear_pixels
    luma_bounded = np.clip(delta, -y, 1.0 - y)
    bounded = np.clip(luma_bounded, -pixels.min(axis=1), 1.0 - pixels.max(axis=1))
    limited = np.abs(delta - bounded) > _ROUNDOFF
    retained = np.abs(bounded[limited] / delta[limited])
    limits = SkinLimits(
        active_pixels=len(delta),
        detail_capped_pixels=int(np.count_nonzero(np.abs(requested) > MAX_DELTA)),
        luminance_limited_pixels=int(np.count_nonzero(np.abs(delta - luma_bounded) > _ROUNDOFF)),
        chroma_headroom_limited_pixels=int(
            np.count_nonzero(np.abs(luma_bounded - bounded) > _ROUNDOFF)
        ),
        range_limited_pixels=int(np.count_nonzero(limited)),
        minimum_range_retention=float(retained.min(initial=1.0)),
        mean_range_retention_limited=float(retained.mean()) if retained.size else 1.0,
    )
    edited = np.abs(bounded) > _ROUNDOFF
    linear = np.clip(pixels[edited] + bounded[edited, None], 0.0, 1.0)
    _record(timings_ns, "range_and_gamut", start)

    start = perf_counter_ns()
    dest = active.copy()
    dest[active] = edited
    out[prepared.roi][dest] = linear_to_srgb(linear)
    _record(timings_ns, "color_conversion", start)
    return SkinTextureResult(out, limits)


def render_skin_texture(
    image: np.ndarray,
    masks: SegmentationMasks,
    params: SkinTextureParams,
    *,
    scales: SkinScales | None = None,
    timings_ns: dict[str, int] | None = None,
) -> SkinTextureResult:
    """One-off rendering with an exact, filter-free zero-intensity path."""
    if not isinstance(params, SkinTextureParams):
        raise TypeError("Expected SkinTextureParams.")
    if scales is not None and not isinstance(scales, SkinScales):
        raise TypeError("Expected SkinScales.")
    if params.intensity == 0.0:
        _inputs(image, masks)
        return SkinTextureResult(image.copy(order="C"), SkinLimits())
    prepared = prepare_skin_texture(image, masks, scales=scales, timings_ns=timings_ns)
    return apply_skin_texture(prepared, params, timings_ns=timings_ns)
