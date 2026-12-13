"""Fixed-luminance and detail-preserving tints in source coordinates."""

from __future__ import annotations

import cv2
import numpy as np

from dsp_facial_studio.core.hair_matting import estimate_foreground
from dsp_facial_studio.effects.color import linear_luminance, linear_to_srgb, srgb_to_linear
from dsp_facial_studio.effects.contracts import TintParams, TintResult
from dsp_facial_studio.effects.tint import (
    PROTECTED_CORE_THRESHOLD,
    _smoothstep,
    render_tint,
    validated_coverages,
)
from dsp_facial_studio.vision.contracts import SegmentationMasks, mask_support_slices

HAIR_EXCLUSIONS = ("skin", "eyes", "eyebrows", "outer_lips", "inner_mouth_exclusion")
_BASE_RADIUS = 16


def render_hair_tint(image: np.ndarray, masks: SegmentationMasks, params: TintParams) -> TintResult:
    """Shift hair chroma while preserving shadows, highlights and protected features."""
    hair, *exclusions = validated_coverages(image, masks, params, "hair", *HAIR_EXCLUSIONS)
    return render_tint(image, hair, params, exclusions=tuple(exclusions))


def _hair_base(luma: np.ndarray, coverage: np.ndarray) -> np.ndarray:
    """Estimate the Gaussian base from hair samples only, with reflected borders."""
    size = 2 * _BASE_RADIUS + 1
    weighted = cv2.GaussianBlur(
        luma * coverage, (size, size), 4.0, borderType=cv2.BORDER_REFLECT_101
    )
    weight = cv2.GaussianBlur(coverage, (size, size), 4.0, borderType=cv2.BORDER_REFLECT_101)
    return np.divide(weighted, weight, out=luma.copy(), where=weight >= 1e-8)


def _map_hair_base(base: np.ndarray, weights: np.ndarray, target_y: float) -> np.ndarray:
    """Move midtones toward the swatch on a bounded, monotone linear-light curve."""
    source = float(np.clip(np.average(base, weights=weights), 0.015, 0.985))
    target = source + 0.62 * (target_y - source)
    exposure = np.clip(target * (1.0 - source) / (source * (1.0 - target)), 0.27, 3.45)
    return exposure * base / (1.0 + (exposure - 1.0) * base)


def _compress_hair_chroma(
    luma: np.ndarray, chroma: np.ndarray, strength: np.ndarray
) -> tuple[np.ndarray, int]:
    """Compress a luminance-neutral ray with a strength-scaled smooth knee."""
    y = luma[:, None]
    limits = np.full_like(chroma, np.inf)
    np.divide(1.0 - y, chroma, out=limits, where=chroma > 0.0)
    np.divide(y, -chroma, out=limits, where=chroma < 0.0)
    radius = limits.min(axis=1)
    shoulder = 0.22 * strength
    knee = (1.0 - shoulder) * radius
    compressed = knee < 1.0
    gain = np.ones_like(radius)
    positive = compressed & (radius > 0.0)
    headroom = shoulder[positive] * radius[positive]
    gain[positive] = knee[positive] - headroom * np.expm1(
        -(1.0 - knee[positive]) / np.maximum(headroom, np.finfo(np.float64).tiny)
    )
    gain[compressed & ~positive] = 0.0
    return np.clip(y + gain[:, None] * chroma, 0.0, 1.0), int(compressed.sum())


def render_natural_hair_tint(
    image: np.ndarray, masks: SegmentationMasks, params: TintParams
) -> TintResult:
    """Adjust hair base luminance and chroma while retaining the input detail residual.

    The bounded linear-light tone shift vanishes near black and white. Filtering
    uses only eligible hair samples, and pixels outside blend support are copied bitwise.
    """
    hair, *exclusions = validated_coverages(image, masks, params, "hair", *HAIR_EXCLUSIONS)
    effective = np.zeros(image.shape[:2], dtype=np.float32)
    output = image.copy(order="C")
    if params.intensity == 0.0:
        return TintResult(output, effective, 0)
    bounds = mask_support_slices(hair, pad=_BASE_RADIUS)
    if bounds is None:
        return TintResult(output, effective, 0)
    protected = np.maximum.reduce([item[bounds] for item in exclusions])
    coverage = np.minimum(hair[bounds], 1.0 - _smoothstep(protected / PROTECTED_CORE_THRESHOLD))
    effective[bounds] = coverage * params.intensity
    active = effective[bounds] > 0.0
    if not active.any():
        return TintResult(output, effective, 0)

    linear = srgb_to_linear(image[bounds])
    luminance = linear_luminance(linear)
    base = np.clip(_hair_base(luminance, coverage)[active], 0.0, 1.0)
    weights = coverage[active]
    strength = effective[bounds][active]
    swatch = srgb_to_linear(np.asarray(params.target_rgb))
    target_y = float(linear_luminance(swatch))
    mapped_base = _map_hair_base(base, weights, target_y)
    local_y = luminance[active]
    # Reinsert the signed source detail. The shoulder limits the shift where its
    # sign would otherwise clip a highlight or black strand.
    delta = strength * (mapped_base - base)
    room = np.where(delta >= 0.0, 1.0 - local_y, local_y)
    delta = np.clip(delta, -0.80 * room, 0.80 * room)
    shifted_y = local_y + delta

    chroma = linear[active] - local_y[:, None]
    # Adapt the swatch to the local light level. Transferring its full linear
    # chroma into a dark strand would force the strand against the gamut boundary.
    reference_y = max(float(np.average(local_y, weights=weights)), 0.025)
    reference_chroma = np.average(chroma, weights=weights, axis=0)
    source_scale = np.minimum(local_y / reference_y, 2.0)
    # As the base lightens, keep the Gold/Copper swatch from painting the
    # reflected highlights orange. Near-neutral Black and Silver use the same rule.
    target_scale = np.minimum(shifted_y / max(target_y, 0.025), 1.0)
    target_scale *= 1.0 - 0.60 * _smoothstep((shifted_y - 0.22) / 0.48)
    difference = target_scale[:, None] * (swatch - target_y) - source_scale[:, None] * (
        reference_chroma
    )
    target_chroma = chroma + (0.80 * strength[:, None]) * difference
    tinted, compressed = _compress_hair_chroma(shifted_y, target_chroma, strength)
    output_roi = output[bounds]
    output_roi[active] = linear_to_srgb(tinted)
    return TintResult(output, effective, compressed)


def _masked_local_mean(values, weights, radius):
    kernel = (2 * radius + 1,) * 2
    border = cv2.BORDER_REFLECT_101
    normalizer = cv2.boxFilter(weights, -1, kernel, borderType=border)
    if values.ndim == 3:
        weights, normalizer = weights[..., None], normalizer[..., None]
    numerator = cv2.boxFilter(values * weights, -1, kernel, borderType=border)
    return np.divide(numerator, normalizer, out=values.copy(), where=normalizer > 1e-8)


def _guided_luminance(source, weights, radius):
    mean = _masked_local_mean(source, weights, radius)
    mean_square = _masked_local_mean(source * source, weights, radius)
    variance = np.maximum(mean_square - mean * mean, 0)
    slope = variance / (variance + 0.045)
    intercept = (1 - slope) * mean
    a = _masked_local_mean(slope, weights, radius)
    b = _masked_local_mean(intercept, weights, radius)
    return np.clip(a * source + b, 0, np.log1p(1 / 0.015))


def render_multiscale_hair_tint(
    image: np.ndarray, masks: SegmentationMasks, params: TintParams
) -> TintResult:
    """Transfer local diffuse color with two preserved log-luminance detail bands.

    Filters operate in source-pixel coordinates, in an ROI with reflected edges.
    Color calculations are float64 in linear RGB. Only nonzero coverage is written.
    """
    hair, *exclusions = validated_coverages(image, masks, params, "hair", *HAIR_EXCLUSIONS)
    effective = np.zeros(image.shape[:2], dtype=np.float32)
    output = image.copy(order="C")
    bounds = mask_support_slices(hair, pad=2 * _BASE_RADIUS + 6)
    if params.intensity == 0.0 or bounds is None:
        return TintResult(output, effective, 0)
    skin, eyes, eyebrows, outer_lips, inner_mouth = (plane[bounds] for plane in exclusions)
    eye_region = np.maximum(eyes, eyebrows)
    if (consensus := masks.metadata.get("hair_skin_override")) is not None:
        evidence = consensus[bounds]
        skin = skin * (1 - evidence)
        # Landmark-derived shapes can extend under a visible lock of hair.
        # Require stronger agreement for the eyes than for the skin prior.
        eye_region *= 1 - evidence**2
    protected = np.maximum.reduce((skin, eye_region, outer_lips, inner_mouth))
    coverage = np.minimum(hair[bounds], 1.0 - _smoothstep(protected / PROTECTED_CORE_THRESHOLD))
    effective[bounds] = coverage * params.intensity
    active = effective[bounds] > 0.0
    if not active.any():
        return TintResult(output, effective, 0)

    observed = srgb_to_linear(image[bounds])
    # Estimate optical mixing before applying anatomical limits or intensity.
    linear = estimate_foreground(observed, hair[bounds].astype(float), _BASE_RADIUS)
    luma = linear_luminance(linear)
    weights = coverage.astype(np.float64) ** 2
    log_luma = np.log1p(luma / 0.015)
    # A low-pass guide keeps the self-guided base from following individual
    # strands in high-variance regions. Both signed detail bands are reinserted.
    fine_base = _masked_local_mean(log_luma, weights, 3)
    coarse_base = _guided_luminance(fine_base, weights, _BASE_RADIUS)
    fine, medium = (log_luma - fine_base)[active], (fine_base - coarse_base)[active]
    swatch = srgb_to_linear(np.asarray(params.target_rgb))
    target_y = float(linear_luminance(swatch))
    base = 0.015 * np.expm1(coarse_base[active])
    mapped = _map_hair_base(base, weights[active], target_y)
    # Use the log scale to detect detail and highlights. Reconstruct in
    # linear light so large tone moves do not amplify or erase the bands.
    middle_luma = 0.015 * np.expm1(fine_base[active])
    medium_luma = middle_luma - base
    fine_luma = luma[active] - middle_luma
    recolored_y = mapped + medium_luma + fine_luma
    local_y = luma[active]
    # Roll the luminance change off near either endpoint, without clipping
    # highlights or multiplying texture by a hard exposure step.
    delta = recolored_y - local_y
    room = np.where(delta >= 0.0, 1.0 - local_y, local_y)
    recolored_y = local_y + np.clip(delta, -0.80 * room, 0.80 * room)

    chroma = linear - luma[..., None]
    local_chroma = _masked_local_mean(chroma, weights, _BASE_RADIUS)[active]
    diffuse_y = _masked_local_mean(luma, weights, _BASE_RADIUS)[active]
    source_scale = np.clip(middle_luma / np.maximum(diffuse_y, 0.015), 0, 1.8)
    target_scale = np.minimum(np.maximum(mapped + medium_luma, 0) / max(target_y, 0.015), 1.0)
    highlight = np.maximum(
        _smoothstep((local_y - 0.28) / 0.46),
        _smoothstep((fine + medium - 0.11) / 0.48) * _smoothstep((local_y - 0.12) / 0.28),
    )
    chroma_shift = (
        target_scale[:, None] * (swatch - target_y) - source_scale[:, None] * local_chroma
    )
    target_chroma = chroma[active] + 0.88 * (1 - 0.75 * highlight[:, None]) * chroma_shift
    tinted, compressed = _compress_hair_chroma(recolored_y, target_chroma, np.ones_like(local_y))
    alpha = effective[bounds][active, None]
    # Keep the original background contribution exactly, including the
    # residual of the constrained foreground estimate.
    composite = observed[active] + alpha * (tinted - linear[active])
    output[bounds][active] = linear_to_srgb(np.clip(composite, 0, 1))
    return TintResult(output, effective, compressed)
