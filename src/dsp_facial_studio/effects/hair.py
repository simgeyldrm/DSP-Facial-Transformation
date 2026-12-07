"""Fixed-luminance and detail-preserving tints in source coordinates."""

from __future__ import annotations

import cv2
import numpy as np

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
