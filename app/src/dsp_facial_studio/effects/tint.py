"""Shared fixed-luminance color and gamut math for source-space tint effects."""

from __future__ import annotations

import numpy as np

from dsp_facial_studio.core.image_io import validate_image
from dsp_facial_studio.effects.color import linear_luminance, linear_to_srgb, srgb_to_linear
from dsp_facial_studio.effects.contracts import TintParams, TintResult
from dsp_facial_studio.vision.contracts import SegmentationMasks, mask_support_slices, validate_mask

PROTECTED_CORE_THRESHOLD = 0.5


def validated_coverages(
    image: np.ndarray, masks: SegmentationMasks, params: TintParams, *names: str
) -> tuple[np.ndarray, ...]:
    """Check the shared input contract and only the masks used by this effect."""
    if not isinstance(image, np.ndarray) or image.dtype != np.float32:
        raise TypeError("image must be a float32 RGB array.")
    validate_image(image, allow_gray=False, require_unit_range=True)
    if not isinstance(masks, SegmentationMasks):
        raise TypeError("masks must be a SegmentationMasks instance.")
    if not isinstance(params, TintParams):
        raise TypeError("params must be a TintParams instance.")
    shape = image.shape[:2]
    if masks.image_shape != shape:
        raise ValueError(
            f"Mask image_shape {masks.image_shape} does not match image shape {shape}."
        )
    return tuple(validate_mask(getattr(masks, name), shape, name) for name in names)


def _smoothstep(weight: np.ndarray) -> np.ndarray:
    t = np.clip(weight, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _shift_chroma(
    encoded: np.ndarray,
    weights: np.ndarray,
    alpha: np.ndarray,
    swatch: tuple[float, float, float],
    right_mix: np.ndarray | None,
) -> tuple[np.ndarray, int]:
    pixels = srgb_to_linear(encoded)
    mean_rgb = np.average(pixels, weights=weights, axis=0)
    if right_mix is not None:
        right_weights = weights * right_mix
        left_weights = weights * (1.0 - right_mix)
        if right_weights.any() and left_weights.any():
            left_rgb = np.average(pixels, weights=left_weights, axis=0)
            right_rgb = np.average(pixels, weights=right_weights, axis=0)
            mean_rgb = left_rgb + right_mix[:, None] * (right_rgb - left_rgb)
    direction = srgb_to_linear(np.asarray(swatch)) - mean_rgb
    direction -= np.expand_dims(linear_luminance(direction), axis=-1)
    shift = alpha[:, None] * direction

    # Use a common step along the luminance-neutral ray instead of clipping channels.
    limits = np.ones_like(shift)
    np.divide(1.0 - pixels, shift, out=limits, where=shift > 0.0)
    np.divide(pixels, -shift, out=limits, where=shift < 0.0)
    gain = np.minimum(1.0, limits.min(axis=1))
    rgb = linear_to_srgb(np.clip(pixels + gain[:, None] * shift, 0.0, 1.0))
    return rgb, int(np.count_nonzero(gain < 1.0))


def _side_balance(
    active: np.ndarray,
    bounds: tuple[slice, slice],
    centers: tuple[tuple[float, float], tuple[float, float]],
) -> np.ndarray | None:
    left, right = np.asarray(centers, dtype=np.float64)
    axis = right - left
    squared_distance = float(axis @ axis)
    if squared_distance == 0.0:
        return None
    y, x = np.nonzero(active)
    midpoint = 0.5 * (left + right)
    projection = (
        (x + bounds[1].start - midpoint[0]) * axis[0]
        + (y + bounds[0].start - midpoint[1]) * axis[1]
    ) / squared_distance
    # Blend reference colors gently near the midline, over 24% of the anchor separation.
    return _smoothstep((projection + 0.12) / 0.24)


def render_tint(
    image: np.ndarray,
    coverage: np.ndarray,
    params: TintParams,
    *,
    exclusions: tuple[np.ndarray, ...],
    limits: tuple[np.ndarray, ...] = (),
    hard_exclusion: bool = False,
    fade_gaussian_tail: bool = False,
    cheek_centers: tuple[tuple[float, float], tuple[float, float]] | None = None,
) -> TintResult:
    """Blend a tint over validated masks in unchanged source-image coordinates."""
    output = image.copy(order="C")
    effective = np.zeros(image.shape[:2], dtype=np.float32)
    if params.intensity == 0.0:
        return TintResult(output, effective, 0)

    bounds = mask_support_slices(coverage)
    if bounds is None:
        return TintResult(output, effective, 0)
    weight = coverage[bounds]
    for limit in limits:
        weight = np.minimum(weight, limit[bounds])
    if fade_gaussian_tail:
        # Phase 2 truncates each cheek Gaussian near 2.8 sigma. Fade its residual
        # tail to zero before this crop edge, without another spatial filter.
        weight = weight * _smoothstep((weight - 0.025) / 0.035)

    protected = exclusions[0][bounds]
    for exclusion in exclusions[1:]:
        protected = np.maximum(protected, exclusion[bounds])
    alpha = effective[bounds]
    if hard_exclusion:
        # Lip coverage already includes the Phase 2 soft mouth exclusion.
        np.multiply(weight, params.intensity, out=alpha)
        alpha[protected >= PROTECTED_CORE_THRESHOLD] = 0.0
    else:
        allowed = 1.0 - _smoothstep(protected / PROTECTED_CORE_THRESHOLD)
        weight = np.minimum(weight, allowed)
        np.multiply(weight, params.intensity, out=alpha)
    active = alpha > 0.0
    if not np.any(active):
        return TintResult(output, effective, 0)

    # Strength does not change the weighted reference color.
    right_mix = _side_balance(active, bounds, cheek_centers) if cheek_centers is not None else None
    rgb, limited = _shift_chroma(
        image[bounds][active], weight[active], alpha[active], params.target_rgb, right_mix
    )
    output_roi = output[bounds]
    output_roi[active] = rgb
    return TintResult(output, effective, limited)
