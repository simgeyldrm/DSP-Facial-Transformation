"""Luminance-preserving makeup using geometry-derived Phase 2 masks.

All masks and rendered pixels use the source image's coordinates. The effects
reuse the provider's feathering and apply no resampling or boundary extension.
"""

from __future__ import annotations

import numpy as np

from dsp_facial_studio.effects.contracts import (
    LipstickParams,
    LipstickResult,
    TintParams,
    TintResult,
)
from dsp_facial_studio.effects.tint import (
    PROTECTED_CORE_THRESHOLD,
    render_tint,
    validated_coverages,
)
from dsp_facial_studio.vision.contracts import FaceGeometry, SegmentationMasks, clip_point_to_image

MOUTH_CORE_THRESHOLD = PROTECTED_CORE_THRESHOLD
EYESHADOW_EXCLUSIONS = ("eyes", "eyebrows")
BLUSH_EXCLUSIONS = ("outer_lips", "inner_mouth_exclusion", "eyes", "eyebrows", "hair")


def render_lipstick(
    image: np.ndarray, masks: SegmentationMasks, params: LipstickParams
) -> LipstickResult:
    """Tint guarded lip pixels without mutating the inputs or calling providers.

    Phase 2 supplies lip coverage already attenuated by the soft mouth exclusion.
    This effect only adds an exact zero-alpha guard at and above the mouth-core threshold.
    """
    if not isinstance(params, LipstickParams):
        raise TypeError("params must be a LipstickParams instance.")
    lips, mouth = validated_coverages(image, masks, params, "outer_lips", "inner_mouth_exclusion")
    result = render_tint(image, lips, params, exclusions=(mouth,), hard_exclusion=True)
    return LipstickResult(result.image, result.effective_mask, result.gamut_limited_pixels)


def render_eyeshadow(image: np.ndarray, masks: SegmentationMasks, params: TintParams) -> TintResult:
    """Tint visible eyelid coverage, protecting the supplied eye and brow regions."""
    lids, *exclusions = validated_coverages(image, masks, params, "eyelids", *EYESHADOW_EXCLUSIONS)
    return render_tint(image, lids, params, exclusions=tuple(exclusions))


def render_blush(
    image: np.ndarray, masks: SegmentationMasks, params: TintParams, *, geometry: FaceGeometry
) -> TintResult:
    """Tint existing roll-aligned cheek Gaussians within visible facial skin."""
    cheeks, skin, face, *exclusions = validated_coverages(
        image, masks, params, "cheeks", "skin", "face_oval", *BLUSH_EXCLUSIONS
    )
    if not isinstance(geometry, FaceGeometry):
        raise TypeError("geometry must be a FaceGeometry instance.")
    if geometry.image_shape != masks.image_shape:
        raise ValueError("Geometry image_shape must match the image and masks.")
    centers = None
    if all(key in geometry.landmarks for key in ("left_cheek", "right_cheek")):
        height, width = geometry.image_shape
        centers = (
            clip_point_to_image(geometry.landmarks["left_cheek"], height, width),
            clip_point_to_image(geometry.landmarks["right_cheek"], height, width),
        )
    return render_tint(
        image,
        cheeks,
        params,
        limits=(skin, face),
        exclusions=tuple(exclusions),
        fade_gaussian_tail=True,
        cheek_centers=centers,
    )
