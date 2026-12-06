"""Fixed-luminance tint using the existing soft, source-space hair mask."""

from __future__ import annotations

import numpy as np

from dsp_facial_studio.effects.contracts import TintParams, TintResult
from dsp_facial_studio.effects.tint import render_tint, validated_coverages
from dsp_facial_studio.vision.contracts import SegmentationMasks

HAIR_EXCLUSIONS = ("skin", "eyes", "eyebrows", "outer_lips", "inner_mouth_exclusion")


def render_hair_tint(image: np.ndarray, masks: SegmentationMasks, params: TintParams) -> TintResult:
    """Shift hair chroma while preserving shadows, highlights and protected features."""
    hair, *exclusions = validated_coverages(image, masks, params, "hair", *HAIR_EXCLUSIONS)
    return render_tint(image, hair, params, exclusions=tuple(exclusions))
