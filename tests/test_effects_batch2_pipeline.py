"""Integration with Haar, manual and optional offline ONNX geometry."""

from functools import partial
from pathlib import Path

import numpy as np
import pytest

from dsp_facial_studio.core.image_io import load_image
from dsp_facial_studio.effects import TintParams, render_blush, render_eyeshadow, render_hair_tint
from dsp_facial_studio.effects.hair import HAIR_EXCLUSIONS
from dsp_facial_studio.effects.makeup import BLUSH_EXCLUSIONS, EYESHADOW_EXCLUSIONS
from dsp_facial_studio.vision import (
    ClassicalHaarGeometryProvider,
    ClassicalSegmentationProvider,
    ManualGeometryProvider,
    OnnxFaceLandmarkerProvider,
    OptionalProviderUnavailableError,
    is_onnx_available,
)

SAMPLE = Path(__file__).resolve().parents[1] / "sample.png"


@pytest.mark.parametrize("provider_name", ["haar", "manual", "onnx"])
def test_new_tints_share_one_analysis_without_mutating_it(provider_name: str) -> None:
    if provider_name == "onnx":
        if not is_onnx_available():
            pytest.skip("Optional ONNX Runtime unavailable.")
        try:
            provider = OnnxFaceLandmarkerProvider(allow_download=False)
        except OptionalProviderUnavailableError as exc:
            pytest.skip(f"Optional cached ONNX geometry unavailable: {exc}")
    elif provider_name == "manual":
        provider = ManualGeometryProvider((206, 168, 355, 355))
    else:
        provider = ClassicalHaarGeometryProvider()
    image = load_image(SAMPLE, max_dimension=800)
    with provider:
        geometry = provider.detect(image)
    assert geometry is not None
    masks = ClassicalSegmentationProvider().segment(image, geometry)
    before = image.tobytes()
    mask_bytes = {name: value.tobytes() for name, value in masks.as_dict().items()}
    contour_bytes = {name: value.tobytes() for name, value in geometry.contours.items()}
    landmarks = geometry.landmarks.copy()
    for render, excluded, target in (
        (render_eyeshadow, EYESHADOW_EXCLUSIONS, (0.60, 0.40, 0.55)),
        (partial(render_blush, geometry=geometry), BLUSH_EXCLUSIONS, (0.90, 0.45, 0.50)),
        (render_hair_tint, HAIR_EXCLUSIONS, (0.70, 0.22, 0.10)),
    ):
        marked = np.logical_or.reduce([getattr(masks, name) >= 0.5 for name in excluded])
        result = render(image, masks, TintParams(target, 0.7))
        coverage = result.effective_mask > 0.0
        assert coverage.any() and np.any(result.image[coverage] != image[coverage])
        np.testing.assert_array_equal(result.image[marked | ~coverage], image[marked | ~coverage])
    assert image.tobytes() == before
    assert {name: value.tobytes() for name, value in masks.as_dict().items()} == mask_bytes
    assert {name: value.tobytes() for name, value in geometry.contours.items()} == contour_bytes
    assert geometry.landmarks == landmarks
