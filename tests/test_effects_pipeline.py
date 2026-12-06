"""Integration checks with the untouched Phase 2 provider contracts."""

from pathlib import Path

import numpy as np
import pytest

from dsp_facial_studio.core.image_io import load_image
from dsp_facial_studio.effects import LipstickParams, render_lipstick
from dsp_facial_studio.effects.makeup import MOUTH_CORE_THRESHOLD
from dsp_facial_studio.vision import (
    ClassicalHaarGeometryProvider,
    ClassicalSegmentationProvider,
    ManualGeometryProvider,
    OnnxFaceLandmarkerProvider,
    OptionalProviderUnavailableError,
    is_onnx_available,
)

SAMPLE = Path(__file__).resolve().parents[1] / "sample.jpg"


@pytest.mark.parametrize("provider_name", ["haar", "manual", "onnx"])
def test_lipstick_reuses_provider_masks_without_mutating_analysis(provider_name: str) -> None:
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
    source = load_image(SAMPLE, max_dimension=800)
    with provider:
        geometry = provider.detect(source)
    assert geometry is not None
    masks = ClassicalSegmentationProvider().segment(source, geometry)
    image_before = source.tobytes()
    masks_before = {name: mask.tobytes() for name, mask in masks.as_dict().items()}
    contours_before = {name: contour.tobytes() for name, contour in geometry.contours.items()}
    landmarks_before = geometry.landmarks.copy()
    for target in ((0.72, 0.10, 0.15), (0.42, 0.06, 0.14)):
        result = render_lipstick(source, masks, LipstickParams(target, 0.85))
        core = masks.inner_mouth_exclusion >= MOUTH_CORE_THRESHOLD
        coverage = result.effective_mask > 0
        assert coverage.any()
        assert np.any(result.image[coverage] != source[coverage])
        np.testing.assert_array_equal(result.image[~coverage | core], source[~coverage | core])
    assert source.tobytes() == image_before
    assert {name: mask.tobytes() for name, mask in masks.as_dict().items()} == masks_before
    assert {
        name: contour.tobytes() for name, contour in geometry.contours.items()
    } == contours_before
    assert geometry.landmarks == landmarks_before
