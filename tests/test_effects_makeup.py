"""Numerical and mask contract checks for the classical lipstick renderer."""

import numpy as np
import pytest

from dsp_facial_studio.effects import LipstickParams, render_lipstick
from dsp_facial_studio.effects.color import (
    cie_lightness,
    linear_luminance,
    linear_to_srgb,
    srgb_to_linear,
)
from dsp_facial_studio.vision.contracts import CANONICAL_MASK_NAMES, SegmentationMasks

RED = (0.72, 0.10, 0.15)


def masks_for(lips: np.ndarray, mouth: np.ndarray | None = None) -> SegmentationMasks:
    fields = {name: np.zeros(lips.shape, dtype=np.float32) for name in CANONICAL_MASK_NAMES}
    fields["outer_lips"] = lips
    if mouth is not None:
        fields["inner_mouth_exclusion"] = mouth
    return SegmentationMasks(lips.shape, **fields)


@pytest.mark.parametrize("case", ["zero-strength", "empty-lips", "fully-excluded"])
def test_inactive_lipstick_is_bitwise_identity_with_unaliased_output(case: str) -> None:
    source = np.random.default_rng(71).random((9, 12, 3), dtype=np.float32)
    source[0, 0, 0] = -0.0
    source = source[:, ::2]
    lips = np.full(source.shape[:2], float(case != "empty-lips"), dtype=np.float32)
    mouth = np.full_like(lips, 0.5 if case == "fully-excluded" else 0.0)
    intensity = 0.0 if case == "zero-strength" else 1.0
    result = render_lipstick(source, masks_for(lips, mouth), LipstickParams(RED, intensity))
    np.testing.assert_array_equal(result.image.view(np.uint32), source.view(np.uint32))
    assert result.image.flags.c_contiguous
    assert not np.shares_memory(result.image, source)
    assert not result.effective_mask.any()
    assert result.gamut_limited_pixels == 0


def test_mouth_core_teeth_tongue_and_chin_stay_bitwise_unchanged() -> None:
    source = np.full((12, 20, 3), 0.40, dtype=np.float32)
    source[5, 8:12] = (0.95, 0.93, 0.89)  # tooth patch
    source[6, 8:12] = (0.64, 0.22, 0.25)  # tongue patch
    source[9:, 4:16] = (0.70, 0.53, 0.45)  # chin patch
    lips = np.zeros((12, 20), dtype=np.float32)
    lips[3:8, 4:16] = 0.75
    mouth = np.zeros_like(lips)
    mouth[5, 8:12] = 0.5
    mouth[6, 8:12] = 0.98
    mouth[4, 8:12] = 0.25
    original = source.copy()
    source.flags.writeable = False
    lips.flags.writeable = False
    mouth.flags.writeable = False
    masks = masks_for(lips, mouth)
    result = render_lipstick(source, masks, LipstickParams(RED, 0.8))
    protected = (mouth >= 0.5) | (lips == 0)
    np.testing.assert_array_equal(result.image[protected], original[protected])
    np.testing.assert_array_equal(result.image[9:, 4:16], original[9:, 4:16])
    np.testing.assert_allclose(result.effective_mask[4, 8:12], 0.6, rtol=0, atol=1e-7)
    assert not np.any(result.effective_mask[protected])
    assert np.any(result.image[~protected] != original[~protected])
    again = render_lipstick(source, masks, LipstickParams(RED, 0.8))
    np.testing.assert_array_equal(result.image, again.image)
    np.testing.assert_array_equal(result.effective_mask, again.effective_mask)
    np.testing.assert_array_equal(source, original)
    assert np.shares_memory(masks.outer_lips, lips)
    assert np.shares_memory(masks.inner_mouth_exclusion, mouth)


def test_soft_mask_and_strength_scale_an_unconstrained_linear_shift() -> None:
    source = np.tile(linear_to_srgb(np.array([0.3, 0.3, 0.3])), (1, 3, 1)).astype(np.float32)
    lips = np.array([[0.0, 0.25, 1.0]], dtype=np.float32)
    target = (0.63, 0.55, 0.50)
    partial = render_lipstick(source, masks_for(lips), LipstickParams(target, 0.4))
    full = render_lipstick(source, masks_for(lips), LipstickParams(target, 1.0))
    baseline = srgb_to_linear(source)
    shift = srgb_to_linear(full.image) - baseline
    partial_shift = srgb_to_linear(partial.image) - baseline
    np.testing.assert_allclose(shift[0, 1], shift[0, 2] * 0.25, rtol=0, atol=6e-8)
    np.testing.assert_allclose(partial_shift, shift * 0.4, rtol=0, atol=6e-8)
    swatch = srgb_to_linear(np.array(target))
    expected_direction = swatch - np.dot(swatch, [0.2126, 0.7152, 0.0722])
    np.testing.assert_allclose(shift[0, 2], expected_direction, rtol=0, atol=6e-8)
    assert partial.gamut_limited_pixels == full.gamut_limited_pixels == 0


@pytest.mark.parametrize("color", [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)])
def test_gamut_limited_shift_preserves_lightness_and_shading_gradient(color) -> None:
    texture = np.broadcast_to(np.linspace(0.01, 0.99, 40), (3, 40))
    linear = np.repeat(texture[..., None], 3, axis=-1)
    source = linear_to_srgb(linear).astype(np.float32)
    masks = masks_for(np.ones(source.shape[:2], dtype=np.float32))
    result = render_lipstick(source, masks, LipstickParams(color))
    before_y = linear_luminance(srgb_to_linear(source))
    after_y = linear_luminance(srgb_to_linear(result.image))
    before_lightness, after_lightness = cie_lightness(before_y), cie_lightness(after_y)
    assert 0 < result.gamut_limited_pixels <= texture.size
    assert result.image.dtype == np.float32
    assert np.isfinite(result.image).all() and result.image.min() >= 0 and result.image.max() <= 1
    np.testing.assert_allclose(after_y, before_y, rtol=0, atol=2e-6)
    np.testing.assert_allclose(after_lightness, before_lightness, rtol=0, atol=1e-4)
    np.testing.assert_allclose(
        np.diff(after_lightness), np.diff(before_lightness), rtol=0, atol=1e-4
    )


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -0.1, 1.1])
def test_invalid_numeric_parameters_are_rejected(value: float) -> None:
    with pytest.raises(ValueError, match="intensity"):
        LipstickParams(RED, value)
    with pytest.raises(ValueError, match="target_rgb red"):
        LipstickParams((value, 0.5, 0.5))


def test_invalid_parameter_types_and_triplet_length() -> None:
    with pytest.raises(TypeError, match="intensity"):
        LipstickParams(RED, True)
    with pytest.raises(TypeError, match="target_rgb green"):
        LipstickParams((0.4, "0.5", 0.5))
    with pytest.raises(ValueError, match="exactly three"):
        LipstickParams((0.1, 0.2))


@pytest.mark.parametrize("name", ["outer_lips", "inner_mouth_exclusion"])
@pytest.mark.parametrize("value", [float("nan"), -0.1, 1.1])
def test_mutated_phase2_masks_are_rejected_at_render(name: str, value: float) -> None:
    source = np.zeros((4, 5, 3), dtype=np.float32)
    masks = masks_for(np.ones(source.shape[:2], dtype=np.float32))
    getattr(masks, name)[0, 0] = value
    with pytest.raises(ValueError, match=name):
        render_lipstick(source, masks, LipstickParams(RED))


def test_invalid_image_and_mask_dimensions_are_rejected() -> None:
    source = np.zeros((4, 5, 3), dtype=np.float32)
    masks = masks_for(np.ones(source.shape[:2], dtype=np.float32))
    with pytest.raises(TypeError, match="float32"):
        render_lipstick(source.astype(np.float64), masks, LipstickParams(RED))
    with pytest.raises(ValueError, match="RGB"):
        render_lipstick(source[..., 0], masks, LipstickParams(RED))
    with pytest.raises(ValueError, match="image_shape"):
        render_lipstick(source[:, :-1], masks, LipstickParams(RED))
    source[0, 0, 0] = 1.1
    with pytest.raises(ValueError, match="Expected image values"):
        render_lipstick(source, masks, LipstickParams(RED))


def test_mask_array_dtype_and_shape_are_rechecked() -> None:
    source = np.zeros((4, 6, 3), dtype=np.float32)
    masks = masks_for(np.ones(source.shape[:2], dtype=np.float32))
    masks.outer_lips.dtype = np.uint32
    with pytest.raises(TypeError, match="outer_lips"):
        render_lipstick(source, masks, LipstickParams(RED))
    masks.outer_lips.dtype = np.float32
    masks.inner_mouth_exclusion.shape = (6, 4)
    with pytest.raises(ValueError, match="inner_mouth_exclusion"):
        render_lipstick(source, masks, LipstickParams(RED))
