"""Synthetic geometry-derived coverage and color tests for the four tint entry points."""

from dataclasses import replace
from functools import partial

import numpy as np
import pytest

from dsp_facial_studio.effects import (
    LipstickParams,
    TintParams,
    render_blush,
    render_eyeshadow,
    render_hair_tint,
    render_lipstick,
)
from dsp_facial_studio.effects.color import (
    cie_lightness,
    linear_luminance,
    linear_to_srgb,
    srgb_to_linear,
)
from dsp_facial_studio.effects.hair import HAIR_EXCLUSIONS
from dsp_facial_studio.effects.makeup import BLUSH_EXCLUSIONS, EYESHADOW_EXCLUSIONS
from dsp_facial_studio.vision.classical import ManualGeometryProvider
from dsp_facial_studio.vision.contracts import CANONICAL_MASK_NAMES, SegmentationMasks

SHAPE = (9, 21)
GEOMETRY = ManualGeometryProvider(
    (0, 0, 21, 9), manual_landmarks={"left_cheek": (3, 4), "right_cheek": (18, 4)}
).detect(np.zeros((*SHAPE, 3), dtype=np.float32))
assert GEOMETRY is not None
blush = partial(render_blush, geometry=GEOMETRY)
EFFECTS = (
    (render_lipstick, LipstickParams, "outer_lips", ("inner_mouth_exclusion",)),
    (render_eyeshadow, TintParams, "eyelids", EYESHADOW_EXCLUSIONS),
    (blush, TintParams, "cheeks", BLUSH_EXCLUSIONS),
    (render_hair_tint, TintParams, "hair", HAIR_EXCLUSIONS),
)
EFFECT_IDS = ("lipstick", "eyeshadow", "blush", "hair")


def mask_fields(coverage_name: str) -> dict[str, np.ndarray]:
    fields = {key: np.zeros(SHAPE, dtype=np.float32) for key in CANONICAL_MASK_NAMES}
    if coverage_name == "cheeks":
        fields["skin"].fill(1.0)
        fields["face_oval"].fill(1.0)
    return fields


def source_texture() -> np.ndarray:
    ramp = np.linspace(0.0, 1.0, SHAPE[1])
    return np.broadcast_to(linear_to_srgb(ramp)[None, :, None], (*SHAPE, 3)).astype(np.float32)


@pytest.mark.parametrize(
    ("render", "params", "coverage_name", "protected"), EFFECTS, ids=EFFECT_IDS
)
@pytest.mark.parametrize("empty", [False, True])
def test_inactive_render_is_exact(render, params, coverage_name, protected, empty) -> None:
    image = source_texture()
    image[0, 0, 0] = -0.0
    fields = mask_fields(coverage_name)
    if not empty:
        fields[coverage_name][0:6, 2:10] = 0.8
    masks = SegmentationMasks(SHAPE, **fields)
    result = render(image, masks, params((0.86, 0.32, 0.20), 1.0 if empty else 0.0))
    np.testing.assert_array_equal(result.image.view(np.uint32), image.view(np.uint32))
    assert not np.shares_memory(result.image, image)
    assert not result.effective_mask.any()


@pytest.mark.parametrize(
    ("render", "params", "coverage_name", "protected"), EFFECTS, ids=EFFECT_IDS
)
def test_protected_cores_and_all_other_pixels_outside_support_are_unchanged(
    render, params, coverage_name, protected
) -> None:
    image = source_texture()
    color = (0.72, 0.23, 0.30)
    fields = mask_fields(coverage_name)
    # Only one side has supplied coverage and it meets the top/left frame edges.
    fields[coverage_name][:5, :9] = 0.75
    fields[coverage_name][4, :9] = 0.25
    for x, name in enumerate(protected, start=1):
        fields[name][1, x] = 0.5
    core = np.logical_or.reduce([fields[name] >= 0.5 for name in protected])
    before = image.copy()
    for mask in fields.values():
        mask.flags.writeable = False
    image.flags.writeable = False
    masks = SegmentationMasks(SHAPE, **fields)
    result = render(image, masks, params(color, 0.8))
    support = result.effective_mask > 0
    assert not support[core].any()
    assert not support[:, 9:].any()
    assert result.effective_mask[4, 6] < result.effective_mask[3, 6]
    assert np.any(result.image[support] != before[support])
    np.testing.assert_array_equal(result.image[core | ~support], before[core | ~support])
    np.testing.assert_array_equal(image, before)
    for name, mask in masks.as_dict().items():
        np.testing.assert_array_equal(mask, fields[name])
    repeated = render(image, masks, params(color, 0.8))
    np.testing.assert_array_equal(repeated.image, result.image)
    np.testing.assert_array_equal(repeated.effective_mask, result.effective_mask)


@pytest.mark.parametrize(
    ("render", "params", "coverage_name", "protected"), EFFECTS, ids=EFFECT_IDS
)
@pytest.mark.parametrize("color", [(1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 0, 0), (1, 1, 1)])
def test_extreme_swatches_preserve_lightness_and_lightness_gradients(
    render, params, coverage_name, protected, color
) -> None:
    image = source_texture()
    fields = mask_fields(coverage_name)
    fields[coverage_name].fill(1.0)
    result = render(image, SegmentationMasks(SHAPE, **fields), params(color))
    before = cie_lightness(linear_luminance(srgb_to_linear(image)))
    after = cie_lightness(linear_luminance(srgb_to_linear(result.image)))
    assert result.image.dtype == np.float32 and result.image.shape == image.shape
    assert np.isfinite(result.image).all() and result.image.min() >= 0 and result.image.max() <= 1
    if sum(color) == 1:
        assert 0 < result.gamut_limited_pixels <= before.size
    np.testing.assert_array_equal(result.image[:, [0, -1]], image[:, [0, -1]])
    np.testing.assert_allclose(after, before, rtol=0, atol=1e-4)
    np.testing.assert_allclose(np.diff(after, axis=1), np.diff(before, axis=1), rtol=0, atol=1e-4)


@pytest.mark.parametrize(
    ("render", "params", "coverage_name", "protected"), EFFECTS, ids=EFFECT_IDS
)
def test_shape_and_parameters_are_checked(render, params, coverage_name, protected) -> None:
    image = source_texture()
    masks = SegmentationMasks(SHAPE, **mask_fields(coverage_name))
    with pytest.raises(ValueError, match="intensity"):
        params((0.50, 0.50, 0.50), float("nan"))
    with pytest.raises(ValueError, match="image_shape"):
        render(image[:-1], masks, params((0.5, 0.5, 0.5)))
    getattr(masks, protected[0]).dtype = np.uint32
    with pytest.raises(TypeError, match=protected[0]):
        render(image, masks, params((0.5, 0.5, 0.5)))


def test_cheek_tail_and_skin_limit_are_continuous() -> None:
    fields = mask_fields("cheeks")
    fields["cheeks"][4, :6] = (0.025, 0.0425, 0.060, 0.25, 0.7, 0.7)
    fields["skin"][4, 4] = 0.3
    fields["face_oval"][4, 5] = 0.15
    out = blush(source_texture(), SegmentationMasks(SHAPE, **fields), TintParams((0.7, 0.3, 0.4)))
    np.testing.assert_allclose(out.effective_mask[4, :6], (0, 0.02125, 0.06, 0.25, 0.3, 0.15))


def test_eyelid_soft_guard_caps_existing_coverage_without_multiplying_it() -> None:
    fields = mask_fields("eyelids")
    fields["eyelids"][2, :3] = (0.8, 0.2, 0.8)
    fields["eyes"][2, :3] = (0.25, 0.25, 0.50)
    masks = SegmentationMasks(SHAPE, **fields)
    out = render_eyeshadow(source_texture(), masks, TintParams((0.6, 0.4, 0.55), 1.0))
    np.testing.assert_array_equal(out.effective_mask[2, :3], np.array([0.5, 0.2, 0], np.float32))


def test_unequally_colored_cheeks_use_independent_reference_colors() -> None:
    fields = mask_fields("cheeks")
    fields["cheeks"][:, 1:5] = 1.0
    fields["cheeks"][2:8, 16:20] = 1.0
    image = np.empty((*SHAPE, 3), dtype=np.float32)
    image[:, :10] = (0.49, 0.56, 0.44)
    image[:, 10:] = (0.62, 0.49, 0.60)
    params = TintParams((0.60, 0.51, 0.50))
    out = blush(image, SegmentationMasks(SHAPE, **fields), params)
    support = out.effective_mask > 0.0
    linear = srgb_to_linear(out.image[support])
    swatch = srgb_to_linear(np.array(params.target_rgb))
    reference = swatch - linear_luminance(swatch)
    assert not out.gamut_limited_pixels
    np.testing.assert_allclose(
        linear - linear_luminance(linear)[:, None],
        np.broadcast_to(reference, linear.shape),
        rtol=0,
        atol=1e-7,
    )


def test_blush_rejects_geometry_from_different_working_image_shape() -> None:
    fields = mask_fields("cheeks")
    geometry = replace(GEOMETRY, image_shape=(10, 21))
    with pytest.raises(ValueError, match="Geometry image_shape"):
        render_blush(
            source_texture(),
            SegmentationMasks(SHAPE, **fields),
            TintParams((0.7, 0.3, 0.4)),
            geometry=geometry,
        )
