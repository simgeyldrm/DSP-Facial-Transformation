"""Analytic and integration coverage for the opt-in classical FR5 stages."""

from dataclasses import replace

import cv2
import numpy as np
import pytest

from dsp_facial_studio.effects.advanced_age import (
    AdvancedAgeParams,
    prepare_hair_graying,
    prepare_wrinkles,
    render_hair_graying,
    render_wrinkles,
    wrinkle_profile,
)
from dsp_facial_studio.effects.age import SkinEffect, SkinTextureParams, render_skin_texture
from dsp_facial_studio.effects.color import linear_luminance, linear_to_srgb, srgb_to_linear
from dsp_facial_studio.effects.composition import EffectComposer, EffectRecipe, TintPresetRef
from dsp_facial_studio.effects.expressions import (
    AgeGeometryParams,
    GeometricEffect,
    GeometryParams,
    compile_facial_warps,
    prepare_facial_map,
)
from dsp_facial_studio.effects.glasses import EyeAnchors, GlassesSettings, render_glasses
from dsp_facial_studio.effects.hair import render_hair_tint
from dsp_facial_studio.effects.makeup import render_lipstick
from dsp_facial_studio.effects.warp import compose_inverse_map, resample_rgb
from dsp_facial_studio.still_session import StillImageSession
from dsp_facial_studio.vision import ManualGeometryProvider
from dsp_facial_studio.vision.contracts import CANONICAL_MASK_NAMES, SegmentationMasks


def mask_set(shape, **layers):
    values = dict.fromkeys(CANONICAL_MASK_NAMES, np.zeros(shape, np.float32))
    return SegmentationMasks(shape, **(values | layers))


def coverage(field):
    weights = np.zeros(field.shape, dtype=np.float32)
    if field.bounds is not None:
        weights[field.bounds] = field.weights
    return weights


@pytest.fixture
def scene():
    shape = (240, 280)
    y, x = np.indices(shape)
    image = np.stack(
        (0.64 + 0.05 * np.cos(x * 0.5), 0.48 + 0.03 * np.sin(y * 0.55), np.full(shape, 0.36)),
        axis=-1,
    ).astype(np.float32)
    box = (60, 28, 160, 170)
    face = ManualGeometryProvider(
        box, {"left_eye_center": (103, 88), "right_eye_center": (177, 88)}
    ).detect(image)
    skin = ((x >= 60) & (x < 220) & (y >= 28) & (y < 198)).astype(np.float32)
    hair = ((x >= 40) & (x < 240) & (y >= 10) & (y < 27)).astype(np.float32)
    lips = (((x - 140) ** 2 / 15**2 + (y - 145) ** 2 / 7**2) <= 1).astype(np.float32)
    masks = mask_set(shape, skin=skin, face_oval=skin, hair=hair, outer_lips=lips)
    return image, face, masks


def test_gaussian_ridge_width_and_smooth_compact_tail():
    widths = (1.1, 2.2)
    for width in widths:
        targets = np.array((0.0, width, 2 * width, 3 * width, 4 * width))
        np.testing.assert_allclose(
            wrinkle_profile(targets, width), (1.0, np.exp(-1), np.exp(-4), 0, 0)
        )
        assert wrinkle_profile(np.array([3 * width - 0.001]), width)[0] < 1e-8


def test_forehead_wave_scales_and_nasolabial_endpoints_fade(scene):
    image, face, masks = scene
    field = prepare_wrinkles(face, masks)
    full = coverage(field)
    assert full.max() > 0.96
    # Independently predict the center wave in working coordinates.
    x, y, w, h = face.bbox
    center_x = int(x + 0.5 * w)
    center_y = int(round(y + 0.08 * h + 0.008 * w * np.sin(0.5 / 0.06)))
    assert full[center_y, center_x] > 0.80
    p0 = (round(x + 0.4 * w), round(y + 0.63 * h))
    mid = (round(x + 0.365 * w), round(y + 0.735 * h))
    p1 = (round(x + 0.33 * w), round(y + 0.84 * h))
    assert full[mid[1], mid[0]] > 0.70
    assert full[p0[1], p0[0]] < 0.01 and full[p1[1], p1[0]] < 0.01
    big = (image.shape[0] * 2, image.shape[1] * 2)
    doubled = np.zeros((*big, 3), np.float32)
    bigger_face = ManualGeometryProvider(tuple(2 * v for v in face.bbox)).detect(doubled)
    bigger = prepare_wrinkles(
        bigger_face,
        mask_set(big, skin=np.ones(big, np.float32), face_oval=np.ones(big, np.float32)),
    )
    compare = coverage(bigger)[::2, ::2]
    np.testing.assert_allclose(compare[full > 0.2], full[full > 0.2], atol=3e-6)
    assert field.weights is not None and not field.weights.flags.writeable


@pytest.mark.parametrize(
    "name", ["eyes", "eyebrows", "outer_lips", "inner_mouth_exclusion", "face_oval"]
)
def test_wrinkle_protection_and_exact_support(scene, name):
    image, face, masks = scene
    region = (slice(33, 62), slice(128, 153))
    protection = getattr(masks, name).copy()
    protection[region] = 0.0 if name == "face_oval" else 0.5
    protected = replace(masks, **{name: protection})
    before = image.copy()
    field = prepare_wrinkles(face, protected)
    one = render_wrinkles(image, field, 1)
    two = render_wrinkles(image, field, 1)
    assert one.effective_support.any() and not one.effective_support[region].any()
    np.testing.assert_array_equal(one.image, two.image)
    np.testing.assert_array_equal(one.image[~one.effective_support], before[~one.effective_support])
    np.testing.assert_array_equal(image, before)
    source_y = linear_luminance(srgb_to_linear(image))
    delta = linear_luminance(srgb_to_linear(one.image)) - source_y
    assert -0.040001 <= delta.min() < -0.025
    assert delta.max() == 0 and np.isfinite(one.image).all()


@pytest.mark.parametrize(
    "base", [(0.03, 0.015, 0.01), (0.28, 0.16, 0.07), (0.86, 0.73, 0.50), (1.0, 0.0, 1.0)]
)
def test_gray_neutralizes_with_bounded_tone_and_retained_texture(base):
    ramp = np.linspace(0.70, 1, 13)[None, :, None]
    linear = np.repeat(ramp * np.array(base), 11, axis=0)
    source = linear_to_srgb(linear).astype(np.float32)
    shape = source.shape[:2]
    masks = mask_set(shape, hair=np.ones(shape, np.float32))
    field = prepare_hair_graying(masks)
    actual = srgb_to_linear(render_hair_graying(source, field, 1).image)
    original = srgb_to_linear(source)
    y = linear_luminance(original)
    yy = linear_luminance(actual)
    np.testing.assert_allclose(yy, 0.92 * y + 0.08 * 0.33, atol=1.1e-7)
    np.testing.assert_allclose(np.diff(yy, axis=1), 0.92 * np.diff(y, axis=1), atol=1.4e-7)
    np.testing.assert_allclose(
        actual - yy[..., None], 0.15 * (original - y[..., None]), atol=1.1e-7
    )
    assert 0 <= actual.min() <= actual.max() <= 1


def test_gray_soft_support_feature_protection_and_zero_identity(scene):
    image, face, masks = scene
    hair = masks.hair.copy()
    hair[12, 50:55] = 0.25
    hair[100:110, 100:110] = 1.0  # Deliberate overlap with the protected face oval.
    eyes = masks.eyes.copy()
    eyes[13, 50] = 0.5
    gray = prepare_hair_graying(replace(masks, hair=hair, eyes=eyes))
    result = render_hair_graying(image, gray, 1)
    assert result.effective_support[12, 52]
    assert not result.effective_support[13, 50]
    assert not result.effective_support[102, 102]
    assert coverage(gray)[12, 52] == 0.25
    np.testing.assert_array_equal(
        result.image[~result.effective_support], image[~result.effective_support]
    )
    for effect, field in (
        (render_hair_graying, gray),
        (render_wrinkles, prepare_wrinkles(face, masks)),
    ):
        off = effect(image, field, 0)
        np.testing.assert_array_equal(off.image, image)
        assert not off.effective_support.any()


@pytest.mark.parametrize("cue, expected", [(SkinEffect.AGING, 2), (SkinEffect.REJUVENATION, 4)])
def test_age_warp_compact_valid_and_transportable(scene, cue, expected):
    image, face, _ = scene
    compiled = compile_facial_warps(face, (AgeGeometryParams(cue, 1),))
    assert len(compiled.primitives) == expected and not compiled.skipped
    jaw = compiled.primitives[-2:]
    width, height = face.bbox[2:]
    if expected == 2:
        for primitive in jaw:
            assert primitive.displacement == pytest.approx(
                (0.0, min(0.04 * height, 0.245 * primitive.radius))
            )
    else:
        assert jaw[0].displacement == pytest.approx((0.02 * width, 0.0))
        assert jaw[1].displacement == pytest.approx((-0.02 * width, 0.0))
        assert all(p.radial == 0.10 for p in compiled.primitives[:2])
    warp = compose_inverse_map(prepare_facial_map(compiled))
    assert warp.support.any() and warp.displacement.max() <= compiled.scale * 0.30 + 0.001
    assert warp.source_x.min() >= 0 and warp.source_x.max() <= image.shape[1] - 1
    assert warp.source_y.min() >= 0 and warp.source_y.max() <= image.shape[0] - 1
    assert warp.jacobian_min.min() > 0
    points = np.array([*face.landmarks.values(), *(p.center for p in jaw)])
    mapped = warp.transform_points(points)
    assert (abs(mapped - points) > 0.01).any()
    np.testing.assert_allclose(warp.source_points(mapped), points, atol=0.015)
    support = np.zeros(image.shape[:2], dtype=bool)
    support[warp.roi] = warp.support
    np.testing.assert_array_equal(resample_rgb(image, warp)[~support], image[~support])


def test_combined_recipe_exact_order_with_one_rgb_resample(scene, monkeypatch):
    image, face, masks = scene
    age = AdvancedAgeParams(SkinEffect.AGING, 0.8, 0.6, 0.7)
    recipe = EffectRecipe(
        skin=SkinTextureParams(SkinEffect.AGING, 0.4),
        age=age,
        hair_tint=TintPresetRef("hair.auburn"),
        lipstick=TintPresetRef("lipstick.coral"),
        geometry=(
            GeometryParams(GeometricEffect.SMILE, 0.4),
            GeometryParams(GeometricEffect.EYE_ENLARGE, 0.25),
            GeometryParams(GeometricEffect.FACE_SLIM, 0.3),
        ),
        glasses=GlassesSettings("glasses.black-frame"),
    )
    expected = render_skin_texture(image, masks, recipe.skin).image
    expected = render_wrinkles(expected, prepare_wrinkles(face, masks), age.wrinkles).image
    expected = render_hair_tint(expected, masks, recipe.tint("hair_tint")).image
    expected = render_hair_graying(expected, prepare_hair_graying(masks), age.hair_gray).image
    expected = render_lipstick(expected, masks, recipe.tint("lipstick")).image
    warp = compose_inverse_map(
        prepare_facial_map(compile_facial_warps(face, recipe.active_geometry))
    )
    anchors = EyeAnchors.from_geometry(face)
    left, right = warp.transform_points(np.array([anchors.left, anchors.right]))
    dest = replace(anchors, left=tuple(left), right=tuple(right))
    expected = render_glasses(resample_rgb(expected, warp), dest, recipe.glasses).image
    calls = []
    original = cv2.remap

    def record(pixels, *args, **kwargs):
        if pixels.ndim == 3:
            calls.append(pixels.shape)
        return original(pixels, *args, **kwargs)

    monkeypatch.setattr(cv2, "remap", record)
    composer = EffectComposer(image, face, masks)
    before = image.copy()
    result = composer.render(recipe)
    assert len(calls) == result.rgb_resampling_calls == 1
    assert result.output_eyes == dest
    np.testing.assert_array_equal(result.image, expected)
    np.testing.assert_array_equal(
        result.image[~result.effective_support], image[~result.effective_support]
    )
    np.testing.assert_array_equal(image, before)


def test_age_cache_selectivity_and_backward_compatibility(scene):
    image, face, masks = scene
    plain = EffectRecipe(
        skin=SkinTextureParams(SkinEffect.AGING, 0.35), hair_tint=TintPresetRef("hair.auburn")
    )
    composer = EffectComposer(image, face, masks)
    inactive = replace(plain, age=AdvancedAgeParams(SkinEffect.AGING))
    np.testing.assert_array_equal(composer.render(plain).image, composer.render(inactive).image)
    first = replace(plain, age=AdvancedAgeParams(SkinEffect.AGING, 0.5, 0.4, 0.3))
    composer.render(first)
    gray = replace(first, age=replace(first.age, hair_gray=0.8))
    actual = composer.render(gray)
    assert {"wrinkles", "hair_tint", "hair_gray_field", "geometry_map", "output_anchors"} <= set(
        actual.cache_hits
    )
    assert {"hair_gray", "warped_rgb", "final"} <= set(actual.cache_misses)
    np.testing.assert_array_equal(actual.image, composer.render(gray, use_cache=False).image)
    geo = composer.render(replace(gray, age=replace(gray.age, geometry=0.75)))
    assert {"wrinkles", "hair_gray"} <= set(geo.cache_hits)
    assert {"geometry_map", "warped_rgb", "output_anchors"} <= set(geo.cache_misses)
    composer.render(gray)
    composer.set_masks(mask_set(image.shape[:2]))
    no_support = composer.render(gray)
    assert "geometry_map" in no_support.cache_hits
    assert {"wrinkle_field", "hair_gray_field"} <= set(no_support.cache_misses)


def test_missing_analysis_and_invalid_mode_fail_safely(scene):
    image, face, masks = scene
    with pytest.raises(ValueError):
        AdvancedAgeParams(SkinEffect.REJUVENATION, wrinkles=0.5)
    with pytest.raises(ValueError):
        AdvancedAgeParams(SkinEffect.AGING, geometry=2)
    with pytest.raises(ValueError):
        EffectRecipe(
            skin=SkinTextureParams(SkinEffect.REJUVENATION),
            age=AdvancedAgeParams(SkinEffect.AGING, wrinkles=0.5),
        )
    composer = EffectComposer(image)
    idle = composer.render(EffectRecipe(age=AdvancedAgeParams(SkinEffect.AGING)))
    assert not idle.warnings and not idle.changed_pixels.any() and idle.rgb_resampling_calls == 0
    missing = composer.render(EffectRecipe(age=AdvancedAgeParams(SkinEffect.AGING, 1, 1, 1)))
    assert len(missing.warnings) == 3
    np.testing.assert_array_equal(missing.image, image)
    mouth_missing = replace(
        face, contours={k: v for k, v in face.contours.items() if k != "outer_lips"}
    )
    cmd = compile_facial_warps(mouth_missing, (AgeGeometryParams(SkinEffect.AGING, 1),))
    assert not cmd.primitives and set(cmd.skipped) == {"age_left_jaw", "age_right_jaw"}


def test_age_only_geometry_avoids_segmentation_and_exports_current_recipe(scene, tmp_path):
    source, _, _ = scene
    path = tmp_path / "face.png"
    cv2.imwrite(str(path), np.rint(source[..., ::-1] * 255).astype(np.uint8))
    with StillImageSession() as session:
        session.load(path)
        session.configure_provider("manual", manual_box=(60, 28, 160, 170))
        recipe = EffectRecipe(age=AdvancedAgeParams(SkinEffect.REJUVENATION, geometry=0.65))
        result = session.render(recipe)
        assert result.rgb_resampling_calls == 1
        assert session.calls.geometry == 1 and session.calls.segmentation == 0
        target = tmp_path / "aged.png"
        manifest = session.export(target)
        assert manifest["recipe"]["age"]["geometry"] == 0.65
        expected = np.rint(result.image * 255).astype(np.uint8)
        np.testing.assert_array_equal(cv2.imread(str(target))[..., ::-1], expected)
        reset = session.reset()
        np.testing.assert_array_equal(reset.image, session.original())
        assert "age" not in session.export(tmp_path / "reset.png")["recipe"]
