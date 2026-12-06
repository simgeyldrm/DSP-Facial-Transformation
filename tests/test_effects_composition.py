from dataclasses import replace

import cv2
import numpy as np
import pytest

from dsp_facial_studio.effects.age import SkinEffect, SkinTextureParams, render_skin_texture
from dsp_facial_studio.effects.composition import EffectComposer, EffectRecipe, TintPresetRef
from dsp_facial_studio.effects.expressions import GeometricEffect, GeometryParams, render_geometry
from dsp_facial_studio.effects.glasses import EyeAnchors, GlassesSettings, render_glasses
from dsp_facial_studio.effects.hair import render_hair_tint
from dsp_facial_studio.effects.makeup import render_blush, render_eyeshadow, render_lipstick
from dsp_facial_studio.effects.metrics import analyze_still
from dsp_facial_studio.vision import ClassicalSegmentationProvider, ManualGeometryProvider
from dsp_facial_studio.vision.contracts import SegmentationMasks

BLACK = "glasses.black-frame"


@pytest.fixture
def analyzed():
    y, x = np.indices((151, 169))
    image = np.stack(
        (0.54 + 0.055 * np.cos(x * 0.65), 0.43 + 0.05 * np.sin(y * 0.69), np.full(x.shape, 0.35)),
        axis=-1,
    ).astype(np.float32)
    points = {"left_eye_center": (62, 55), "right_eye_center": (103, 57)}
    geometry = ManualGeometryProvider((21, 14, 123, 125), points).detect(image)
    masks = ClassicalSegmentationProvider().segment(image, geometry)
    return image, geometry, masks


def full_recipe():
    return EffectRecipe(
        skin=SkinTextureParams(SkinEffect.AGING, 0.65),
        hair_tint=TintPresetRef("hair.auburn"),
        lipstick=TintPresetRef("lipstick.burgundy"),
        eyeshadow=TintPresetRef("eyeshadow.plum"),
        blush=TintPresetRef("blush.rose"),
        geometry=(
            GeometryParams(GeometricEffect.BROW_RAISE),
            GeometryParams(GeometricEffect.EYE_ENLARGE),
        ),
        glasses=GlassesSettings(BLACK),
    )


def test_disabled_exact_identity_no_rgb_gather(analyzed, monkeypatch):
    image, face, masks = analyzed

    def forbidden(*args, **kwargs):
        pytest.fail("Inactive geometry must skip RGB resampling")

    monkeypatch.setattr(cv2, "remap", forbidden)
    recipe = EffectRecipe(
        skin=SkinTextureParams(SkinEffect.AGING, 0),
        lipstick=TintPresetRef("lipstick.coral", 0),
        geometry=(GeometryParams(GeometricEffect.EYE_ENLARGE, 0),),
        glasses=GlassesSettings(BLACK, opacity=0),
    )
    result = EffectComposer(image, face, masks).render(recipe)
    assert np.array_equal(image, result.image)
    assert not result.effective_support.any() and not result.changed_pixels.any()
    assert result.rgb_resampling_calls == 0


@pytest.mark.parametrize(
    "name", ["skin", "hair_tint", "lipstick", "eyeshadow", "blush", "geometry", "glasses"]
)
def test_single_effect_matches_standalone(analyzed, name):
    image, face, masks = analyzed
    data = full_recipe()
    recipe = EffectRecipe(**{name: getattr(data, name)})
    if name == "skin":
        expected = render_skin_texture(image, masks, recipe.skin)
    elif name == "geometry":
        expected = render_geometry(image, face, recipe.geometry)
    elif name == "glasses":
        expected = render_glasses(image, EyeAnchors.from_geometry(face), recipe.glasses)
    else:
        funcs = {
            "hair_tint": render_hair_tint,
            "lipstick": render_lipstick,
            "eyeshadow": render_eyeshadow,
            "blush": render_blush,
        }
        extra = {"geometry": face} if name == "blush" else {}
        expected = funcs[name](image, masks, recipe.tint(name), **extra)
    actual = EffectComposer(image, face, masks).render(recipe).image
    assert np.array_equal(actual, expected.image)


def test_order_landmark_transport_and_exactly_one_rgb_gather(analyzed, monkeypatch):
    image, face, masks = analyzed
    # Construct an overlapping brow cue so forward transport changes an eye.
    face = replace(face, landmarks={**face.landmarks, "left_eyebrow_center": (62, 52)})
    recipe = full_recipe()
    x = render_skin_texture(image, masks, recipe.skin).image
    x = render_hair_tint(x, masks, recipe.tint("hair_tint")).image
    x = render_lipstick(x, masks, recipe.tint("lipstick")).image
    x = render_eyeshadow(x, masks, recipe.tint("eyeshadow")).image
    x = render_blush(x, masks, recipe.tint("blush"), geometry=face).image
    warp = render_geometry(x, face, recipe.geometry)
    eyes = EyeAnchors.from_geometry(face)
    transported = warp.warp.transform_points(np.array([eyes.left, eyes.right]))
    assert not np.allclose(transported[0], eyes.left)
    dest = replace(eyes, left=tuple(transported[0]), right=tuple(transported[1]))
    expected = render_glasses(warp.image, dest, recipe.glasses)
    calls = []
    real_remap = cv2.remap

    def observed(array, *args, **kwargs):
        if array.ndim == 3:
            calls.append(1)
        return real_remap(array, *args, **kwargs)

    monkeypatch.setattr(cv2, "remap", observed)
    composer = EffectComposer(image, face, masks)
    result = composer.render(recipe)
    assert len(calls) == result.rgb_resampling_calls == 1
    assert result.output_eyes == dest
    assert result.glasses_fit == expected.fit
    assert np.array_equal(result.image, expected.image)
    assert np.array_equal(result.image[~result.effective_support], image[~result.effective_support])
    metrics = analyze_still(image, result)
    assert metrics.changed_pixel_count == result.changed_pixels.sum()
    assert metrics.outside_support_max == 0


def test_selective_stage_invalidation_and_ownership(analyzed):
    image, face, masks = analyzed
    recipe = full_recipe()
    composer = EffectComposer(image, face, masks)
    result = composer.render(recipe)
    saved = result.image.copy()
    result.image.fill(0)
    result.effective_support.fill(False)
    reprise = composer.render(recipe)
    assert np.array_equal(reprise.image, saved) and reprise.effective_support.any()
    assert reprise.cache_hits == ("final",)
    assert reprise.rgb_resampling_calls == 0

    changed_glasses = replace(recipe, glasses=GlassesSettings(BLACK, opacity=0.4))
    glasses = composer.render(changed_glasses)
    assert glasses.rgb_resampling_calls == 0
    assert {"warped_rgb", "output_anchors"} <= set(glasses.cache_hits)
    assert set(glasses.cache_misses) == {"final", "glasses"}

    changed_lip = replace(changed_glasses, lipstick=TintPresetRef("lipstick.coral"))
    lip = composer.render(changed_lip)
    assert {"skin", "hair_tint", "geometry_map"} <= set(lip.cache_hits)
    assert {"lipstick", "eyeshadow", "blush"} <= set(lip.cache_misses)

    geometry = composer.render(
        replace(changed_lip, geometry=(GeometryParams(GeometricEffect.FACE_SLIM),))
    )
    assert {"skin", "lipstick", "eyeshadow", "blush"} <= set(geometry.cache_hits)
    assert "geometry_map" in geometry.cache_misses and geometry.rgb_resampling_calls == 1

    strength = replace(changed_lip, skin=replace(recipe.skin, intensity=0.24))
    warmed = composer.render(strength)
    assert "skin_decomposition" in warmed.cache_hits and "skin" in warmed.cache_misses
    uncached = composer.render(strength, use_cache=False)
    assert not uncached.cache_hits
    assert np.array_equal(warmed.image, uncached.image)
    assert np.array_equal(warmed.effective_support, uncached.effective_support)


def test_mask_revision_reuses_geometry_not_color(analyzed):
    image, face, masks = analyzed
    recipe = full_recipe()
    composer = EffectComposer(image, face, masks)
    composer.render(recipe)
    zero = np.zeros(masks.image_shape, np.float32)
    override = SegmentationMasks(masks.image_shape, **dict.fromkeys(masks.as_dict(), zero))
    composer.set_masks(override)
    changed = composer.render(recipe)
    assert {"geometry_map", "output_anchors"} <= set(changed.cache_hits)
    assert {"skin_decomposition", "hair_tint", "lipstick"} <= set(changed.cache_misses)
    expected = EffectComposer(image, face, override).render(recipe)
    assert np.array_equal(changed.image, expected.image)


def test_cache_byte_limit_and_release(analyzed):
    image, face, masks = analyzed
    composer = EffectComposer(image, face, masks, cache_budget_bytes=500_000)
    recipe = full_recipe()
    a = composer.render(recipe)
    assert 0 < composer.cache_info.retained_array_bytes <= 500_000
    assert np.array_equal(a.image, composer.render(recipe, use_cache=False).image)
    composer.clear_cache()
    assert composer.cache_info.retained_array_bytes == 0
    assert composer.cache_info.stages == ()


def test_recipe_rejects_incompatible_modes_presets_or_geometry():
    with pytest.raises(TypeError, match="one SkinTextureParams"):
        EffectRecipe(
            skin=(SkinTextureParams(SkinEffect.AGING), SkinTextureParams(SkinEffect.REJUVENATION))
        )
    with pytest.raises(ValueError, match="does not apply"):
        EffectRecipe(lipstick=TintPresetRef("hair.black"))
    with pytest.raises(TypeError, match="ordered tuple"):
        EffectRecipe(geometry=[GeometryParams(GeometricEffect.SMILE)])
