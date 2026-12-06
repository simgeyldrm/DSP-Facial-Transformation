from dataclasses import replace

import numpy as np
import pytest

from dsp_facial_studio.effects.catalog import GLASSES_PRESETS, validate_glasses_catalog
from dsp_facial_studio.effects.color import srgb_to_linear
from dsp_facial_studio.effects.glasses import EyeAnchors, GlassesSettings, render_glasses

BLACK = "glasses.black-frame"
MANUAL = ("manual", "manual")


@pytest.mark.parametrize(
    "points, expected",
    [
        (((30, 50), (90, 50)), (60, 0)),
        (((25, 30), (73, 66)), (60, 36.86989764584402)),
        (((6, 12), (10, 15)), (5, 36.86989764584402)),
    ],
)
def test_similarity_fit(points, expected):
    anchors = EyeAnchors(*points, MANUAL, 1)
    image = np.full((100, 129, 3), 0.6, dtype=np.float32)
    result = render_glasses(image, anchors, GlassesSettings(BLACK, opacity=1))
    assert result.fit is not None
    assert result.fit.midpoint == tuple(np.mean(np.array(points), axis=0))
    assert result.fit.roll_deg == pytest.approx(expected[1])
    assert result.fit.scale_px == pytest.approx(expected[0])
    scaled = render_glasses(image, anchors, GlassesSettings(BLACK, scale=1.15))
    assert scaled.fit.scale_px == pytest.approx(expected[0] * 1.15)
    assert scaled.fit.midpoint == result.fit.midpoint
    for x, y in points:
        assert 0.14 < result.alpha[y, x] < 0.4
    assert np.array_equal(result.image[result.alpha == 0], image[result.alpha == 0])


@pytest.mark.parametrize("background", [0.25, 0.85])
def test_unassociated_background_blended_with_sampled_premultiplied_material(background):
    image = np.full((90, 125, 3), background, dtype=np.float32)
    image.setflags(write=False)
    anchors = EyeAnchors((33, 44), (90, 45), MANUAL, 0.2)
    pre = image.copy()
    result = render_glasses(image, anchors, GlassesSettings(BLACK, opacity=1))
    preset = GLASSES_PRESETS[0]
    alpha = result.alpha[44, 33]
    assert alpha == pytest.approx(preset.lens_opacity)
    before = srgb_to_linear(image[44, 33])
    lens = srgb_to_linear(preset.lens_rgb)
    assert np.allclose(
        srgb_to_linear(result.image[44, 33]), before * (1 - alpha) + lens * alpha, atol=1e-7
    )
    # On exterior frame edges the only nonzero samples are rim material.
    y, x = np.indices(result.alpha.shape)
    radius = np.hypot(x - 33, y - 44)
    edge = (radius > 24) & (result.alpha < 1) & (result.alpha > 0) & (x < 33)
    assert edge.any()
    weights = result.alpha[edge, None]
    expected = (
        srgb_to_linear(image[edge]) * (1 - weights) + srgb_to_linear(preset.frame_rgb) * weights
    )
    assert np.allclose(srgb_to_linear(result.image[edge]), expected, atol=1e-7)
    assert np.array_equal(image, pre)


def test_boundary_clip_matches_crop_interior():
    big = np.full((105, 165, 3), 0.44, dtype=np.float32)
    small = big[16:76, 23:118]
    anchors = EyeAnchors((8, 12), (78, 27), MANUAL, 0.65)
    shifted = EyeAnchors((31, 28), (101, 43), MANUAL, 0.65)
    settings = GlassesSettings("glasses.gold-frame")
    a = render_glasses(small, anchors, settings)
    b = render_glasses(big, shifted, settings)
    assert a.alpha[:, 0].any()
    assert np.array_equal(a.alpha, b.alpha[16:76, 23:118])
    assert np.array_equal(a.image, b.image[16:76, 23:118])


@pytest.mark.parametrize(
    "anchors",
    [
        None,
        EyeAnchors((15, 15), (15, 15), MANUAL, 1),
        EyeAnchors((0, 15), (25, 15), MANUAL, 1),
        EyeAnchors((25, 15), (15, 15), MANUAL, 1),
        EyeAnchors((float("nan"), 15), (25, 15), MANUAL, 1),
        EyeAnchors((15, 15), (25, 15), ("estimated", "estimated"), 0.65),
        EyeAnchors((15, 15), (25, 15), ("detected", "detected"), 0.2),
    ],
)
def test_invalid_or_unreliable_anchors_suppress_overlay(anchors):
    image = np.full((37, 50, 3), 0.4, np.float32)
    result = render_glasses(image, anchors, GlassesSettings(BLACK))
    assert np.array_equal(result.image, image)
    assert not result.alpha.any()
    assert result.warning and result.fit is None


def test_estimated_opt_in_and_zero_opacity():
    image = np.full((56, 74, 3), 0.4, np.float32)
    anchors = EyeAnchors((15, 25), (47, 27), ("estimated", "manual"), 0.65)
    result = render_glasses(image, anchors, GlassesSettings(BLACK, allow_estimated=True))
    assert result.fit.provenance == ("estimated", "manual")
    assert "estimated" in result.warning
    off = render_glasses(image, None, GlassesSettings(BLACK, opacity=0))
    assert np.array_equal(off.image, image) and off.warning is None and not off.alpha.any()


def test_catalog_rejects_duplicate_malformed_geometry_and_invalid_settings():
    preset = GLASSES_PRESETS[0]
    with pytest.raises(ValueError, match="Duplicate"):
        validate_glasses_catalog((preset, preset))
    with pytest.raises(ValueError, match="bridge"):
        replace(preset, lens_radii=(0.55, 0.4))
    with pytest.raises(ValueError, match="ordered"):
        replace(preset, reference_eyes=((0.5, 0), (-0.5, 0)))
    with pytest.raises(ValueError, match="scale"):
        GlassesSettings(BLACK, scale=2.0)
    with pytest.raises(ValueError, match="opacity"):
        GlassesSettings(BLACK, opacity=float("nan"))
    with pytest.raises(KeyError):
        GlassesSettings("glasses.unknown")
