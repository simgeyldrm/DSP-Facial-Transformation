"""CPU hybrid quality invariants and fallback regressions."""

from dataclasses import replace

import cv2
import numpy as np
import pytest

from dsp_facial_studio.camera import LiveFrame
from dsp_facial_studio.effects.catalog import get_preset
from dsp_facial_studio.effects.color import linear_luminance, srgb_to_linear
from dsp_facial_studio.effects.composition import EffectComposer, EffectRecipe, TintPresetRef
from dsp_facial_studio.effects.contracts import TintParams
from dsp_facial_studio.effects.hair import (
    _compress_hair_chroma,
    _map_hair_base,
    render_multiscale_hair_tint,
    render_natural_hair_tint,
)
from dsp_facial_studio.live_analysis import LiveAnalyzer
from dsp_facial_studio.live_session import _selected_face_changed
from dsp_facial_studio.vision import ClassicalSegmentationProvider, ManualGeometryProvider
from dsp_facial_studio.vision.contracts import SegmentationMasks
from dsp_facial_studio.vision.hair_segmenter import hair_model_input, hair_probability
from dsp_facial_studio.vision.onnx_provider import OptionalProviderUnavailableError
from dsp_facial_studio.vision.selfie_segmentation import (
    HybridHairSegmentationProvider,
    _central_part_protection,
    class_probabilities,
    model_input,
    refine_hair,
)


@pytest.fixture
def portrait():
    image = np.full((128, 113, 3), 0.26, dtype=np.float32)
    image[::2] = 0.19
    geometry = ManualGeometryProvider((39, 39, 43, 65)).detect(image)
    assert geometry is not None
    return image, geometry


def test_logits_shape_normalization_and_rgb_sampling():
    image = np.full((7, 2, 3), (0.0, 0.5, 1.0), dtype=np.float32)
    tensor = model_input(image)
    assert tensor.shape == (1, 256, 256, 3)
    np.testing.assert_allclose(tensor[0, 0, 0], [-1, 0, 1])
    logits = np.full((1, 256, 256, 6), 8000, dtype=np.float32)
    probabilities = class_probabilities(logits)
    np.testing.assert_allclose(probabilities.sum(axis=-1), 1.0)
    with pytest.raises(OptionalProviderUnavailableError):
        class_probabilities(logits[..., :4])


def test_512_still_input_uses_unit_rgb_and_zero_temporal_prior():
    image = np.full((5, 8, 3), (0.25, 0.5, 0.75), dtype=np.float32)
    tensor = hair_model_input(image)
    assert tensor.shape == (1, 512, 512, 4) and tensor.dtype == np.float32
    np.testing.assert_array_equal(tensor[0, 128, 256], [0.25, 0.5, 0.75, 0])
    assert not tensor[..., 3].any()
    logits = np.empty((1, 512, 512, 2), np.float32)
    logits[..., 0], logits[..., 1] = 9.0, 11.0
    np.testing.assert_allclose(hair_probability(logits), 1 / (1 + np.exp(-2)))


def test_512_can_refine_hair_without_overriding_multiclass_protected_skin(portrait):
    image, geometry = portrait
    probs = np.zeros((1, 256, 256, 6), np.float32)
    probs[..., 0] = 1
    probs[:, 10:105, 65:188, 0] = 0.08
    probs[:, 10:105, 65:188, 1] = 0.92
    probs[:, 55:80, 115:140] = (0, 0.09, 0, 0.91, 0, 0)
    detail = np.ones((512, 512), np.float32)
    for guided in (False, True):
        mask = refine_hair(image, probs, geometry.bbox, detail=detail, guided=guided)
        assert mask.protected_skin.any() and mask.protected_background.any()
        assert not mask.alpha[mask.protected_skin | mask.protected_background].any()
        assert mask.alpha.max() > 0.9


def test_fused_coverage_does_not_amplify_a_boundary_probability_perturbation(portrait):
    image, geometry = portrait
    probability = np.full((1, 256, 256, 6), 0.03, np.float32)
    probability[..., 1] = 0.18
    probability[..., 0] = 0.70
    probability[:, 18:77, 71:160, 1] = 0.72
    probability[:, 18:77, 71:160, 0] = 0.16
    detail = np.full((512, 512), 0.7, np.float32)
    first = refine_hair(image, probability, geometry.bbox, detail=detail)
    shifted = probability.copy()
    shifted[..., 1] += 0.0001
    shifted[..., 0] -= 0.0001
    second = refine_hair(image, shifted, geometry.bbox, detail=detail + 0.0001)
    assert first.alpha.max() > 0.65
    assert np.max(abs(first.alpha - second.alpha)) < 0.002


@pytest.mark.parametrize(
    "preset", ["hair.honey-blonde", "hair.copper", "hair.black", "hair.silver"]
)
def test_multiscale_recolor_keeps_protected_source_and_zero_intensity_exact(portrait, preset):
    image, _ = portrait
    zero = np.zeros(image.shape[:2], np.float32)
    hair, skin = zero.copy(), zero.copy()
    hair[7:49, 25:90] = np.linspace(0.05, 1.0, 65, dtype=np.float32)
    skin[32:49, 42:75] = 1
    masks = SegmentationMasks(
        zero.shape,
        face_oval=zero,
        skin=skin,
        outer_lips=zero,
        inner_mouth_exclusion=zero,
        eyes=zero,
        eyelids=zero,
        eyebrows=zero,
        cheeks=zero,
        hair=hair,
    )
    params = TintParams(get_preset(preset).target_rgb, 0.8)
    original = image.copy()
    result = render_multiscale_hair_tint(image, masks, params)
    assert np.isfinite(result.image).all() and result.image.min() >= 0 and result.image.max() <= 1
    support = result.effective_mask > 0
    assert support.any() and not support[skin > 0].any()
    np.testing.assert_array_equal(image, original)
    np.testing.assert_array_equal(result.image[~support], original[~support])
    identity = render_multiscale_hair_tint(image, masks, replace(params, intensity=0))
    np.testing.assert_array_equal(identity.image, original)


def test_agreed_occluding_hair_can_cross_geometric_eye_guards_but_not_mouth(portrait):
    image, _ = portrait
    empty = np.zeros(image.shape[:2], np.float32)
    guarded = empty.copy()
    guarded[15:36, 10:95] = 1
    lips = empty.copy()
    lips[52:64, 10:95] = 1
    agreement = empty.copy()
    agreement[10:70, 10:30] = 1
    agreement[10:70, 40:55] = 0.4
    hair = np.maximum(guarded, lips)
    masks = SegmentationMasks(
        empty.shape,
        face_oval=empty,
        skin=guarded,
        outer_lips=lips,
        inner_mouth_exclusion=lips,
        eyes=guarded,
        eyelids=empty,
        eyebrows=guarded,
        cheeks=empty,
        hair=hair,
        metadata={"hair_skin_override": agreement},
    )
    output = render_multiscale_hair_tint(image, masks, TintParams((0.7, 0.55, 0.35), 0.85))
    assert np.all(output.effective_mask[15:36, 10:30] == np.float32(0.85))
    assert not output.effective_mask[15:36, 30:95].any()
    assert not output.effective_mask[52:64].any()
    np.testing.assert_array_equal(
        output.image[output.effective_mask == 0], image[output.effective_mask == 0]
    )


def test_diffuse_transfer_keeps_fine_periodic_luminance():
    h, w = 120, 128
    strand = (0.04 * np.sin(np.arange(w) * np.pi / 2)).astype(np.float32)
    y = np.broadcast_to(0.37 + strand, (h, w))
    rgb = np.ascontiguousarray(np.stack((y * 1.15, y, y * 0.9), axis=2))
    zero = np.zeros((h, w), np.float32)
    masks = SegmentationMasks(
        zero.shape,
        face_oval=zero,
        skin=zero,
        outer_lips=zero,
        inner_mouth_exclusion=zero,
        eyes=zero,
        eyelids=zero,
        eyebrows=zero,
        cheeks=zero,
        hair=np.ones_like(zero),
    )
    tinted = render_multiscale_hair_tint(rgb, masks, TintParams((0.74, 0.37, 0.19), 0.85)).image

    def energy(image):
        luma = linear_luminance(srgb_to_linear(image))
        return (luma - cv2.GaussianBlur(luma, (0, 0), 1))[28:-28, 28:-28].std()

    assert 0.95 < energy(tinted) / energy(rgb) < 1.05


def test_protected_skin_background_head_connected_strand_and_detached_component():
    image = np.full((256, 256, 3), 0.6, dtype=np.float32)
    probabilities = np.zeros((1, 256, 256, 6), dtype=np.float32)
    probabilities[...] = (0.9, 0.1, 0, 0, 0, 0)
    probabilities[0, 40:103, 80:130] = (0.06, 0.9, 0.04, 0, 0, 0)
    probabilities[0, 103:145, 93] = (0.39, 0.46, 0.15, 0, 0, 0)
    probabilities[0, 60:80, 95:113] = (0, 0.3, 0.46, 0.24, 0, 0)
    probabilities[0, 75:86, 116:121] = (0.65, 0.35, 0, 0, 0, 0)
    probabilities[0, 40:50, 189:199] = (0.05, 0.95, 0, 0, 0, 0)
    image[40:103, 80:130] = 0.14
    image[103:145, 93] = 0.11
    coverage = refine_hair(image, probabilities, (75, 87, 65, 99))
    assert coverage.alpha.dtype == np.float32
    assert np.all(coverage.alpha[coverage.protected_skin] == 0)
    assert np.all(coverage.alpha[coverage.protected_background] == 0)
    assert coverage.protected_skin[70, 100]
    assert coverage.protected_background[79, 118]
    assert 0 < coverage.alpha[125, 93] < 1
    assert coverage.alpha[43, 196] == 0
    assert coverage.alpha[47, 104] == 1


def test_adaptive_part_is_continuous_at_internal_search_limits():
    rgb = np.full((260, 260, 3), 0.12, np.float32)
    skin = np.full((260, 260), 0.05, np.float32)
    skin[144:160] = 0.88
    # Bright vertical ridges touching the left or right edge of the ROI.
    # Join the ridges so a single connected component spans the ROI.
    for x in (108, 148, 130):
        rgb[66:146, x : x + 4] = (0.54, 0.5, 0.47)
    for row in range(80, 102):
        dx = row - 80
        for x in (108 + dx, 148 - dx):
            rgb[row, x : x + 4] = (0.54, 0.5, 0.47)
    mask = _central_part_protection(rgb, rgb.mean(-1), skin, (30, 150, 200, 200), adaptive=True)
    assert mask[120, 130] > 0.9
    assert not mask[:, 108].any() and not mask[:, 151].any()
    assert not mask[66].any()
    assert not mask[:, 0].any()


def test_part_guard_follows_attached_warm_ridge_and_leaves_adjacent_hair():
    rgb = np.full((140, 140, 3), 0.18, np.float32)
    skin = np.full((140, 140), 0.03, np.float32)
    rgb[30:59, 70:72] = (0.47, 0.43, 0.40)
    rgb[30:43, 76:78] = (0.46, 0.43, 0.40)
    rgb[34:58, 64:66] = (0.43, 0.43, 0.43)
    skin[59:70, 67:75] = 0.88
    guard = _central_part_protection(rgb, rgb.mean(-1), skin, (30, 61, 80, 75))
    assert guard[44, 70] == 1
    assert guard[36, 77] == 0  # A disconnected bright strand.
    assert guard[44, 64] == 0  # A neutral highlight.
    assert guard[44, 68] == 0
    assert not _central_part_protection(rgb, rgb.mean(-1), skin * 0.1, (30, 61, 80, 75)).any()


@pytest.mark.parametrize("target", [0.01, 0.11, 0.37, 0.55])
def test_preset_tone_curve_keeps_endpoints_and_tonal_order(target):
    base = np.linspace(0, 1, 129)
    weights = np.where((base > 0.04) & (base < 0.18), 1.0, 0.0)
    curve = _map_hair_base(base, weights, target)
    np.testing.assert_allclose(curve[[0, -1]], [0, 1])
    assert np.all(np.diff(curve) > 0)
    assert (curve[12] < base[12]) == (target < np.average(base, weights=weights))


@pytest.mark.parametrize(
    ("preset", "lighter"),
    [
        ("hair.honey-blonde", True),
        ("hair.copper", True),
        ("hair.black", False),
        ("hair.silver", True),
    ],
)
def test_four_presets_keep_uncovered_pixels_exact(portrait, preset, lighter):
    image, geometry = portrait
    baseline = ClassicalSegmentationProvider().segment(image, geometry)
    hair = np.zeros(image.shape[:2], np.float32)
    hair[1:34, 19:89] = 1
    masks = replace(baseline, hair=hair)
    result = render_natural_hair_tint(image, masks, get_preset(preset).parameters(1.0))
    active = result.effective_mask >= 0.99
    output_luma = linear_luminance(srgb_to_linear(result.image[active]))
    input_luma = linear_luminance(srgb_to_linear(image[active]))
    assert (output_luma.mean() > input_luma.mean()) == lighter
    assert np.all(result.image >= 0) and np.all(result.image <= 1)
    outside = result.effective_mask == 0
    np.testing.assert_array_equal(result.image[outside], image[outside])


def test_hybrid_fallback_for_missing_and_corrupt_local_weights(portrait, tmp_path):
    image, geometry = portrait
    provider = HybridHairSegmentationProvider(tmp_path)
    baseline = ClassicalSegmentationProvider().segment(image, geometry)
    for present in (False, True):
        if present:
            (tmp_path / "selfie_multiclass_256x256.onnx").write_bytes(b"damaged")
            provider = HybridHairSegmentationProvider(tmp_path)
        result = provider.segment(image, geometry)
        assert "Using classical" in result.metadata["segmentation_fallback"]
        for name, plane in result.as_dict().items():
            np.testing.assert_array_equal(plane, baseline.as_dict()[name])


def test_hybrid_replaces_only_hair_and_reuses_one_model(portrait, monkeypatch):
    from dsp_facial_studio.vision import selfie_segmentation

    created = []

    class Model:
        def __init__(self, path):
            created.append(path)

        def logits(self, image):
            logits = np.zeros((1, 256, 256, 6), np.float32)
            logits[..., 0] = 7
            logits[:, 25:89, 90:180, 1] = 15
            return logits

    image, geometry = portrait
    baseline = ClassicalSegmentationProvider().segment(image, geometry)
    monkeypatch.setattr(selfie_segmentation, "SelfieMulticlass", Model)
    provider = HybridHairSegmentationProvider()
    for _ in range(2):
        result = provider.segment(image, geometry)
        assert result.metadata["provider_name"] == provider.name
        assert result.hair.max() > 0.9
        for name, plane in result.as_dict().items():
            if name != "hair":
                np.testing.assert_array_equal(plane, baseline.as_dict()[name])
    assert created == [None]


def test_natural_hair_identity_support_and_texture(portrait):
    image, geometry = portrait
    baseline = ClassicalSegmentationProvider().segment(image, geometry)
    weight = np.zeros(image.shape[:2], dtype=np.float32)
    weight[1:46, 15:94] = 1
    skin = np.zeros_like(weight)
    skin[7:10, 53:56] = 1
    masks = replace(baseline, hair=weight, skin=skin)
    params = get_preset("hair.honey-blonde").parameters(1.0)
    before = image.copy()
    off = render_natural_hair_tint(image, masks, replace(params, intensity=0.0))
    np.testing.assert_array_equal(off.image, image)
    assert not off.effective_mask.any()
    on = render_natural_hair_tint(image, masks, params)
    assert on.image.dtype == np.float32
    assert np.isfinite(on.image).all() and 0 <= on.image.min() <= on.image.max() <= 1
    outside = on.effective_mask == 0
    assert outside[skin > 0].all()
    np.testing.assert_array_equal(on.image[outside], image[outside])
    np.testing.assert_array_equal(image, before)
    # Measure texture where the Gaussian footprint stays in the hair interior.
    y_before = linear_luminance(srgb_to_linear(image[18:28, 37]))
    y_after = linear_luminance(srgb_to_linear(on.image[18:28, 37]))
    assert y_after.mean() > y_before.mean()
    assert np.ptp(y_after) == pytest.approx(np.ptp(y_before), abs=1e-4)

    recipe = EffectRecipe(hair_tint=TintPresetRef("hair.honey-blonde", 1.0))
    composer = EffectComposer(image, geometry, masks, natural_hair=True)
    np.testing.assert_array_equal(composer.render(recipe, use_cache=False).image, on.image)
    np.testing.assert_array_equal(composer.render(recipe).image, on.image)


def test_gamut_knee_preserves_luminance():
    y = np.array([0.0, 0.2, 0.8, 1.0])
    chroma = np.broadcast_to((0.7152, -0.2126, 0.0), (len(y), 3))
    output, compressed = _compress_hair_chroma(y, chroma, np.ones_like(y))
    assert compressed >= 2
    assert np.all((output >= 0) & (output <= 1))
    np.testing.assert_allclose(linear_luminance(output), y, atol=1e-12)


@pytest.mark.parametrize("fail_during_detection", [False, True])
def test_live_fallback_is_persistent_and_does_not_retry_ml(portrait, fail_during_detection):
    image, geometry = portrait
    calls = []

    class OptionalModel:
        def detect(self, rgb):
            raise OptionalProviderUnavailableError("offline")

        def close(self):
            calls.append("ml closed")

    def make_primary():
        calls.append("ml created")
        if not fail_during_detection:
            raise OptionalProviderUnavailableError("offline")
        return OptionalModel()

    def make_fallback():
        calls.append("classical created")
        return ManualGeometryProvider(geometry.bbox)

    analyzer = LiveAnalyzer(make_primary, fallback_factory=make_fallback)
    for seq in (1, 2):
        key = analyzer.analyze(LiveFrame(1, seq, 100 * seq, image.shape[:2], image), False)
        assert key.geometry is not None and key.geometry.provider_name == "manual"
        assert "Using Haar" in key.geometry_warning
        assert key.lip_warning is None
    analyzer.close()
    expected = ["ml created", "ml closed"] if fail_during_detection else ["ml created"]
    assert calls == [*expected, "classical created"]


def test_live_empty_detection_does_not_fall_back(portrait):
    image, _ = portrait
    analyzer = LiveAnalyzer(ManualGeometryProvider, fallback_factory=pytest.fail)
    try:
        result = analyzer.analyze(LiveFrame(1, 1, 100, image.shape[:2], image), False)
        assert result.geometry is None and result.geometry_warning is None
    finally:
        analyzer.close()


def test_provider_transition_retires_previous_live_analysis(portrait):
    image, geometry = portrait
    analyzer = LiveAnalyzer(lambda: ManualGeometryProvider(geometry.bbox))
    try:
        key = analyzer.analyze(LiveFrame(1, 1, 100, image.shape[:2], image), False)
        previous = replace(key, geometry=replace(geometry, provider_name="onnx_landmarker"))
        assert _selected_face_changed(previous, key)
        assert not _selected_face_changed(key, replace(key, sequence=2))
    finally:
        analyzer.close()
