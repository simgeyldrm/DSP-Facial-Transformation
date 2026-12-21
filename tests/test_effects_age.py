from pathlib import Path

import numpy as np
import pytest

from dsp_facial_studio.core.image_io import load_image
from dsp_facial_studio.core.spatial_dsp import gaussian_kernel_1d
from dsp_facial_studio.effects import age
from dsp_facial_studio.effects.age import (
    SKIN_EXCLUSIONS,
    SkinEffect,
    SkinScales,
    SkinTextureParams,
    apply_skin_texture,
    decompose_luminance,
    prepare_skin_texture,
    render_skin_texture,
)
from dsp_facial_studio.effects.color import linear_luminance, linear_to_srgb, srgb_to_linear
from dsp_facial_studio.vision import (
    ClassicalHaarGeometryProvider,
    ClassicalSegmentationProvider,
    ManualGeometryProvider,
    OnnxFaceLandmarkerProvider,
)
from dsp_facial_studio.vision.contracts import CANONICAL_MASK_NAMES, SegmentationMasks
from dsp_facial_studio.vision.model_registry import MODEL_REGISTRY, ensure_model_file

SCALES = SkinScales(1.0, 3.0)
SAMPLE = Path(__file__).resolve().parents[1] / "sample.png"


def mask_set(shape, **edits):
    zero = np.zeros(shape, np.float32)
    full = np.ones(shape, np.float32)
    values = dict.fromkeys(CANONICAL_MASK_NAMES, zero)
    values.update(skin=full, face_oval=full)
    return SegmentationMasks(shape, **(values | edits))


def encoded_gray(y):
    return np.repeat(linear_to_srgb(y).astype(np.float32)[..., None], 3, axis=2)


def decoded_y(image):
    return linear_luminance(srgb_to_linear(image))


def test_decomposition_reconstruction_and_constant_with_partial_coverage():
    rng = np.random.default_rng(27)
    y = rng.uniform(0.05, 0.9, (31, 63))
    weight = rng.uniform(0, 1, y.shape)
    weight[3:10, 7:19] = 0.0
    bands = decompose_luminance(y, weight, SCALES)
    error = bands.base + bands.medium + bands.fine - y
    assert np.max(abs(error)) <= 3e-16
    constant = decompose_luminance(np.full(y.shape, 0.28), weight, SCALES)
    assert np.max(abs(constant.fine)) < 1e-14
    assert np.max(abs(constant.medium)) < 1e-14


def test_zero_and_empty_skip_filter_and_keep_exact_pixels(monkeypatch):
    image = encoded_gray(np.linspace(0, 1, 165).reshape(11, 15))
    masks = mask_set(image.shape[:2])
    empty = mask_set(image.shape[:2], skin=np.zeros(image.shape[:2], np.float32))

    def forbidden(*args, **kwargs):
        pytest.fail("Identity must skip decomposition")

    monkeypatch.setattr(age, "decompose_luminance", forbidden)
    for effect in SkinEffect:
        untouched = render_skin_texture(image, masks, SkinTextureParams(effect, 0))
        inactive = render_skin_texture(image, empty, SkinTextureParams(effect, 1))
        for result in (untouched, inactive):
            assert np.array_equal(result.image, image)
            assert not np.shares_memory(result.image, image)
            assert result.limits.active_pixels == 0


@pytest.mark.parametrize("name", (*SKIN_EXCLUSIONS, "face_oval"))
def test_marked_pixels_are_exact_and_do_not_contaminate_neighbor_filters(name):
    shape = (41, 63)
    _, x = np.indices(shape)
    region = (slice(17, 25), slice(27, 33))
    original = encoded_gray(0.35 + 0.015 * np.cos(x))
    variant = original.copy()
    variant[region] = (0.9, 0.02, 0.35)
    layer = np.ones(shape, np.float32) if name == "face_oval" else np.zeros(shape, np.float32)
    layer[region] = 0.0 if name == "face_oval" else 0.5
    masks = mask_set(shape, **{name: layer})
    prepared = prepare_skin_texture(original, masks, scales=SCALES)
    assert prepared.protected[region].all()
    outside = ~prepared.protected
    for effect in SkinEffect:
        params = SkinTextureParams(effect, 1)
        a = apply_skin_texture(prepared, params).image
        b = render_skin_texture(variant, masks, params, scales=SCALES).image
        assert np.array_equal(a[region], original[region])
        assert np.array_equal(b[region], variant[region])
        assert np.array_equal(a[outside], b[outside])
        assert not np.array_equal(a[outside], original[outside])


def test_soft_mask_controls_strength_and_preserves_zero_support():
    shape = (37, 65)
    y, x = np.indices(shape)
    source = encoded_gray(0.35 + 0.017 * np.cos(x) + 0.01 * np.cos(y / 2))
    weights = np.where(x < 51, 1, 0).astype(np.float32)
    params = SkinTextureParams(SkinEffect.AGING, 0.8)
    a = render_skin_texture(source, mask_set(shape, skin=weights), params, scales=SCALES)
    b = render_skin_texture(source, mask_set(shape, skin=weights * 0.5), params, scales=SCALES)
    origin = decoded_y(source)
    assert np.allclose(decoded_y(b.image) - origin, (decoded_y(a.image) - origin) / 2, atol=8e-8)
    assert np.array_equal(a.image[x >= 51], source[x >= 51])
    assert np.max(abs(a.image - source)) > 0.0001


def kernel_response(sigma, frequency):
    kernel = gaussian_kernel_1d(sigma)
    n = np.arange(len(kernel)) - len(kernel) // 2
    return kernel @ np.cos(2 * np.pi * frequency * n)


@pytest.mark.parametrize("frequency", [0.0234375, 0.09375, 0.28125])
@pytest.mark.parametrize("effect", list(SkinEffect))
def test_measured_sinusoidal_band_response_matches_kernel(frequency, effect):
    shape = (35, 280)
    x = np.arange(shape[1])
    wave = np.cos(2 * np.pi * frequency * x)
    src = encoded_gray(np.broadcast_to(0.32 + 0.012 * wave, shape))
    amount = 0.82
    params = SkinTextureParams(effect, amount)
    result = render_skin_texture(src, mask_set(shape), params, scales=SCALES)
    expected_fine = 1 - kernel_response(1.0, frequency)
    expected_medium = kernel_response(1.0, frequency) - kernel_response(3.0, frequency)
    expected = 1 + amount * (
        (params.fine_gain - 1) * expected_fine + (params.medium_gain - 1) * expected_medium
    )
    # Select a reflected-boundary-free interval of full periods.
    central = slice(12, 268)
    reference = wave[central]
    # Remove DC by fitting a constant and the sinusoid jointly.
    fit = np.column_stack((np.ones(reference.size), reference))
    before = np.linalg.lstsq(fit, decoded_y(src)[17, central], rcond=None)[0][1]
    after = np.linalg.lstsq(fit, decoded_y(result.image)[17, central], rcond=None)[0][1]
    assert after / before == pytest.approx(expected, abs=2e-5)
    assert (after > before) == (effect == SkinEffect.AGING)


def test_centered_impulse_matches_two_dimensional_kernel():
    y = np.zeros((55, 63))
    y[27, 31] = 1
    bands = decompose_luminance(y, np.ones_like(y), SCALES)
    broad = gaussian_kernel_1d(3.0)
    narrow = gaussian_kernel_1d(1.0)
    assert np.max(abs(bands.base[18:37, 22:41] - np.outer(broad, broad))) < 2e-16
    assert np.max(abs((y - bands.fine)[24:31, 28:35] - np.outer(narrow, narrow))) < 2e-16
    assert bands.edge_weight[27, 31] == 0.0


@pytest.mark.parametrize("effect", list(SkinEffect))
def test_strong_step_has_no_halo_at_maximum_intensity(effect):
    y = np.full((39, 71), 0.18)
    y[:, 35:] = 0.75
    image = encoded_gray(y)
    result = render_skin_texture(
        image, mask_set(y.shape), SkinTextureParams(effect, 1), scales=SCALES
    )
    assert np.array_equal(result.image, image)


def test_controlled_noise_enhancement_is_bounded_and_smoothing_keeps_detail():
    rng = np.random.default_rng(19)
    y = 0.37 + rng.normal(0, 0.008, (41, 77))
    image = encoded_gray(y)
    measures = {}
    for effect, gains in ((SkinEffect.AGING, (1.7, 1.4)), (SkinEffect.REJUVENATION, (0.35, 0.65))):
        params = SkinTextureParams(effect, 1, *gains)
        output = render_skin_texture(image, mask_set(y.shape), params, scales=SCALES).image
        measures[effect] = decoded_y(output).std() / decoded_y(image).std()
    assert 1 < measures[SkinEffect.AGING] <= 1.70
    assert 0.35 < measures[SkinEffect.REJUVENATION] < 1


def test_independent_gains_keep_other_band_at_unity():
    y, x = np.indices((38, 55))
    image = encoded_gray(0.4 + 0.012 * np.cos(x * 1.5) + 0.007 * np.cos(y * 0.35))
    prepared = prepare_skin_texture(image, mask_set(x.shape), scales=SCALES)
    assert prepared.roi is not None
    for gains, band in (((1.6, 1.0), prepared.bands.fine), ((1.0, 1.3), prepared.bands.medium)):
        out = apply_skin_texture(prepared, SkinTextureParams(SkinEffect.AGING, 1, *gains))
        expected = (max(gains) - 1) * band
        assert np.allclose(decoded_y(out.image) - decoded_y(image), expected, atol=8e-8)


def test_tone_lift_is_separate_bounded_and_preserves_chroma():
    linear = np.broadcast_to([0.22, 0.37, 0.49], (13, 25, 3))
    image = linear_to_srgb(linear).astype(np.float32)
    params = SkinTextureParams(SkinEffect.REJUVENATION, 1, 1, 1, tone_lift=0.025)
    out = render_skin_texture(image, mask_set(image.shape[:2]), params)
    a, b = srgb_to_linear(image), srgb_to_linear(out.image)
    y = linear_luminance(a)
    assert np.allclose(linear_luminance(b) - y, 0.10 * y * (1 - y), atol=1e-7)
    assert np.max(abs((b - linear_luminance(b)[..., None]) - (a - y[..., None]))) < 1e-7


def test_gamut_limiting_reports_attenuation_without_chroma_loss():
    x = np.arange(43)[None, :]
    linear = np.empty((23, 43, 3))
    linear[..., 0] = 1
    linear[..., 1] = 0.37 + 0.05 * np.cos(x)
    linear[..., 2] = 0
    image = linear_to_srgb(linear).astype(np.float32)
    result = render_skin_texture(
        image, mask_set(image.shape[:2]), SkinTextureParams(SkinEffect.AGING, 1), scales=SCALES
    )
    assert result.limits.range_limited_percent > 0
    assert result.limits.chroma_headroom_limited_pixels == result.limits.range_limited_pixels
    assert result.limits.minimum_range_retention == 0
    assert np.array_equal(result.image, image)


@pytest.mark.parametrize("shape", [(1, 7), (9, 1), (5, 8), (32, 19)])
def test_non_square_and_border_touching_are_finite_deterministic_and_owned(shape):
    rng = np.random.default_rng(44)
    image = np.ascontiguousarray(rng.uniform(0.30, 0.45, (*shape, 3)), dtype=np.float32)
    before = image.copy()
    image.setflags(write=False)
    masks = mask_set(shape)
    for name in CANONICAL_MASK_NAMES:
        getattr(masks, name).setflags(write=False)
    prepared = prepare_skin_texture(image, masks)
    for effect in SkinEffect:
        params = SkinTextureParams(effect, 1)
        a = apply_skin_texture(prepared, params).image
        b = render_skin_texture(image, masks, params).image
        assert a.shape == image.shape and a.dtype == np.float32
        assert np.all(np.isfinite(a)) and 0 <= a.min() <= a.max() <= 1
        assert np.array_equal(a, b)
        assert np.array_equal(image, before)


def test_roi_border_matches_full_canvas_reference():
    y, x = np.indices((48, 71))
    image = encoded_gray(0.35 + 0.01 * np.cos(0.9 * x + 0.3 * y))
    weights = np.zeros(x.shape, dtype=np.float32)
    weights[:14, 20:37] = 1.0
    prepared = prepare_skin_texture(image, mask_set(x.shape, skin=weights), scales=SCALES)
    direct = decompose_luminance(decoded_y(image), weights, SCALES)
    active = weights[prepared.roi] > 0
    for name in ("base", "fine", "medium", "edge_weight"):
        assert np.array_equal(
            getattr(prepared.bands, name)[active], getattr(direct, name)[prepared.roi][active]
        )


def test_prepared_recipe_owns_input_and_reuses_unchanged_bands():
    shape = (31, 47)
    _, x = np.indices(shape)
    image = encoded_gray(0.38 + 0.015 * np.cos(x))
    masks = mask_set(shape)
    snapshot = image.copy()
    prepared = prepare_skin_texture(image, masks, scales=SCALES)
    image.fill(0)
    masks.skin.fill(0)
    for params in (
        SkinTextureParams(SkinEffect.AGING, 0.15),
        SkinTextureParams(SkinEffect.REJUVENATION, 0.85, 0.65, 0.75),
    ):
        refreshed = render_skin_texture(snapshot, mask_set(shape), params, scales=SCALES)
        assert np.array_equal(apply_skin_texture(prepared, params).image, refreshed.image)
    assert not prepared.bands.fine.flags.writeable
    assert not prepared.source.flags.writeable


def test_dynamic_range_limit_reports_black_floor():
    y = np.full((31, 43), 0.03)
    y[15, 21] = 0.0
    image = encoded_gray(y)
    result = render_skin_texture(
        image, mask_set(y.shape), SkinTextureParams(SkinEffect.AGING, 1), scales=SCALES
    )
    assert result.limits.luminance_limited_pixels == 1
    assert result.limits.range_limited_pixels == 1
    assert result.limits.minimum_range_retention == 0
    assert np.array_equal(result.image[15, 21], image[15, 21])


@pytest.mark.parametrize("values", [(0, 1), (4, 4), (5, 4), (1, 8.1), (float("nan"), 2)])
def test_invalid_scales(values):
    with pytest.raises(ValueError):
        SkinScales(*values)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"intensity": -1},
        {"intensity": float("inf")},
        {"fine_gain": 1.8},
        {"medium_gain": 1.5},
        {"tone_lift": 0.01},
        {"effect": "invalid"},
    ],
)
def test_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        SkinTextureParams(**({"effect": SkinEffect.AGING} | kwargs))


@pytest.mark.parametrize("provider_id", ["haar", "manual", "onnx"])
def test_bundled_provider_compatibility(provider_id):
    image = load_image(SAMPLE, max_dimension=480)
    if provider_id == "haar":
        provider = ClassicalHaarGeometryProvider()
    elif provider_id == "manual":
        provider = ManualGeometryProvider((134, 92, 182, 237))
    else:
        pytest.importorskip("onnxruntime", exc_type=ImportError)
        for key in MODEL_REGISTRY:
            try:
                ensure_model_file(key, allow_download=False)
            except FileNotFoundError:
                pytest.skip("Verified offline ONNX cache unavailable.")
        provider = OnnxFaceLandmarkerProvider(allow_download=False)
    with provider:
        face = provider.detect(image)
    assert face is not None
    masks = ClassicalSegmentationProvider().segment(image, face)
    prepared = prepare_skin_texture(image, masks)
    for effect in SkinEffect:
        out = apply_skin_texture(prepared, SkinTextureParams(effect, 1)).image
        assert np.array_equal(out[prepared.protected], image[prepared.protected])
        assert np.any(out != image)
