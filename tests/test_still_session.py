from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from dsp_facial_studio import still_session
from dsp_facial_studio.core.image_io import load_image
from dsp_facial_studio.effects.age import SkinEffect, SkinTextureParams
from dsp_facial_studio.effects.composition import EffectRecipe, TintPresetRef
from dsp_facial_studio.effects.expressions import GeometricEffect, GeometryParams
from dsp_facial_studio.effects.glasses import GlassesSettings
from dsp_facial_studio.still_session import AnalysisCalls, StillImageSession
from dsp_facial_studio.vision import ManualGeometryProvider
from dsp_facial_studio.vision.contracts import CANONICAL_MASK_NAMES, SegmentationMasks
from dsp_facial_studio.vision.model_registry import MODEL_REGISTRY, ensure_model_file
from dsp_facial_studio.vision.onnx_provider import OptionalProviderUnavailableError

SAMPLE = Path(__file__).resolve().parents[1] / "sample.jpg"
BLACK = "glasses.black-frame"


def write_sample(path, offset=0):
    y, x = np.indices((111, 127))
    image = np.stack(((2 * x + offset) % 255, (x + y) % 255, (2 * y) % 255), axis=-1)
    ok, data = cv2.imencode(".png", image.astype(np.uint8))
    assert ok
    path.write_bytes(data.tobytes())
    return path


def mask_set(shape):
    zero = np.zeros(shape, np.float32)
    one = np.ones(shape, np.float32)
    return SegmentationMasks(
        shape,
        **{
            key: one if key in ("face_oval", "skin", "outer_lips") else zero
            for key in CANONICAL_MASK_NAMES
        },
    )


@pytest.fixture
def fake_analysis(monkeypatch):
    face = ManualGeometryProvider(
        (17, 9, 100, 88),
        {
            "left_eye_center": (38, 42),
            "right_eye_center": (80, 43),
        },
    )
    provider = Mock()
    provider.detect.side_effect = face.detect
    segmenter = Mock()
    segmenter.segment.side_effect = lambda image, geometry: mask_set(image.shape[:2])
    create = Mock(return_value=provider)
    monkeypatch.setattr(still_session, "ClassicalHaarGeometryProvider", create)
    monkeypatch.setattr(still_session, "ClassicalSegmentationProvider", lambda: segmenter)
    return create, provider, segmenter


def test_analysis_is_lazy_and_edits_preserve_original(tmp_path, fake_analysis):
    create, provider, segmenter = fake_analysis
    path = write_sample(tmp_path / "working.png")
    with StillImageSession() as session:
        session.load(path)
        assert not create.called
        original = session.original()
        assert np.array_equal(session.reset().image, original)
        assert session.calls == AnalysisCalls(0, 0)
        glasses = EffectRecipe(glasses=GlassesSettings(BLACK, opacity=0.48))
        first = session.render(glasses)
        assert session.calls == AnalysisCalls(1, 0)
        composed = replace(
            glasses,
            lipstick=TintPresetRef("lipstick.coral"),
            skin=SkinTextureParams(SkinEffect.AGING, 0.25),
        )
        assert first.glasses_fit is not None
        changed = session.render(composed)
        assert session.calls == AnalysisCalls(1, 1)
        assert np.any(changed.image != original)
        for recipe in (
            replace(composed, lipstick=TintPresetRef("lipstick.burgundy")),
            replace(composed, skin=SkinTextureParams(SkinEffect.AGING, 0.58)),
            replace(composed, geometry=(GeometryParams(GeometricEffect.EYE_ENLARGE),)),
            replace(composed, glasses=GlassesSettings(BLACK, opacity=0.67)),
        ):
            session.render(recipe)
            assert session.calls == AnalysisCalls(1, 1)
        origin, result = session.compare()
        assert np.array_equal(origin, original)
        assert not np.array_equal(result.image, original)
        assert session.analyze().outside_support_max == 0
        assert session.reset().rgb_resampling_calls == 0
        assert np.array_equal(session.compare()[1].image, original)
    assert provider.close.call_count == 1
    assert segmenter.segment.call_count == 1
    assert session.cache_info.retained_array_bytes == 0
    with pytest.raises(RuntimeError, match="closed"):
        session.compare()


def test_same_shape_source_replacement_invalidates_analysis_and_cache(tmp_path, fake_analysis):
    a = write_sample(tmp_path / "a.png")
    b = write_sample(tmp_path / "b.png", offset=32)
    recipe = EffectRecipe(lipstick=TintPresetRef("lipstick.coral"))
    with StillImageSession() as session:
        session.load(a)
        first = session.render(recipe)
        session.load(b)
        assert session.selected_recipe == EffectRecipe()
        second = session.render(recipe)
        assert session.calls == AnalysisCalls(2, 2)
        assert not np.array_equal(first.image, second.image)
        assert not second.cache_hits
        assert np.array_equal(second.image, session.render(recipe, use_cache=False).image)


def test_manual_point_updates_and_supplied_masks_needed_only_for_active_stages(
    tmp_path, fake_analysis
):
    create, _, segmenter = fake_analysis
    recipe = EffectRecipe(skin=SkinTextureParams(SkinEffect.REJUVENATION, tone_lift=0.015))
    with StillImageSession() as session:
        session.load(write_sample(tmp_path / "a.png"))
        session.configure_provider(
            "manual", manual_box=(12, 8, 101, 90), manual_points={"left_eye_center": (34, 44)}
        )
        supplied = mask_set((111, 127))
        session.set_masks(replace(supplied, outer_lips=np.zeros_like(supplied.outer_lips)))
        a = session.render(recipe)
        assert session.calls == AnalysisCalls(0, 0)
        assert a.changed_pixels.any()
        glasses = replace(recipe, glasses=GlassesSettings(BLACK, allow_estimated=True))
        before = session.render(glasses)
        assert session.calls == AnalysisCalls(1, 0)
        assert before.glasses_fit is not None
        session.configure_provider(
            "manual", manual_box=(12, 8, 101, 90), manual_points={"left_eye_center": (42, 44)}
        )
        after = session.render(glasses)
        assert session.calls == AnalysisCalls(2, 1)
        assert after.glasses_fit.midpoint != before.glasses_fit.midpoint
        assert not create.called and segmenter.segment.call_count == 1


def test_optional_provider_failure_falls_back_to_haar_or_manual(
    tmp_path, fake_analysis, monkeypatch
):
    _, provider, _ = fake_analysis

    def unavailable(**kwargs):
        assert kwargs["allow_download"] is False
        raise OptionalProviderUnavailableError("offline fixture")

    monkeypatch.setattr(still_session, "OnnxFaceLandmarkerProvider", unavailable)
    path = write_sample(tmp_path / "image.png")
    recipe = EffectRecipe(glasses=GlassesSettings(BLACK, allow_estimated=True))
    with StillImageSession() as classic:
        with pytest.raises(ValueError, match="enabled ONNX"):
            classic.configure_provider("onnx_landmarker")
    with StillImageSession(enable_onnx=True) as session:
        session.load(path)
        session.configure_provider("onnx_landmarker")
        a = session.render(recipe)
        assert a.glasses_fit is not None and "offline fixture" in a.warnings[0]
        assert session.calls == AnalysisCalls(1, 0)
        provider.detect.side_effect = None
        provider.detect.return_value = None
        session.configure_provider("onnx_landmarker", manual_box=(15, 10, 100, 89))
        b = session.render(recipe)
        assert b.glasses_fit is not None
        assert any("classical_haar: no face" in w for w in b.warnings)
        assert session.calls == AnalysisCalls(3, 0)
        session.configure_provider("onnx_landmarker", fallback=False)
        assert session.render(recipe).glasses_fit is None
    assert provider.close.call_count == 1


def test_export_uses_selected_recipe_quantizes_and_refuses_source_overwrite(
    tmp_path, fake_analysis
):
    path = write_sample(tmp_path / "original.png")
    before = path.read_bytes()
    with StillImageSession(max_dimension=90) as session:
        assert session.load(path) == (79, 90)
        target = tmp_path / "render.png"
        with pytest.raises(ValueError, match="reduced"):
            session.export(target)
        with pytest.raises(ValueError, match="source"):
            session.export(path, allow_working_resolution=True)
        recipe = EffectRecipe(lipstick=TintPresetRef("lipstick.coral", 0.35))
        final = session.render(recipe)
        manifest = session.export(target, allow_working_resolution=True)
        decoded = load_image(target)
        expected = np.rint(final.image * 255).astype(np.float32) / np.float32(255)
        assert np.array_equal(decoded, expected)
        assert manifest["native_shape_hw"] == (111, 127)
        assert manifest["export_shape_hw"] == (79, 90)
        assert manifest["recipe"]["resolved_tints"]["lipstick"]["intensity"] == 0.35
        with pytest.raises(FileExistsError):
            session.export(target, allow_working_resolution=True)
        jpeg = tmp_path / "render.jpg"
        session.export(jpeg, allow_working_resolution=True)
        assert load_image(jpeg).shape == final.image.shape
    assert path.read_bytes() == before


@pytest.mark.parametrize("provider", ["classical_haar", "manual", "onnx_landmarker"])
def test_bundled_providers_work_through_session(provider):
    if provider == "onnx_landmarker":
        pytest.importorskip("onnxruntime", exc_type=ImportError)
        for model in MODEL_REGISTRY:
            try:
                ensure_model_file(model, allow_download=False)
            except FileNotFoundError:
                pytest.skip("Verified local model cache unavailable.")
    with StillImageSession(enable_onnx=provider == "onnx_landmarker", max_dimension=480) as session:
        session.load(SAMPLE)
        manual = {"manual_box": (134, 92, 182, 237)} if provider == "manual" else {}
        session.configure_provider(provider, **manual)
        result = session.render(
            EffectRecipe(
                glasses=GlassesSettings(BLACK, allow_estimated=True),
                lipstick=TintPresetRef("lipstick.coral"),
            )
        )
        assert result.glasses_fit is not None
        assert not any("unavailable" in warning for warning in result.warnings)
        assert session.calls == AnalysisCalls(1, 1)
