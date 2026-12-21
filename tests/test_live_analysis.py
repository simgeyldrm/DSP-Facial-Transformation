from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from dsp_facial_studio.camera import LiveFrame
from dsp_facial_studio.core.image_io import load_image
from dsp_facial_studio.effects.glasses import GlassesSettings
from dsp_facial_studio.live_analysis import (
    LiveAnalyzer,
    TemporalPolicy,
    project_analysis,
)
from dsp_facial_studio.live_session import LiveRecipe, LiveRenderer
from dsp_facial_studio.vision import (
    ClassicalHaarGeometryProvider,
    ClassicalSegmentationProvider,
    ManualGeometryProvider,
    OnnxFaceLandmarkerProvider,
)
from dsp_facial_studio.vision.model_registry import MODEL_REGISTRY, ensure_model_file

ROOT = Path(__file__).resolve().parents[1]
BOX = (58, 41, 151, 161)
EYES = {"left_eye_center": (99, 95), "right_eye_center": (164, 96)}
RECIPE = LiveRecipe.from_presets(
    "lipstick.coral", intensity=0.7, glasses=GlassesSettings("glasses.black-frame")
)


def textured():
    rng = np.random.default_rng(121)
    gray = cv2.GaussianBlur(rng.normal(0.44, 0.14, (246, 267)).astype(np.float32), (3, 3), 0.6)
    return np.stack((gray + 0.08, gray, gray - 0.02), axis=2).clip(0, 1).astype(np.float32)


def frame(image, sequence=1, *, time_ns=1_000_000_000, generation=1, shape=None):
    owned = image.copy()
    owned.setflags(write=False)
    return LiveFrame(generation, sequence, time_ns, shape or image.shape[:2], owned)


@pytest.fixture
def snapshot():
    image = textured()
    src = frame(image)
    analyzer = LiveAnalyzer(lambda: ManualGeometryProvider(BOX, EYES))
    keyframe = analyzer.analyze(src, True)
    analyzer.close()
    return src, keyframe


@pytest.mark.parametrize(
    "angle,scale,shift", [(0, 1, (0, 0)), (0, 1, (7, -4)), (6, 1, (2, 1)), (0, 1.06, (-2, 2))]
)
def test_temporal_motion_matches_anchor_and_moved_lip_planes(snapshot, angle, scale, shift):
    src, origin = snapshot
    transform = cv2.getRotationMatrix2D((134, 122), angle, scale)
    transform[:, 2] += shift
    h, w = src.rgb.shape[:2]
    moved = cv2.warpAffine(src.rgb, transform, (w, h), borderMode=cv2.BORDER_REFLECT)
    projected = project_analysis(origin, frame(moved, 2, time_ns=1_020_000_000), TemporalPolicy())
    assert projected.valid, projected.reason
    assert projected.tracked_features >= 10 and projected.lips is not None
    expected = np.array(list(EYES.values())) @ transform[:, :2].T + transform[:, 2]
    actual = np.array([projected.eyes.left, projected.eyes.right])
    assert np.max(np.linalg.norm(actual - expected, axis=1)) < 0.7
    expected_mask = cv2.warpAffine(origin.lips[0], transform, (w, h))
    a, b = expected_mask >= 0.35, projected.lips[0] >= 0.35
    assert np.count_nonzero(a & b) / np.count_nonzero(a | b) > 0.88
    current = frame(moved, 2, time_ns=1_020_000_000)
    rgb, support, _, applied = LiveRenderer().render(current, RECIPE, projected)
    assert applied == ("lipstick", "glasses")
    assert np.array_equal(rgb[~support], moved[~support])


@pytest.mark.parametrize(
    "fault",
    [
        "expired",
        "wrong_stream",
        "wrong_size",
        "future_analysis",
        "scene_cut",
        "feature_loss",
        "disappearance",
        "ambiguous_faces",
    ],
)
def test_invalid_analysis_is_unmodified(snapshot, fault):
    src, key = snapshot
    current = frame(src.rgb, 2, time_ns=1_020_000_000)
    if fault == "expired":
        current = replace(current, captured_ns=1_600_000_000)
    elif fault == "wrong_stream":
        current = replace(current, generation=2)
    elif fault == "wrong_size":
        current = replace(current, source_shape=(300, 320))
    elif fault == "future_analysis":
        key = replace(key, sequence=3)
    elif fault == "scene_cut":
        current = replace(current, rgb=np.full_like(src.rgb, 0.95))
    elif fault == "feature_loss":
        key = replace(key, features=key.features[:3])
    elif fault == "disappearance":
        key = replace(key, geometry=None)
    elif fault == "ambiguous_faces":
        key = replace(key, geometry=replace(key.geometry, all_bboxes=(BOX, (63, 47, 145, 152))))
    projected = project_analysis(key, current, TemporalPolicy())
    assert not projected.valid and projected.reason
    rgb, support, warnings, applied = LiveRenderer().render(current, RECIPE, projected)
    assert np.array_equal(rgb, current.rgb) and not support.any() and warnings and not applied


def test_exact_keyframe_inner_mouth_and_noop(snapshot):
    src, analysis = snapshot
    mouth_core = np.zeros(src.rgb.shape[:2], np.float32)
    mouth_core[137:150, 118:148] = 1.0
    lips = np.zeros_like(mouth_core)
    lips[134:156, 111:156] = 0.9
    analysis = replace(analysis, lips=(lips, mouth_core))
    projection = project_analysis(analysis, src, TemporalPolicy())
    assert projection.valid
    lip_only = replace(RECIPE, glasses=None)
    out, support, _, applied = LiveRenderer().render(src, lip_only, projection)
    assert applied == ("lipstick",)
    assert np.array_equal(out[mouth_core >= 0.5], src.rgb[mouth_core >= 0.5])
    assert np.array_equal(out[~support], src.rgb[~support])
    disabled = replace(
        RECIPE,
        lipstick=replace(RECIPE.lipstick, intensity=0),
        glasses=replace(RECIPE.glasses, opacity=0),
    )
    for recipe in (LiveRecipe(), disabled):
        rgb, support, _, _ = LiveRenderer().render(src, recipe, projection)
        assert np.array_equal(rgb, src.rgb) and not support.any()


@pytest.mark.parametrize(
    "motion, limits",
    [
        ({"angle": 5}, {"max_roll_deg": 3}),
        ({"scale": 1.06}, {"max_scale_delta": 0.035}),
        ({"shift": (8, 0)}, {"max_translation_face_fraction": 0.03}),
    ],
)
def test_motion_limits_are_enforced_after_successful_tracking(snapshot, motion, limits):
    src, key = snapshot
    matrix = cv2.getRotationMatrix2D((134, 122), motion.get("angle", 0), motion.get("scale", 1))
    matrix[:, 2] += motion.get("shift", (0, 0))
    h, w = src.rgb.shape[:2]
    pixels = cv2.warpAffine(src.rgb, matrix, (w, h), borderMode=cv2.BORDER_REFLECT)
    result = project_analysis(
        key, frame(pixels, 2, time_ns=1_020_000_000), TemporalPolicy(**limits)
    )
    assert not result.valid and result.tracked_features >= 10
    assert "beyond the reuse limits" in result.reason


def test_largest_face_change_or_new_scene_cannot_reuse_competing_face(snapshot):
    src, key = snapshot
    other = (218, 80, 44, 75)
    key = replace(key, geometry=replace(key.geometry, all_bboxes=(BOX, other)))
    same = frame(src.rgb, 2, time_ns=1_020_000_000)
    assert project_analysis(key, same, TemporalPolicy()).valid
    changed = src.rgb.copy()
    changed[80:155, 218:262, :] = 0.65
    result = project_analysis(key, frame(changed, 3, time_ns=1_030_000_000), TemporalPolicy())
    assert not result.valid
    assert "secondary face" in result.reason or "Scene" in result.reason


@pytest.mark.parametrize("kind", ["haar", "manual", "onnx"])
def test_focused_lips_are_identical_to_full_segmentation_on_bundle(kind):
    rgb = load_image(ROOT / "sample.png", max_dimension=480)
    if kind == "haar":
        provider = ClassicalHaarGeometryProvider()
    elif kind == "manual":
        provider = ManualGeometryProvider((134, 92, 182, 237))
    else:
        pytest.importorskip("onnxruntime", exc_type=ImportError)
        for model in MODEL_REGISTRY:
            try:
                ensure_model_file(model, allow_download=False)
            except FileNotFoundError:
                pytest.skip("Verified local ONNX geometry cache unavailable.")
        provider = OnnxFaceLandmarkerProvider(allow_download=False)
    with provider:
        face = provider.detect(rgb)
    assert face is not None
    segmenter = ClassicalSegmentationProvider()
    lips, mouth = segmenter.segment_lips(rgb, face)
    full = segmenter.segment(rgb, face)
    assert np.array_equal(lips, full.outer_lips)
    assert np.array_equal(mouth, full.inner_mouth_exclusion)


def test_glasses_analysis_does_not_call_lip_segmentation(monkeypatch):
    def unexpected(*args):
        pytest.fail("Glasses-only analysis must skip lip segmentation.")

    monkeypatch.setattr(ClassicalSegmentationProvider, "segment_lips", unexpected)
    analyzer = LiveAnalyzer(lambda: ManualGeometryProvider(BOX, EYES))
    result = analyzer.analyze(frame(textured()), False)
    assert result.geometry and result.lips is None
    analyzer.close()
