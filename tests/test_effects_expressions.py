from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from dsp_facial_studio.core.image_io import load_image
from dsp_facial_studio.effects.expressions import (
    GeometricEffect,
    GeometryParams,
    compile_facial_warps,
    render_geometry,
)
from dsp_facial_studio.vision import ClassicalHaarGeometryProvider, ManualGeometryProvider
from dsp_facial_studio.vision.model_registry import MODEL_REGISTRY, ensure_model_file
from dsp_facial_studio.vision.onnx_provider import OnnxFaceLandmarkerProvider

ROOT = Path(__file__).resolve().parents[1]
FIELD = GeometricEffect


@pytest.fixture
def portrait():
    shape = (171, 193, 3)
    image = np.repeat(
        ((np.indices(shape[:2]).sum(axis=0) % 2).astype(np.float32))[:, :, None], 3, axis=2
    )
    provider = ManualGeometryProvider((28, 18, 126, 139))
    geometry = provider.detect(image)
    assert geometry is not None
    return image, geometry


def test_mouth_preset_direction_and_locality(portrait):
    image, face = portrait
    points = np.array([face.landmarks[key] for key in ("mouth_left", "mouth_right", "nose_tip")])
    smile = render_geometry(image, face, (GeometryParams(FIELD.SMILE, 1),))
    sad = render_geometry(image, face, (GeometryParams(FIELD.SAD, 1),))
    up = smile.warp.transform_points(points) - points
    down = sad.warp.transform_points(points) - points
    assert up[0, 0] < 0 < up[1, 0] and np.all(up[:2, 1] < 0)
    assert down[1, 0] < 0 < down[0, 0] and np.all(down[:2, 1] > 0)
    assert np.array_equal(up[2], [0, 0]) and np.array_equal(down[2], [0, 0])


def test_inactive_recipe_needs_no_geometry(portrait):
    image, _ = portrait
    inactive = (GeometryParams(FIELD.NEUTRAL), GeometryParams(FIELD.SMILE, 0))
    result = render_geometry(image, None, inactive)
    assert np.array_equal(result.image, image) and not result.warp.support.size
    with pytest.raises(ValueError, match="require source geometry"):
        render_geometry(image, None, (GeometryParams(FIELD.SMILE),))


@pytest.mark.parametrize("effect", list(FIELD))
def test_safe_full_strength_and_identity_at_zero(portrait, effect):
    image, face = portrait
    result = render_geometry(image, face, (GeometryParams(effect, 1),))
    if effect == FIELD.NEUTRAL:
        assert np.array_equal(result.image, image)
    else:
        assert result.warp.support.any()
        assert result.warp.jacobian_min.min() >= 0.30
        assert result.warp.jacobian_max.max() <= 2.50
        assert result.warp.displacement.max() / result.recipe.scale <= 0.30
    zero = render_geometry(image, face, (GeometryParams(effect, 0),))
    assert np.array_equal(zero.image, image)


def test_brows_eyes_and_face_shape_targets(portrait):
    image, face = portrait
    eye = np.array(face.landmarks["left_eye_center"])
    eye_width_test = eye + np.array([4, 0])
    points = np.stack([eye, eye_width_test])
    large = render_geometry(image, face, (GeometryParams(FIELD.EYE_ENLARGE, 1),))
    small = render_geometry(image, face, (GeometryParams(FIELD.EYE_REDUCE, 1),))
    assert large.warp.transform_points(points)[1, 0] > eye_width_test[0]
    assert small.warp.transform_points(points)[1, 0] < eye_width_test[0]
    brow = np.array([face.landmarks["left_eyebrow_center"]])
    raised = render_geometry(image, face, (GeometryParams(FIELD.BROW_RAISE, 1),))
    assert raised.warp.transform_points(brow)[0, 1] < brow[0, 1]
    angry = render_geometry(image, face, (GeometryParams(FIELD.ANGRY, 1),))
    left_medial, _, right_medial, _ = angry.recipe.primitives
    pts = np.array([left_medial.center, right_medial.center])
    shifted = angry.warp.transform_points(pts) - pts
    assert shifted[0, 0] > 0 > shifted[1, 0] and np.all(shifted[:, 1] > 0)
    slim = render_geometry(image, face, (GeometryParams(FIELD.FACE_SLIM, 1),))
    pts = np.array([p.center for p in slim.recipe.primitives])
    shifted = slim.warp.transform_points(pts) - pts
    assert shifted[0, 0] > 0 > shifted[1, 0]
    mouth = face.contours["outer_lips"]
    assert np.array_equal(slim.warp.transform_points(mouth), mouth)


def test_missing_and_clipped_anchor_are_not_mirrored(portrait):
    image, face = portrait
    landmarks = face.landmarks.copy()
    del landmarks["right_eye_center"]
    changed = replace(face, landmarks=landmarks, roll_angle_deg=28.0)
    recipe = compile_facial_warps(changed, (GeometryParams(FIELD.EYE_ENLARGE),))
    assert recipe.scale_source == "visible_box"
    assert len(recipe.primitives) == 1 and recipe.skipped == ("right_eye",)
    landmarks["left_eye_center"] = (0, 35)
    clipped = replace(changed, landmarks=landmarks)
    result = render_geometry(image, clipped, (GeometryParams(FIELD.EYE_ENLARGE),))
    assert np.array_equal(image, result.image)
    assert result.recipe.skipped == ("left_eye", "right_eye")
    invalid = replace(
        face, landmarks={**face.landmarks, "right_eye_center": face.landmarks["left_eye_center"]}
    )
    with pytest.raises(ValueError, match="degenerate"):
        compile_facial_warps(invalid, (GeometryParams(FIELD.EYE_ENLARGE),))


def test_roll_and_transported_later_anchor(portrait):
    image, face = portrait
    theta = np.deg2rad(20)
    rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    origin = np.array([93, 85])
    changed = replace(
        face,
        landmarks={k: tuple((p - origin) @ rotation.T + origin) for k, p in face.landmarks.items()},
        contours={k: (p - origin) @ rotation.T + origin for k, p in face.contours.items()},
        roll_angle_deg=20,
    )
    first = (GeometryParams(FIELD.BROW_RAISE, 0.6),)
    a = render_geometry(image, changed, first)
    b = compile_facial_warps(changed, (*first, GeometryParams(FIELD.BROW_RAISE, 0.5)))
    brow = np.array([changed.landmarks["left_eyebrow_center"]])
    assert np.allclose(b.primitives[2].center, a.warp.transform_points(brow)[0])
    vector = np.array(a.recipe.primitives[0].displacement)
    assert abs(np.dot(rotation[:, 0], vector)) < 1e-6
    assert np.dot(rotation[:, 1], vector) < 0


def test_surprise_does_not_assume_visible_oral_content(portrait):
    _, face = portrait
    params = (GeometryParams(FIELD.SURPRISE, 1),)
    assert "visible_mouth_opening" in compile_facial_warps(face, params).skipped
    measured = replace(face, is_estimated=False)
    assert "visible_mouth_opening" not in compile_facial_warps(measured, params).skipped
    inner = measured.contours["inner_lips"].copy()
    inner[:, 1] = inner[:, 1].mean()
    closed = replace(measured, contours={**measured.contours, "inner_lips": inner})
    assert "visible_mouth_opening" in compile_facial_warps(closed, params).skipped


@pytest.mark.parametrize("provider_id", ["haar", "manual", "onnx"])
def test_bundled_provider_compatibility(provider_id):
    image = load_image(ROOT / "sample.png", max_dimension=480)
    if provider_id == "haar":
        provider = ClassicalHaarGeometryProvider()
    elif provider_id == "manual":
        provider = ManualGeometryProvider((134, 92, 182, 237))
    else:
        pytest.importorskip("onnxruntime", exc_type=ImportError)
        for model_id in MODEL_REGISTRY:
            try:
                ensure_model_file(model_id, allow_download=False)
            except FileNotFoundError:
                pytest.skip("Verified offline ONNX cache unavailable.")
        provider = OnnxFaceLandmarkerProvider(allow_download=False)
    with provider:
        face = provider.detect(image)
    assert face is not None
    params = (GeometryParams(FIELD.SMILE), GeometryParams(FIELD.EYE_ENLARGE))
    result = render_geometry(image, face, params)
    assert result.warp.support.any()
    assert np.array_equal(result.image, render_geometry(image, face, params).image)
