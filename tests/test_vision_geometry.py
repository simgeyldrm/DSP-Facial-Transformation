"""Deterministic tests for facial geometry contracts, providers, and model integrity."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from dsp_facial_studio.core.image_io import load_image
from dsp_facial_studio.vision import onnx_provider as onnx_module
from dsp_facial_studio.vision.classical import (
    ClassicalHaarGeometryProvider,
    ManualGeometryProvider,
    build_anatomical_geometry,
    select_primary_bbox,
)
from dsp_facial_studio.vision.contracts import (
    CANONICAL_LANDMARK_NAMES,
    FaceGeometry,
    clip_bbox_to_image,
)
from dsp_facial_studio.vision.model_registry import (
    MODEL_REGISTRY,
    ModelIntegrityError,
    ensure_model_file,
    verify_model_file,
)
from dsp_facial_studio.vision.onnx_provider import (
    OnnxFaceLandmarkerProvider,
    OptionalProviderUnavailableError,
    is_onnx_available,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PATH = REPO_ROOT / "sample.png"


def test_bbox_clipping_and_edge_of_image_face() -> None:
    clipped = clip_bbox_to_image((-20.0, -10.0, 120.0, 140.0), height=100, width=100)
    assert clipped[0] == 0.0
    assert clipped[1] == 0.0
    assert clipped[0] + clipped[2] <= 100.0
    assert clipped[1] + clipped[3] <= 100.0

    # Edge-of-image face geometry stays strictly inside [0, W-1] x [0, H-1]
    geom = build_anatomical_geometry(
        image_shape=(100, 100),
        bbox=(75.0, 70.0, 60.0, 60.0),
        all_bboxes=((75.0, 70.0, 60.0, 60.0),),
        left_eye_center=None,
        right_eye_center=None,
        eyes_detected=False,
        provider_name="manual",
        confidence=0.6,
    )
    for pt in geom.landmarks.values():
        assert 0.0 <= pt[0] <= 99.0
        assert 0.0 <= pt[1] <= 99.0
    for contour in geom.contours.values():
        assert float(contour[:, 0].min()) >= 0.0
        assert float(contour[:, 0].max()) <= 99.0
        assert float(contour[:, 1].min()) >= 0.0
        assert float(contour[:, 1].max()) <= 99.0


def test_geometry_coordinate_normalization_and_provenance() -> None:
    geom = build_anatomical_geometry(
        image_shape=(200, 400),
        bbox=(100.0, 40.0, 120.0, 120.0),
        all_bboxes=((100.0, 40.0, 120.0, 120.0),),
        left_eye_center=(136.0, 86.0),
        right_eye_center=(184.0, 86.0),
        eyes_detected=True,
        provider_name="classical_haar",
        confidence=0.85,
    )
    assert set(CANONICAL_LANDMARK_NAMES).issubset(geom.landmarks.keys())
    assert geom.landmark_sources["left_eye_center"] == "detected"
    assert geom.landmark_sources["right_eye_center"] == "detected"
    assert geom.landmark_sources["mouth_center"] == "estimated"
    assert geom.is_estimated is True

    norm = geom.to_normalized()
    assert np.allclose(norm["bbox"], (100.0 / 400.0, 40.0 / 200.0, 120.0 / 400.0, 120.0 / 200.0))
    assert np.allclose(norm["landmarks"]["left_eye_center"], (136.0 / 400.0, 86.0 / 200.0))


def test_deterministic_multiple_face_selection() -> None:
    # Two boxes: (20,20,80,80) area=6400 vs (200,150,120,120) area=14400
    boxes = [(20.0, 20.0, 80.0, 80.0), (200.0, 150.0, 120.0, 120.0)]
    primary, ordered = select_primary_bbox(boxes, height=400, width=500)
    assert primary == (200.0, 150.0, 120.0, 120.0)
    assert len(ordered) == 2

    # Equal-area tie-breaker prefers face closer to image center (250, 200)
    tie_boxes = [(10.0, 10.0, 80.0, 80.0), (210.0, 160.0, 80.0, 80.0)]
    primary_tie, _ = select_primary_bbox(tie_boxes, height=400, width=500)
    assert primary_tie == (210.0, 160.0, 80.0, 80.0)


@pytest.mark.parametrize(
    "box",
    [
        (100.0, 10.0, 50.0, 50.0),
        (10.0, 100.0, 50.0, 50.0),
        (-50.0, 10.0, 50.0, 50.0),
        (10.0, -50.0, 50.0, 50.0),
        (1000.0, 1000.0, 50.0, 50.0),
    ],
)
def test_off_image_bounding_box_is_rejected(box: tuple[float, float, float, float]) -> None:
    image = np.zeros((100, 100, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="does not overlap"):
        clip_bbox_to_image(box, 100, 100)
    with pytest.raises(ValueError, match="does not overlap"):
        ManualGeometryProvider().detect(image, manual_box=box)
    with pytest.raises(ValueError, match="does not overlap"):
        ClassicalHaarGeometryProvider().detect(image, manual_box=box)


def test_partial_bounding_box_is_clipped_to_its_actual_intersection() -> None:
    assert clip_bbox_to_image((-4.0, -8.0, 20.0, 20.0), 100, 100) == (0.0, 0.0, 16.0, 12.0)
    assert clip_bbox_to_image((99.75, 98.0, 5.0, 5.0), 100, 100) == (99.75, 98.0, 0.25, 2.0)


def test_haar_fallback_eyes_are_estimated(monkeypatch: pytest.MonkeyPatch) -> None:
    haar = ClassicalHaarGeometryProvider()
    monkeypatch.setattr(haar, "_detect_face_boxes", lambda _image: [(20, 20, 60, 60)])
    monkeypatch.setattr(haar, "_detect_eye_in_roi", lambda *_args: None)
    geometry = haar.detect(np.zeros((100, 100, 3), dtype=np.float32))
    assert geometry is not None
    assert geometry.is_estimated
    assert set(geometry.landmark_sources.values()) == {"estimated"}
    assert "Eye cascade fell back" in geometry.warnings[0]


def test_manual_provider_and_no_face_handling() -> None:
    blank = np.full((240, 320, 3), 0.5, dtype=np.float32)

    manual_empty = ManualGeometryProvider()
    assert manual_empty.detect(blank) is None

    manual_with_box = ManualGeometryProvider(
        default_box=(80.0, 40.0, 140.0, 160.0),
        manual_landmarks={"mouth_center": (150.0, 155.0)},
    )
    geom = manual_with_box.detect(blank)
    assert geom is not None
    assert geom.provider_name == "manual"
    assert geom.landmarks["mouth_center"] == (150.0, 155.0)
    assert geom.landmark_sources["mouth_center"] == "manual"
    assert geom.landmark_sources["left_eye_center"] == "estimated"

    haar = ClassicalHaarGeometryProvider()
    assert haar.detect(blank) is None
    # Deterministic white-noise image also must not fabricate a face
    rng = np.random.default_rng(0)
    noise = rng.random((240, 320, 3), dtype=np.float32)
    assert haar.detect(noise) is None
    haar.close()


def test_persistent_detector_reuse_on_sample() -> None:
    img = load_image(SAMPLE_PATH, max_dimension=800)
    with ClassicalHaarGeometryProvider() as haar:
        det_ref = haar._face_default
        eye_ref = haar._eye_default
        g1 = haar.detect(img)
        g2 = haar.detect(img)
        assert haar._face_default is det_ref
        assert haar._eye_default is eye_ref
        assert g1 is not None and g2 is not None
        assert g1.bbox == g2.bbox
        assert g1.landmarks == g2.landmarks


def test_invalid_geometry_inputs_raise() -> None:
    with pytest.raises(ValueError):
        clip_bbox_to_image((0.0, 0.0, 0.0, 50.0), 100, 100)
    with pytest.raises(ValueError):
        clip_bbox_to_image((np.nan, 0.0, 50.0, 50.0), 100, 100)
    with pytest.raises(ValueError):
        FaceGeometry(
            image_shape=(0, 100),
            bbox=(0.0, 0.0, 10.0, 10.0),
            all_bboxes=(),
            landmarks={},
            landmark_sources={},
            contours={},
            interocular_distance=10.0,
            roll_angle_deg=0.0,
            provider_name="manual",
            confidence=0.5,
            is_estimated=True,
        )
    haar = ClassicalHaarGeometryProvider()
    with pytest.raises(ValueError):
        haar.detect(np.array([[np.nan, 0.5]], dtype=np.float32))


def test_optional_provider_unavailability_and_model_integrity(tmp_path: Path) -> None:
    # Missing cached model with allow_download=False must raise OptionalProviderUnavailableError
    with pytest.raises(OptionalProviderUnavailableError):
        OnnxFaceLandmarkerProvider(model_dir=tmp_path, allow_download=False)

    # Tampered model file must fail SHA-256 / size check
    fake_model = tmp_path / MODEL_REGISTRY["yunet"].filename
    fake_model.write_bytes(b"corrupted_bytes")
    with pytest.raises(ModelIntegrityError):
        verify_model_file(fake_model, MODEL_REGISTRY["yunet"])
    with pytest.raises(ModelIntegrityError):
        ensure_model_file("yunet", model_dir=tmp_path, allow_download=False)

    fake_model.write_bytes(bytes(MODEL_REGISTRY["yunet"].expected_bytes))
    with pytest.raises(ModelIntegrityError, match="SHA-256 mismatch"):
        ensure_model_file("yunet", model_dir=tmp_path, allow_download=False)


def test_onnx_rejects_an_incompatible_session_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    incompatible_session = SimpleNamespace(
        get_inputs=lambda: [
            SimpleNamespace(name="input", shape=[1, 3, 128, 128], type="tensor(float)")
        ],
        get_outputs=lambda: [],
    )
    fake_ort = SimpleNamespace(
        SessionOptions=SimpleNamespace,
        InferenceSession=lambda *_args, **_kwargs: incompatible_session,
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setattr(
        onnx_module, "ensure_model_file", lambda key, **_kwargs: Path(f"{key}.onnx")
    )
    monkeypatch.setattr(
        onnx_module.cv2, "FaceDetectorYN", SimpleNamespace(create=lambda *_args: object())
    )
    with pytest.raises(OptionalProviderUnavailableError, match="Unexpected.*tensor contract"):
        OnnxFaceLandmarkerProvider(allow_download=False)


def test_onnx_provider_on_sample_if_available() -> None:
    if not is_onnx_available():
        pytest.skip("onnxruntime is not installed in this environment")
    try:
        provider = OnnxFaceLandmarkerProvider(allow_download=False)
    except OptionalProviderUnavailableError as exc:
        pytest.skip(f"ONNX model weights not cached locally: {exc}")

    img = load_image(SAMPLE_PATH, max_dimension=800)
    with provider:
        geom = provider.detect(img)
        assert geom is not None
        assert geom.provider_name == "onnx_landmarker"
        assert geom.is_estimated is False
        assert geom.dense_landmarks is not None
        assert geom.dense_landmarks.shape == (478, 3)
        assert geom.confidence > 0.7
