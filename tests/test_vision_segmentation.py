"""Deterministic tests for facial & hair segmentation contracts and regressions."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from dsp_facial_studio.core.image_io import load_image
from dsp_facial_studio.vision.classical import ClassicalHaarGeometryProvider
from dsp_facial_studio.vision.contracts import CANONICAL_MASK_NAMES, SegmentationMasks
from dsp_facial_studio.vision.onnx_provider import (
    OnnxFaceLandmarkerProvider,
    OptionalProviderUnavailableError,
    is_onnx_available,
)
from dsp_facial_studio.vision.segmentation import ClassicalSegmentationProvider

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PATH = REPO_ROOT / "sample.jpg"


def _assert_canonical_masks(masks: SegmentationMasks, expected_shape: tuple[int, int]) -> None:
    assert masks.image_shape == expected_shape
    for name in CANONICAL_MASK_NAMES:
        arr = getattr(masks, name)
        assert isinstance(arr, np.ndarray)
        assert arr.shape == expected_shape
        assert arr.dtype == np.float32
        assert np.all(np.isfinite(arr))
        assert float(arr.min()) >= 0.0
        assert float(arr.max()) <= 1.0


def test_segmentation_contracts_exclusions_and_feathering() -> None:
    img = load_image(SAMPLE_PATH, max_dimension=800)
    with ClassicalHaarGeometryProvider() as geom_prov:
        geom = geom_prov.detect(img)
    assert geom is not None

    seg = ClassicalSegmentationProvider()
    masks = seg.segment(img, geom)
    _assert_canonical_masks(masks, img.shape[:2])

    # Soft feathering: masks must have intermediate values strictly in (0, 1)
    for name in ("face_oval", "skin", "outer_lips", "hair"):
        arr = getattr(masks, name)
        intermediate = (arr > 0.05) & (arr < 0.95)
        assert int(np.sum(intermediate)) > 0, f"Expected soft feathered boundary for {name}"

    # Anatomical exclusions: skin must exclude eyes, outer_lips, and inner_mouth_exclusion
    core_eyes = masks.eyes > 0.85
    core_lips = masks.outer_lips > 0.85
    if np.any(core_eyes):
        assert float(masks.skin[core_eyes].max()) < 0.25
    if np.any(core_lips):
        assert float(masks.skin[core_lips].max()) < 0.25

    # Eyelids must exclude core eyeball region
    if np.any(core_eyes):
        assert float(masks.eyelids[core_eyes].max()) < 0.25

    # Mask independence: modifying one mask copy does not alter others
    skin_copy = masks.skin.copy()
    skin_copy.fill(0.0)
    assert float(masks.skin.max()) > 0.5
    assert float(masks.face_oval.max()) > 0.5


def test_regression_no_lipstick_on_chin_and_bilateral_hair_on_sample() -> None:
    """Regression check against legacy MATLAB smokeTest defects on sample.jpg."""
    img = load_image(SAMPLE_PATH, max_dimension=800)
    seg = ClassicalSegmentationProvider()

    with ClassicalHaarGeometryProvider() as geom_prov:
        geom = geom_prov.detect(img)
    assert geom is not None
    masks = seg.segment(img, geom)

    # 1. Lip mask centroid must lie near mouth_center, NOT down on the chin
    yy, xx = np.nonzero(masks.outer_lips > 0.5)
    assert yy.size > 100
    lip_cy = float(np.mean(yy))
    lip_cx = float(np.mean(xx))
    mouth_x, mouth_y = geom.landmarks["mouth_center"]
    _, chin_y = geom.landmarks["chin"]
    iod = geom.interocular_distance
    assert abs(lip_cx - mouth_x) < 0.25 * iod
    assert abs(lip_cy - mouth_y) < 0.25 * iod
    assert lip_cy < chin_y - 0.25 * iod

    # 2. sample.jpg genuinely has hair on both left and right sides of the face:
    # verify bilateral hair coverage and clean outer-corner background preservation.
    face_cx = geom.bbox[0] + 0.5 * geom.bbox[2]
    hair_bin = masks.hair > 0.5
    left_hair_px = int(np.sum(hair_bin[:, : int(round(face_cx))]))
    right_hair_px = int(np.sum(hair_bin[:, int(round(face_cx)) :]))
    assert left_hair_px > 5000
    assert right_hair_px > 5000
    assert float(masks.hair[:30, :30].max()) < 0.05
    assert float(masks.hair[:30, -30:].max()) < 0.05


def test_segmentation_with_onnx_landmarker_if_available() -> None:
    if not is_onnx_available():
        pytest.skip("onnxruntime not installed")
    try:
        prov = OnnxFaceLandmarkerProvider(allow_download=False)
    except OptionalProviderUnavailableError as exc:
        pytest.skip(f"ONNX weights unavailable: {exc}")

    img = load_image(SAMPLE_PATH, max_dimension=800)
    with prov:
        geom = prov.detect(img)
    assert geom is not None
    seg = ClassicalSegmentationProvider()
    masks = seg.segment(img, geom)
    _assert_canonical_masks(masks, img.shape[:2])
    assert float(masks.metadata["hair_confidence"]) > 0.5


def test_segmentation_shape_mismatch_raises() -> None:
    img = load_image(SAMPLE_PATH, max_dimension=400)
    with ClassicalHaarGeometryProvider() as prov:
        geom = prov.detect(img)
    assert geom is not None
    seg = ClassicalSegmentationProvider()
    wrong_img = np.zeros((100, 100, 3), dtype=np.float32)
    with pytest.raises(ValueError):
        seg.segment(wrong_img, geom)
