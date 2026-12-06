"""Analytic box parity and controlled image-evidence fixtures."""

from dataclasses import replace

import cv2
import numpy as np
import pytest

from dsp_facial_studio.effects.warp import WarpPrimitive, compose_inverse_map, prepare_inverse_map
from dsp_facial_studio.vision.classical import ClassicalHaarGeometryProvider, ManualGeometryProvider
from dsp_facial_studio.vision.facial_parts import localize_mouth, localize_nose
from dsp_facial_studio.vision.legacy_landmarks import (
    LEGACY_NAMES,
    geometry_reference,
    legacy_reference,
    matlab_box,
    matlab_point,
)

FACE = (40.0, 24.0, 180.0, 150.0)
EYES = ((94.0, 80.0), (166.0, 80.0))


def part_fixture(*, nose=True, mouth=True):
    image = np.full((190, 270, 3), 0.62, np.float32)
    if nose:
        cv2.circle(image, (121, 120), 4, (0.17,) * 3, -1)
        cv2.circle(image, (139, 120), 4, (0.17,) * 3, -1)
    if mouth:
        cv2.ellipse(image, (130, 141), (26, 6), 0, 0, 360, (0.73, 0.29, 0.32), -1)
    return image


def test_heuristic_parts_localize_synthetic_evidence_repeatably():
    image = part_fixture()
    before = image.copy()
    nose = localize_nose(image, FACE, EYES)
    mouth = localize_mouth(image, FACE, EYES)
    assert nose.source == mouth.source == "heuristic"
    nx, ny, nw, nh = nose.box
    mx, my, mw, mh = mouth.box
    assert (nx + 0.5 * nw, ny + 0.7 * nh) == pytest.approx((130, 120), abs=1)
    assert (mx + 0.5 * mw, my + 0.5 * mh) == pytest.approx((130, 141), abs=1)
    assert localize_nose(image, FACE, EYES) == nose
    assert localize_mouth(image, FACE, EYES) == mouth
    np.testing.assert_array_equal(image, before)


def test_ambiguous_mouth_and_unilateral_nose_are_rejected():
    image = part_fixture(nose=False, mouth=False)
    cv2.circle(image, (121, 120), 4, (0.17,) * 3, -1)
    for row in (129, 151):
        cv2.ellipse(image, (130, row), (24, 4), 0, 0, 360, (0.73, 0.29, 0.32), -1)
    nose = localize_nose(image, FACE, EYES)
    mouth = localize_mouth(image, FACE, EYES)
    assert nose.source == mouth.source == "unavailable"
    assert nose.box is mouth.box is None
    assert "ambiguous" in mouth.reason
    assert len(mouth.candidates) == 2


@pytest.mark.parametrize("eyes", [None, ((94.0, 80.0), (152.0, 116.0))])
def test_unsupported_visibility_and_roll_are_rejected(eyes):
    image = part_fixture()
    assert localize_mouth(image, FACE, eyes).box is None
    assert localize_nose(image, FACE, eyes).box is None


def test_tiny_grayscale_and_border_crop_safe():
    assert localize_nose(np.zeros((8, 9), np.float32), (0, 0, 9, 8), EYES).box is None
    assert localize_mouth(part_fixture()[:, :, 0], FACE, EYES).box is None
    truncated = part_fixture()[:, :143]
    cropped_face = (40.0, 24.0, 103.0, 150.0)
    result = localize_nose(truncated, cropped_face, ((60.0, 80.0), (110.0, 80.0)))
    assert result.box is None


def test_provider_reuses_largest_face_and_eye_detection_and_reports_fallback(monkeypatch):
    provider = ClassicalHaarGeometryProvider(localize_parts=True)
    monkeypatch.setattr(provider, "_detect_face_boxes", lambda gray: [(10, 10, 25, 30), FACE])
    eyes = iter([(88.0, 74.0, 12.0, 12.0), (160.0, 74.0, 12.0, 12.0)] * 2)
    monkeypatch.setattr(provider, "_detect_eye_box", lambda gray, roi: next(eyes))
    first = provider.detect(part_fixture())
    assert first.bbox == FACE
    assert (
        first.landmark_sources["nose_tip"] == first.landmark_sources["mouth_center"] == "heuristic"
    )
    assert first.landmark_sources["left_eye_center"] == "detected"
    assert first.landmarks["left_eye_center"] == EYES[0]
    assert first.landmarks["mouth_center"] == pytest.approx((130, 141), abs=1)
    assert first.contours["outer_lips"].mean(axis=0) == pytest.approx((130, 141), abs=1)
    blank = provider.detect(part_fixture(nose=False, mouth=False))
    assert (
        blank.landmark_sources["nose_tip"] == blank.landmark_sources["mouth_center"] == "estimated"
    )
    assert {p.name for p in blank.parts if p.source == "unavailable"} == {"nose", "mouth"}
    assert len(blank.warnings) == 2
    monkeypatch.setattr(provider, "_detect_face_boxes", lambda gray: [])
    assert provider.detect(part_fixture()) is None


def test_exact_ten_matlab_formulas_and_coordinate_conversion():
    box = matlab_box((21, 31, 160, 100))
    assert box == (20, 30, 160, 100)
    assert matlab_point((1, 1)) == (0, 0)
    points = legacy_reference((220, 275), box).points
    assert tuple(p.name for p in points) == LEGACY_NAMES
    assert [p.number for p in points] == list(range(1, 11))
    assert [p.source for p in points] == ["estimated"] * 10
    expected = (
        (68.0, 68.0),
        (132.0, 68.0),
        (100.0, 92.5),
        (100.0, 114.0),
        (73.12, 114.0),
        (126.88, 114.0),
        (100.0, 132.0),
        (100.0, 42.0),
        (55.2, 93.0),
        (144.8, 93.0),
    )
    np.testing.assert_allclose([p.xy for p in points], expected, atol=1e-10)
    assert points[0].xy[0] < points[1].xy[0]
    assert points[4].xy[0] < points[5].xy[0]


def test_part_boxes_override_formulas_and_resize_scales_axes_independently():
    parts = {
        "nose": ((75.0, 64.0, 25.0, 20.0), "heuristic"),
        "mouth": ((61.0, 92.0, 64.0, 12.0), "detected"),
    }
    points = legacy_reference((180, 250), (20.0, 18.0, 150.0, 115.0), parts=parts).points
    assert points[2].xy == (87.5, 78.0)
    assert points[2].source == "heuristic"
    assert points[3].xy == (93.0, 98.0)
    assert points[4].xy == pytest.approx((66.12, 98.0))
    assert points[5].xy == pytest.approx((119.88, 98.0))
    face = (10.0, 15.0, 75.0, 100.0)
    x, y, w, h = face
    resized = ((x + 0.5) * 2 - 0.5, (y + 0.5) * 1.5 - 0.5, w * 2, h * 1.5)
    source_points = legacy_reference((140, 100), face).points
    output = legacy_reference((210, 200), resized).points
    for original, actual in zip(source_points, output, strict=True):
        px, py = original.xy
        assert actual.xy == pytest.approx(((px + 0.5) * 2 - 0.5, (py + 0.5) * 1.5 - 0.5))


def test_clipped_boxes_and_nonvisible_points_are_explicit():
    ref = legacy_reference(
        (60, 120), (-15, 20, 75, 60), parts={"nose": ((200, 20, 15, 12), "detected")}
    )
    assert ref.points[0].xy == pytest.approx((18, 35.2))
    assert ref.points[2].source == "unavailable"
    assert ref.points[2].formula_xy is None
    assert ref.points[6].xy is None
    assert ref.points[6].formula_xy == pytest.approx((30, 60.8))
    assert [p.source for p in legacy_reference((1, 2), None).points] == ["unavailable"] * 10
    assert len(legacy_reference((1, 2), (0, 0, 1, 1)).points) == 10


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_inputs_rejected(bad):
    with pytest.raises(ValueError):
        matlab_box((0, 0, bad, 2))
    with pytest.raises(ValueError):
        legacy_reference((50, 60), (bad, 0, 30, 20))
    with pytest.raises(ValueError):
        legacy_reference((50, 60), (0, 0, 30, 20), overrides={"nose_tip": ((1, bad), "manual")})


def test_manual_points_and_forward_transport_do_not_mutate_independent_mapping():
    image = part_fixture()
    geometry = ManualGeometryProvider(FACE, {"nose_tip": (131.0, 122.0)}).detect(image)
    ref = geometry_reference(geometry)
    assert ref.points[2].xy == (131.0, 122.0)
    assert ref.points[2].source == "manual"
    assert ref.points[2].formula_xy != ref.points[2].xy
    assert geometry_reference(replace(geometry)).points == ref.points
    coordinates = np.array([p.xy for p in ref.points])
    before = coordinates.copy()
    field = compose_inverse_map(
        prepare_inverse_map(image.shape[:2], (WarpPrimitive((131.0, 122.0), 30.0, (2.0, -1.0)),))
    )
    output = field.transform_points(coordinates)
    assert np.linalg.norm(output[2] - coordinates[2]) > 1
    np.testing.assert_allclose(field.source_points(output), coordinates, atol=0.01)
    np.testing.assert_array_equal(coordinates, before)
