from __future__ import annotations

import json

import numpy as np
import pytest

from dsp_facial_studio.effects.metrics import (
    face_region,
    gray_crop,
    measure_quality,
    measurement_payload,
    pixel_changes,
)
from dsp_facial_studio.vision.classical import ManualGeometryProvider


def rgb(plane):
    return np.repeat(np.asarray(plane, dtype=np.float32)[..., None], 3, axis=2)


def full_face(image):
    h, w = image.shape[:2]
    return ManualGeometryProvider((0, 0, w, h)).detect(image)


def test_identity_nonconstant_and_constant_json():
    original = rgb(np.arange(182).reshape(13, 14) / 256)
    for image, expected in ((original, "valid"), (np.full_like(original, 0.4), "zero_variance")):
        report = measure_quality(image, image, full_face(image))
        assert report.changed_pixel_count == report.exact_changed_pixel_count == 0
        assert report.rgb8_changed_pixel_count == 0
        assert report.changed_pixel_ratio.sample_count == 182
        assert report.mse.value == 0
        assert report.mse.sample_count == 546
        assert report.psnr.value == float("inf")
        assert report.face_ssim.value == pytest.approx(1.0, abs=1e-12)
        assert report.face_correlation.status == expected
        assert report.face_correlation.value == (pytest.approx(1) if expected == "valid" else None)
        payload = json.loads(json.dumps(measurement_payload(report), allow_nan=False))
        assert payload["psnr"]["status"] == "positive_infinity"
        assert payload["psnr"]["value"] is None


def test_one_pixel_one_channel_and_quantization():
    a = np.zeros((3, 7, 3), np.float32)
    b = a.copy()
    b[0, 0, 2] = 0.5
    b[0, 1, :] = 2**-12
    before = b.copy()
    a.setflags(write=False)
    b.setflags(write=False)
    report = measure_quality(a, b)
    mse = (0.25 + 3 * 2**-24) / 63
    assert report.changed_pixel_count == report.rgb8_changed_pixel_count == 1
    assert report.exact_changed_pixel_count == 2
    assert report.changed_pixel_ratio.value == 1 / 21
    assert report.mse.value == mse
    assert report.psnr.value == pytest.approx(10 * np.log10(1 / mse), abs=1e-12)
    assert report.face_ssim.status == report.face_correlation.status == "missing_geometry"
    np.testing.assert_array_equal(b, before)
    assert not np.any(a)


def test_threshold_strict_at_boundary_and_float32_neighbors():
    values = np.array([np.nextafter(0.03, 0.0), 0.03, np.nextafter(0.03, 1.0)])
    delta = np.repeat(values[None, :, None], 3, axis=2)
    assert pixel_changes(delta) == (1, 3)
    a = np.zeros((1, 3, 3), np.float32)
    b = a.copy()
    b[0, :, 1] = [np.float32(0.03), np.nextafter(np.float32(0.03), np.float32(1)), 1]
    assert measure_quality(a, b).changed_pixel_count == 2


def test_flat_offset_known_ssim_and_psnr_full_range():
    a, b = rgb(np.full((11, 17), 0.25)), rgb(np.full((11, 17), 0.5))
    report = measure_quality(a, b, full_face(a))
    assert report.mse.value == 0.0625
    assert report.psnr.value == pytest.approx(10 * np.log10(16))
    assert report.face_ssim.sample_count == 7
    assert report.face_ssim.value == pytest.approx((0.25 + 1e-4) / (0.3125 + 1e-4), abs=1e-12)
    assert report.face_correlation.status == "zero_variance"
    extreme = measure_quality(np.zeros_like(a), np.ones_like(a))
    assert extreme.mse.value == 1 and extreme.psnr.value == 0
    smallest = np.nextafter(np.float32(0), np.float32(1))
    tiny = measure_quality(np.zeros_like(a), np.full_like(a, smallest))
    assert 0 < tiny.mse.value < 1e-80 and np.isfinite(tiny.psnr.value)


def test_pearson_positive_negative_near_zero_and_channel_order():
    rows, cols = np.indices((12, 16))
    a = rgb(rows / 16)
    geometry = full_face(a)
    for b, r in ((a + 0.125, 1), (1 - a, -1), (rgb(cols / 16), 0)):
        assert measure_quality(a, b, geometry).face_correlation.value == pytest.approx(r, abs=1e-13)
    assert gray_crop(np.eye(3, dtype=np.float32)[None]).ravel() == pytest.approx(
        [0.298936021293775, 0.587043074451121, 0.114020904255103], abs=1e-15
    )


def test_ssim_matches_independent_direct_spatial_calculation():
    rng = np.random.default_rng(81)
    x = rng.integers(0, 64, (13, 15)) / 64
    y = x.copy()
    y[0:4, 0:5] = 0.75
    indices = np.arange(-5, 6, dtype=np.float64)
    kernel = np.exp(-(indices[:, None] ** 2 + indices[None, :] ** 2) / 4.5)
    kernel /= kernel.sum()
    scores = []
    for i in range(3):
        for j in range(5):
            p, q = [z[i : i + 11, j : j + 11] for z in (x, y)]
            mp, mq = (kernel * p).sum(), (kernel * q).sum()
            pp, qq = p - mp, q - mq
            luma = (2 * mp * mq + 0.0001) / (mp**2 + mq**2 + 0.0001)
            structure = (2 * (kernel * pp * qq).sum() + 0.0009) / (
                (kernel * (pp**2 + qq**2)).sum() + 0.0009
            )
            scores.append(luma * structure)
    image = rgb(x)
    result = measure_quality(image, rgb(y), full_face(image))
    assert result.face_ssim.sample_count == 15
    assert result.face_ssim.value == pytest.approx(np.mean(scores), abs=1e-12)
    assert np.ptp(scores) > 0.01


def test_face_roi_legacy_rounding_clipping_and_small_or_invalid_crop():
    clipped = face_region((17, 19), (-4.2, 2.5, 10.0, 22.7), "manual")
    assert clipped.bounds_xyxy == (0, 3, 7, 17)
    assert clipped.pixel_count == 98
    assert clipped.geometry_provider == "manual"
    assert face_region((17, 19), (0.5, 1.5, 3, 4)).bounds_xyxy == (1, 2, 5, 7)
    assert face_region((17, 19), (19, 2, 4, 5)).status == "empty_roi"
    assert face_region((17, 19), (1, 2, -1, 5)).status == "invalid_geometry"
    assert face_region((17, 19), (18.8, 2, 0.1, 5)).status == "empty_roi"
    image = rgb(np.arange(323).reshape(17, 19) / 512)
    g = ManualGeometryProvider((0, 0, 6, 6)).detect(image)
    small = measure_quality(image, image, g)
    assert small.face_ssim.status == "insufficient_roi"
    assert small.face_correlation.value == pytest.approx(1)
    cropped = image[:12, :15]
    invalid = measure_quality(cropped, cropped, g)
    assert invalid.face_ssim.status == "invalid_geometry"


@pytest.mark.parametrize("kind", ["shape", "dtype", "nan", "inf", "range", "empty", "gray"])
def test_rejects_incompatible_inputs(kind):
    a = np.zeros((13, 15, 3), np.float32)
    b = a.copy()
    if kind in {"nan", "inf", "range"}:
        b[0, 0, 0] = {"nan": np.nan, "inf": np.inf, "range": 1.01}[kind]
    else:
        b = {"shape": b[:-1], "dtype": b.astype(np.uint8), "empty": b[:0], "gray": b[..., 0]}[kind]
    with pytest.raises(ValueError):
        measure_quality(a, b)
