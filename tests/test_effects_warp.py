import math

import numpy as np
import pytest

from dsp_facial_studio.effects import warp as engine
from dsp_facial_studio.effects.color import linear_to_srgb, srgb_to_linear
from dsp_facial_studio.effects.warp import (
    UnsafeWarpError,
    WarpPrimitive,
    compose_inverse_map,
    identity_map,
    prepare_inverse_map,
    resample_labels,
    resample_rgb,
    resample_soft_mask,
)


def make_map(shape, *primitives, **kwargs):
    return compose_inverse_map(prepare_inverse_map(shape, primitives, **kwargs))


def ramp(shape):
    x, y = identity_map(shape)
    return linear_to_srgb(np.stack((x / x.max(), y / y.max(), (x + y) / 250), axis=-1)).astype(
        np.float32
    )


def test_identity_and_noop_skip_rgb(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Identity must skip cv2.remap")

    monkeypatch.setattr(engine.cv2, "remap", forbidden)
    image = ramp((87, 115))
    zero = WarpPrimitive((55, 45), 16, (3, 0), intensity=0)
    plan = make_map(image.shape[:2], zero)
    output = resample_rgb(image, plan)
    assert np.array_equal(output, image)
    assert not np.shares_memory(output, image)
    actual = make_map(image.shape[:2], zero, WarpPrimitive((55, 45), 16, radial=0.25))
    control = make_map(image.shape[:2], WarpPrimitive((55, 45), 16, radial=0.25))
    assert np.array_equal(actual.source_x, control.source_x)
    assert np.array_equal(actual.source_y, control.source_y)


def test_analytic_inverse_fields_and_forward_transport():
    plan = make_map((100, 130), WarpPrimitive((60, 50), 20, (4, -2)))
    p = np.array([[60, 50], [70, 50], [80, 50], [0, 0]])
    expected = p - np.array([[4, -2], [2.25, -1.125], [0, 0], [0, 0]])
    assert np.allclose(plan.source_points(p), expected)
    assert np.allclose(plan.transform_points(expected), p, atol=1e-8, rtol=0)
    plan = make_map((100, 130), WarpPrimitive((60, 50), 20, radial=0.25))
    expected = np.array([[60, 50], [68.59375, 50], [80, 50], [0, 0]])
    assert np.allclose(plan.source_points(p), expected)
    ring = np.array([[79.99, 50], [80, 50], [80.01, 50]])
    correction = plan.source_points(ring) - ring
    assert abs(correction[0, 0]) < 1e-5
    assert np.array_equal(correction[1:], np.zeros((2, 2)))


def test_composition_order_and_transported_support():
    shape = 110, 140
    first = WarpPrimitive((66, 49), 11, (0, -2))
    second = WarpPrimitive((71, 47), 24, (5, 2))
    a, b = make_map(shape, first), make_map(shape, second)
    combo = make_map(shape, first, second)
    points = np.array([[77, 49], [76, 51], [92, 55], [0, 0]])
    reference = a.source_points(b.source_points(points))
    assert np.allclose(combo.source_points(points), reference)
    assert not np.allclose(combo.source_points(points), b.source_points(a.source_points(points)))
    assert not np.allclose(
        combo.source_points(points), a.source_points(points) + b.source_points(points) - points
    )
    # At the first point, the first disk has no direct effect, but the second
    # map carries the sample into that disk before the first map is queried.
    assert np.array_equal(a.source_points(points[:1]), points[:1])
    assert not np.array_equal(combo.source_points(points[:1]), b.source_points(points[:1]))
    assert np.allclose(combo.transform_points(reference), points, atol=4e-8, rtol=0)
    coords = np.array([[p[0] - combo.roi[1].start, p[1] - combo.roi[0].start] for p in points[:3]])
    assert np.allclose(combo.source_x[coords[:, 1], coords[:, 0]], reference[:3, 0], atol=1e-5)
    far = WarpPrimitive((112, 72), 7, radial=-0.3)
    points = np.array([[115, 72], [68, 49], [20, 20]])
    assert np.array_equal(
        make_map(shape, first, far).source_points(points),
        make_map(shape, far, first).source_points(points),
    )


def test_single_linear_light_bilinear_gather_and_immutability(monkeypatch):
    shape = (89, 121)
    image = ramp(shape)
    image.setflags(write=False)
    source = srgb_to_linear(image)
    plan = make_map(
        shape, WarpPrimitive((60, 44), 13, (2.315, -0.4)), WarpPrimitive((57, 44), 8, radial=0.3)
    )
    calls = []
    remap = engine.cv2.remap

    def count(src, *args, **kwargs):
        calls.append(src.shape)
        return remap(src, *args, **kwargs)

    monkeypatch.setattr(engine.cv2, "remap", count)
    result = resample_rgb(image, plan)
    assert len(calls) == 1 and calls[0][2] == 3
    assert result.dtype == np.float32 and result.shape == image.shape
    assert np.isfinite(result).all() and 0 <= result.min() <= result.max() <= 1
    assert np.array_equal(result, resample_rgb(image, plan))
    assert np.array_equal(result[plan.roi][~plan.support], image[plan.roi][~plan.support])
    support = np.zeros(shape, bool)
    support[plan.roi] = plan.support
    assert np.array_equal(result[~support], image[~support])
    x, y = plan.source_x[plan.support], plan.source_y[plan.support]
    decoded = srgb_to_linear(result[support])
    exact = np.column_stack((x / 120, y / 88, (x + y) / 250))
    assert np.max(abs(decoded[:, 0] - exact[:, 0])) <= (1 / 64) / 120 + 2e-7
    assert np.max(abs(decoded[:, 1] - exact[:, 1])) <= (1 / 64) / 88 + 2e-7
    assert np.array_equal(source, srgb_to_linear(image))


def test_bilinear_impulse_and_label_and_coverage_consistency():
    shape = (65, 83)
    plan = make_map(shape, WarpPrimitive((41, 30), 14, (0.5, 0.25)))
    mask = np.zeros(shape, np.float32)
    mask[30, 41] = 1.0
    image = np.repeat(mask[:, :, None], 3, axis=2)
    labels = np.zeros(shape, dtype=np.int64)
    labels[30, 41] = 2**50 + 42
    assert resample_soft_mask(mask, plan)[30, 41] == 0.375
    assert srgb_to_linear(resample_rgb(image, plan)[30, 41, 0]) == pytest.approx(0.375, abs=1e-7)
    assert resample_labels(labels, plan)[30, 41] == labels[30, 41]
    assert resample_labels(mask.astype(bool), plan)[30, 41]
    assert np.allclose(plan.source_points(plan.transform_points([[41, 30]])), [[41, 30]])


@pytest.mark.parametrize("center", [(0, 0), (0, 52), (88, 0), (88, 52), (43, 52)])
def test_border_and_corners_stay_fixed_and_bounded(center):
    shape = 53, 89
    plan = make_map(shape, WarpPrimitive(center, 18, (3.0, 3.0)))
    assert plan.support.any()
    assert np.min(plan.source_x) >= 0 and np.max(plan.source_x) <= shape[1] - 1
    assert np.min(plan.source_y) >= 0 and np.max(plan.source_y) <= shape[0] - 1
    image = ramp(shape)
    output = resample_rgb(image, plan)
    assert np.array_equal(output[[0, -1]], image[[0, -1]])
    assert np.array_equal(output[:, [0, -1]], image[:, [0, -1]])


def test_sampled_cell_jacobians_and_rejections():
    x, y = identity_map((6, 11))
    affine_min, affine_max = engine._cell_determinants(2 * x + y, 0.5 * y)
    assert np.all(affine_min == 1) and np.all(affine_max == 1)
    minimum, maximum = engine._cell_determinants(x + x * y, y)
    assert minimum[0, 0] == 1 and maximum[0, 0] == 2  # det = 1 + y
    shape = 111, 123
    compress = WarpPrimitive((62, 53), 20, radial=0.35)
    warp = make_map(shape, compress)
    assert 0.42 < warp.jacobian_min.min() < 0.44  # (1 - 0.35)**2 at the center
    assert warp.jacobian_max.max() < 1.4
    with pytest.raises(UnsafeWarpError, match="Jacobian"):
        make_map(shape, compress, compress)
    with pytest.raises(UnsafeWarpError, match="displacement"):
        make_map(shape, compress, displacement_limit=0.5)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"center": (math.nan, 25)},
        {"radius": 0},
        {"radius": math.inf},
        {"displacement": (6.1, 0)},
        {"displacement": (0, math.inf)},
        {"radial": 0.351},
        {"intensity": -0.1},
        {"intensity": math.nan},
        {"displacement": (1, 0), "radial": 0.1},
    ],
)
def test_reject_invalid_primitives(kwargs):
    with pytest.raises(ValueError):
        WarpPrimitive(**({"center": (23, 25), "radius": 24} | kwargs))


def test_invalid_maps_and_rasters():
    with pytest.raises(ValueError, match="outside"):
        make_map((39, 45), WarpPrimitive((45, 20), 11, radial=0.25))
    with pytest.raises(ValueError, match="dimensions"):
        identity_map((1, 20))
    plan = make_map((20, 23))
    with pytest.raises(ValueError):
        resample_rgb(np.full((20, 23, 3), np.nan, np.float32), plan)
    with pytest.raises(ValueError):
        resample_rgb(np.full((20, 23, 3), 2, np.float32), plan)
    with pytest.raises(ValueError):
        resample_rgb(np.zeros((20, 23, 3), np.float64), plan)
    with pytest.raises(ValueError):
        resample_labels(np.zeros((20, 23), np.float32), plan)
