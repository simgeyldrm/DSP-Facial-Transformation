"""Controlled optical mixtures with known strand boundaries."""

import cv2
import numpy as np
import pytest

from dsp_facial_studio.core.hair_matting import color_matte, continue_strands, estimate_foreground
from dsp_facial_studio.effects.color import linear_to_srgb
from dsp_facial_studio.vision.selfie_segmentation import refine_hair


def curl_fixture(inverted):
    y, x = np.indices((160, 192))
    edge = 80 + 5 * np.sin(y / 12)
    strand = np.clip(1.35 - abs(x - edge - 6), 0, 1)
    truth = np.maximum(np.clip(edge + 0.5 - x, 0, 1), strand).astype(np.float32)
    fg, bg = np.array([[0.08, 0.04, 0.02], [0.8, 0.72, 0.56]], dtype=np.float32)
    if inverted:
        fg, bg = bg, fg
    observed = bg + truth[..., None] * (fg - bg)
    rgb = linear_to_srgb(observed).astype(np.float32)
    hair = cv2.GaussianBlur(truth, (0, 0), 2.7)
    probs = np.zeros((1, *truth.shape, 6), np.float32)
    probs[0, :, :, 1] = hair
    probs[0, :, :, 0] = 1 - hair
    detail = cv2.GaussianBlur(truth, (0, 0), 1.5)
    return rgb, probs, (32, 55, 112, 96), detail, truth, strand > 0.5


def boundary_f1(alpha, truth):
    kernel = np.ones((3, 3), np.uint8)

    def boundary(a):
        binary = (a >= 0.5).astype(np.uint8)
        return binary - cv2.erode(binary, kernel)

    a, b = boundary(alpha), boundary(truth)
    p = cv2.dilate(b, kernel)[a > 0].mean()
    r = cv2.dilate(a, kernel)[b > 0].mean()
    return float(2 * p * r / (p + r))


@pytest.mark.parametrize("inverted", [False, True])
def test_detached_curl_and_adjacent_background(inverted):
    rgb, probs, box, detail, truth, curl = curl_fixture(inverted)
    saved = rgb.copy()
    matte = refine_hair(rgb, probs, box, detail=detail)
    assert boundary_f1(matte.alpha, truth) > 0.95
    assert matte.alpha[curl].mean() > 0.7
    assert matte.alpha[truth == 0].mean() < 0.002
    assert np.all(matte.alpha[matte.protected_background] == 0)
    np.testing.assert_array_equal(rgb, saved)


def test_semantic_skin_blocks_strand_rescue():
    rgb, probs, box, detail, _, curl = curl_fixture(False)
    probs[0, curl, 0] = 0
    probs[0, curl, 3] = 1 - probs[0, curl, 1]
    matte = refine_hair(rgb, probs, box, detail=detail)
    assert not matte.alpha[curl].any()


def test_uninformative_or_off_axis_colors_cannot_seed_a_lock():
    prior = np.zeros((30, 30), np.float32)
    prior[:, :14] = 1
    prior[:, 14:16] = 0.5
    rgb = np.full((30, 30, 3), 0.4, np.float32)
    _, confidence = color_matte(rgb, prior)
    assert not confidence.any()
    rgb[:, :14] = [0.8, 0.1, 0.1]
    rgb[:, 16:] = [0.1, 0.1, 0.1]
    rgb[:, 14:16] = [0.1, 0.85, 0.1]
    _, confidence = color_matte(rgb, prior)
    assert not confidence[:, 14:16].any()


def test_continuation_stops_at_color_edges_and_empty_pixels():
    rgb = np.full((5, 16, 3), 0.4, np.float32)
    rgb[:, 5:8] = 0.9
    alpha = np.full(rgb.shape[:2], 0.2, np.float32)
    alpha[:, 1] = 1
    alpha[:, 10] = 0
    alpha[:, 9] = 1
    limit = np.full_like(alpha, 0.8)
    result = continue_strands(rgb, alpha, limit)
    assert result[2, 4] > 0.6
    np.testing.assert_array_equal(result[:, 5:8], alpha[:, 5:8])
    np.testing.assert_array_equal(result[:, 10:], alpha[:, 10:])
    np.testing.assert_array_equal(result[:, 1], alpha[:, 1])
    np.testing.assert_array_equal(
        result, continue_strands(rgb[:, ::-1], alpha[:, ::-1], limit[:, ::-1])[:, ::-1]
    )


def test_light_lock_with_detail_dropout_and_skin_boundary():
    # Uniform lock with contradictory optical evidence at the fine tip.
    rgb = np.full((96, 128, 3), [0.68, 0.74, 0.92], np.float32)
    rgb[:, :65] = [0.55, 0.45, 0.32]
    probs = np.zeros((1, 96, 128, 6), np.float32)
    probs[0, :, :65, 1] = 0.92
    probs[0, :, :, 0] = 1 - probs[0, :, :, 1]
    detail = probs[0, :, :, 1].copy()
    detail[:, 55:60] = 0.06
    probs[0, 62:75, 55:60] = [0, 0.15, 0, 0.85, 0, 0]
    matte = refine_hair(rgb, probs, (22, 30, 64, 60), detail=detail)
    assert matte.alpha[30, 55:60].min() > 0.65
    assert not matte.alpha[62:75, 55:60].any()
    assert not matte.alpha[:, 65:].any()


def test_unmixing_removes_spill_without_changing_the_background():
    alpha = np.tile(np.clip((np.arange(45) - 19) / 6, 0, 1), (12, 1))
    fg = np.array([0.09, 0.04, 0.01])
    bg = np.array([0.82, 0.7, 0.95])
    a = alpha[..., None]
    observed = a * fg + (1 - a) * bg
    recovered = estimate_foreground(observed, alpha, 12)
    edge = (alpha > 0) & (alpha < 1)
    np.testing.assert_array_equal(recovered[~edge], observed[~edge])
    assert np.abs(recovered[edge] - fg).mean() < 0.02
    target = np.array([0.43, 0.18, 0.12])
    recolored = observed + a * (target - recovered)
    np.testing.assert_allclose(recolored, a * target + (1 - a) * bg, atol=0.01)


def test_one_sided_and_infeasible_foreground_estimates():
    rng = np.random.default_rng(12)
    rgb = rng.random((32, 32, 3))
    alpha = np.full(rgb.shape[:2], 0.25)
    np.testing.assert_array_equal(estimate_foreground(rgb, alpha, 8), rgb)
    alpha[:, :12] = 0
    alpha[:, 20:] = 1
    result = estimate_foreground(rgb, alpha, 8)
    assert np.all((result >= 0) & (result <= 1))
    residual = rgb - alpha[..., None] * result
    assert np.all(residual >= -1e-12)
    assert np.all(residual <= 1 - alpha[..., None] + 1e-12)
