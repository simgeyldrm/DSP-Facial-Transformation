"""Analytical synthetic tests for segmentation and landmark evaluation metrics."""

from __future__ import annotations

import numpy as np
import pytest

from dsp_facial_studio.vision.evaluation import (
    background_leakage_ratio,
    evaluate_mask_against_reference,
    false_positive_outside_region,
    mask_dice,
    mask_iou,
    mask_precision_recall,
    normalized_landmark_error,
    soft_dice,
)


def test_analytical_iou_dice_precision_recall() -> None:
    # Target: [0..10) x [0..10) = 100 pixels
    # Pred:   [0..10) x [5..15) = 100 pixels
    # Inter:  [0..10) x [5..10) = 50 pixels, Union = 150 pixels
    target = np.zeros((20, 20), dtype=np.float32)
    pred = np.zeros((20, 20), dtype=np.float32)
    target[0:10, 0:10] = 1.0
    pred[0:10, 5:15] = 1.0

    assert np.isclose(mask_iou(pred, target), 50.0 / 150.0, atol=1e-12)
    assert np.isclose(mask_dice(pred, target), 100.0 / 200.0, atol=1e-12)
    assert np.isclose(soft_dice(pred, target), 0.5, atol=1e-12)
    prec, rec = mask_precision_recall(pred, target)
    assert np.isclose(prec, 0.5, atol=1e-12)
    assert np.isclose(rec, 0.5, atol=1e-12)

    # Outside allowed region = 50/100 = 0.5; background leakage = 50/300
    assert np.isclose(false_positive_outside_region(pred, target), 0.5, atol=1e-12)
    assert np.isclose(background_leakage_ratio(pred, target), 50.0 / 300.0, atol=1e-12)

    rep = evaluate_mask_against_reference(pred, target)
    assert np.isclose(rep.iou, 1.0 / 3.0, atol=1e-12)
    assert np.isclose(rep.dice, 0.5, atol=1e-12)


def test_identical_and_empty_masks() -> None:
    m = np.zeros((16, 16), dtype=np.float32)
    m[4:12, 4:12] = 1.0
    rep = evaluate_mask_against_reference(m, m)
    assert rep.iou == 1.0
    assert rep.dice == 1.0
    assert rep.precision == 1.0
    assert rep.recall == 1.0
    assert rep.false_positive_outside_allowed == 0.0
    assert rep.background_leakage == 0.0


def test_normalized_landmark_error_analytical() -> None:
    ref = {"a": (10.0, 20.0), "b": (30.0, 40.0)}
    # Shift each point by (3, 4) -> Euclidean error = 5.0; normalize by 50.0 -> 0.1
    pred = {"a": (13.0, 24.0), "b": (33.0, 44.0)}
    err = normalized_landmark_error(pred, ref, normalization_distance=50.0)
    assert np.isclose(err, 0.1, atol=1e-12)

    with pytest.raises(ValueError):
        normalized_landmark_error(pred, ref, normalization_distance=0.0)
