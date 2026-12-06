"""Quantitative evaluation metrics for facial geometry and segmentation masks."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MaskEvaluationReport:
    """Quantitative comparison between a predicted soft mask and a reference mask."""

    iou: float
    dice: float
    soft_dice: float
    precision: float
    recall: float
    false_positive_outside_allowed: float
    background_leakage: float


def _as_bool(mask: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    if mask.ndim != 2:
        raise ValueError(f"Expected 2D mask, got shape {mask.shape}.")
    return mask >= threshold


def mask_iou(pred: np.ndarray, target: np.ndarray, *, threshold: float = 0.5) -> float:
    """Compute binary Intersection over Union at ``threshold``."""
    if pred.shape != target.shape:
        raise ValueError(f"Mask shape mismatch: {pred.shape} vs {target.shape}.")
    p = _as_bool(pred, threshold)
    t = _as_bool(target, threshold)
    inter = int(np.sum(p & t))
    union = int(np.sum(p | t))
    return float(inter / union) if union > 0 else 1.0


def mask_dice(pred: np.ndarray, target: np.ndarray, *, threshold: float = 0.5) -> float:
    """Compute binary Dice / F1 coefficient at ``threshold``."""
    if pred.shape != target.shape:
        raise ValueError(f"Mask shape mismatch: {pred.shape} vs {target.shape}.")
    p = _as_bool(pred, threshold)
    t = _as_bool(target, threshold)
    denom = int(np.sum(p)) + int(np.sum(t))
    return float((2 * int(np.sum(p & t))) / denom) if denom > 0 else 1.0


def soft_dice(pred: np.ndarray, target: np.ndarray) -> float:
    """Compute continuous soft Dice similarity for [0, 1] feathered masks."""
    if pred.shape != target.shape:
        raise ValueError(f"Mask shape mismatch: {pred.shape} vs {target.shape}.")
    p = pred.astype(np.float64)
    t = target.astype(np.float64)
    denom = float(np.sum(p) + np.sum(t))
    return float((2.0 * np.sum(p * t)) / denom) if denom > 1e-12 else 1.0


def mask_precision_recall(
    pred: np.ndarray, target: np.ndarray, *, threshold: float = 0.5
) -> tuple[float, float]:
    """Return ``(precision, recall)`` for binary masks at ``threshold``."""
    if pred.shape != target.shape:
        raise ValueError(f"Mask shape mismatch: {pred.shape} vs {target.shape}.")
    p = _as_bool(pred, threshold)
    t = _as_bool(target, threshold)
    tp = int(np.sum(p & t))
    pred_pos = int(np.sum(p))
    true_pos = int(np.sum(t))
    precision = float(tp / pred_pos) if pred_pos > 0 else (1.0 if true_pos == 0 else 0.0)
    recall = float(tp / true_pos) if true_pos > 0 else (1.0 if pred_pos == 0 else 0.0)
    return precision, recall


def false_positive_outside_region(
    pred: np.ndarray, allowed_region: np.ndarray, *, threshold: float = 0.5
) -> float:
    """Fraction of predicted mask pixels falling strictly outside ``allowed_region``."""
    if pred.shape != allowed_region.shape:
        raise ValueError(f"Mask shape mismatch: {pred.shape} vs {allowed_region.shape}.")
    p = _as_bool(pred, threshold)
    allowed = _as_bool(allowed_region, threshold)
    pred_count = int(np.sum(p))
    if pred_count == 0:
        return 0.0
    outside = int(np.sum(p & (~allowed)))
    return float(outside / pred_count)


def background_leakage_ratio(
    pred: np.ndarray, foreground_region: np.ndarray, *, threshold: float = 0.5
) -> float:
    """Fraction of background pixels (``~foreground_region``) falsely included in ``pred``."""
    if pred.shape != foreground_region.shape:
        raise ValueError(f"Mask shape mismatch: {pred.shape} vs {foreground_region.shape}.")
    p = _as_bool(pred, threshold)
    bg = ~_as_bool(foreground_region, threshold)
    bg_count = int(np.sum(bg))
    if bg_count == 0:
        return 0.0
    return float(int(np.sum(p & bg)) / bg_count)


def normalized_landmark_error(
    predicted_points: dict[str, tuple[float, float]] | np.ndarray,
    reference_points: dict[str, tuple[float, float]] | np.ndarray,
    normalization_distance: float,
) -> float:
    """Compute mean Euclidean landmark error normalized by ``normalization_distance`` (e.g. IOD)."""
    if not math.isfinite(normalization_distance) or normalization_distance <= 0.0:
        raise ValueError(
            f"normalization_distance must be positive and finite, got {normalization_distance}."
        )
    if isinstance(predicted_points, dict) and isinstance(reference_points, dict):
        common = sorted(set(predicted_points) & set(reference_points))
        if not common:
            raise ValueError("No overlapping landmark names between predicted and reference.")
        dists = [
            math.hypot(
                predicted_points[k][0] - reference_points[k][0],
                predicted_points[k][1] - reference_points[k][1],
            )
            for k in common
        ]
        return float(np.mean(dists) / normalization_distance)

    pred_arr = np.asarray(predicted_points, dtype=np.float64)
    ref_arr = np.asarray(reference_points, dtype=np.float64)
    if pred_arr.shape != ref_arr.shape or pred_arr.ndim != 2 or pred_arr.shape[1] != 2:
        raise ValueError(
            f"Landmark array shapes must match (N, 2), got {pred_arr.shape} vs {ref_arr.shape}."
        )
    if pred_arr.shape[0] == 0:
        raise ValueError("Landmark arrays must not be empty.")
    dists = np.linalg.norm(pred_arr - ref_arr, axis=1)
    return float(np.mean(dists) / normalization_distance)


def evaluate_mask_against_reference(
    pred: np.ndarray,
    reference: np.ndarray,
    *,
    allowed_region: np.ndarray | None = None,
    threshold: float = 0.5,
) -> MaskEvaluationReport:
    """Evaluate predicted mask against a ground-truth reference mask."""
    precision, recall = mask_precision_recall(pred, reference, threshold=threshold)
    allowed = reference if allowed_region is None else allowed_region
    return MaskEvaluationReport(
        iou=mask_iou(pred, reference, threshold=threshold),
        dice=mask_dice(pred, reference, threshold=threshold),
        soft_dice=soft_dice(pred, reference),
        precision=precision,
        recall=recall,
        false_positive_outside_allowed=false_positive_outside_region(
            pred, allowed, threshold=threshold
        ),
        background_leakage=background_leakage_ratio(pred, allowed, threshold=threshold),
    )
