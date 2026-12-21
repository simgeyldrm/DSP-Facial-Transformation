"""Conservative ROI evidence for mouth and nose boxes. Scores rank candidates only."""

from __future__ import annotations

from itertools import combinations
from math import ceil, floor, hypot

import cv2
import numpy as np

from dsp_facial_studio.vision.contracts import Box, PartLocation, Point


def search_boxes(face: Box) -> tuple[Box, Box]:
    x, y, w, h = face
    return (x + 0.20 * w, y + 0.35 * h, 0.60 * w, 0.40 * h), (x, y + 0.62 * h, w, 0.38 * h)


def _crop(image: np.ndarray, box: Box) -> tuple[np.ndarray, Box]:
    h, w = image.shape[:2]
    x, y, bw, bh = box
    x0, y0 = max(0, floor(x)), max(0, floor(y))
    x1, y1 = min(w, ceil(x + bw)), min(h, ceil(y + bh))
    patch = image[y0:y1, x0:x1]
    scale = min(1.0, 160 / max(patch.shape[:2], default=1)) if patch.size else 1.0
    if scale < 1.0:
        patch = cv2.resize(
            patch,
            (max(1, round((x1 - x0) * scale)), max(1, round((y1 - y0) * scale))),
            interpolation=cv2.INTER_AREA,
        )
    return patch, (float(x0), float(y0), float(x1 - x0), float(y1 - y0))


def _components(score: np.ndarray, threshold: float) -> list[tuple[Box, float]]:
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        (score >= threshold).astype(np.uint8), connectivity=8
    )
    peaks = np.zeros(len(stats), dtype=score.dtype)
    np.maximum.at(peaks, labels, score)
    h, w = score.shape
    return [
        ((float(x), float(y), float(bw), float(bh)), float(peaks[i]))
        for i, (x, y, bw, bh, area) in enumerate(stats[1:], 1)
        if area >= 3 and 0 < x < x + bw < w and 0 < y < y + bh < h
    ]


def _frame(box: Box, region: Box, shape: tuple[int, int]) -> Box:
    x, y, w, h = box
    rx, ry, rw, rh = region
    sx, sy = rw / shape[1], rh / shape[0]
    return rx + x * sx, ry + y * sy, w * sx, h * sy


def _fraction(box: Box, face: Box) -> tuple[float, float, float, float]:
    x, y, w, h = box
    fx, fy, fw, fh = face
    return (x + w / 2 - fx) / fw, (y + h / 2 - fy) / fh, w / fw, h / fh


def _choose(ranked: list[tuple[Box, float]], separation: float) -> tuple[Box | None, str]:
    if not ranked:
        return None, "no plausible image candidate"
    ranked.sort(key=lambda entry: entry[1], reverse=True)
    if len(ranked) > 1 and ranked[0][1] - ranked[1][1] < separation:
        return None, "ambiguous image candidates"
    return ranked[0][0], "image heuristic"


def _pose_supported(eyes: tuple[Point, Point] | None, face: Box) -> bool:
    if eyes is None:
        return False
    (lx, ly), (rx, ry) = eyes
    return rx > lx and abs(ry - ly) <= 0.36 * (rx - lx) and min(face[2:]) >= 32


def localize_mouth(image: np.ndarray, face: Box, eyes: tuple[Point, Point] | None) -> PartLocation:
    """Rank connected regions of positive redness above the local ROI baseline."""
    search = search_boxes(face)[1]
    if not _pose_supported(eyes, face) or image.ndim != 3:
        return PartLocation(
            "mouth", None, "unavailable", search, reason="needs visible level eyes and RGB"
        )
    patch, region = _crop(image, search)
    if min(patch.shape[:2]) < 9:
        return PartLocation("mouth", None, "unavailable", region, reason="search region too small")
    red, green, blue = cv2.split(patch)
    score = cv2.GaussianBlur(red - np.maximum(green, blue), (3, 3), 0)
    baseline = float(np.median(score))
    threshold = max(0.045, baseline + 0.036, float(np.percentile(score, 77)))
    candidates, ranked = [], []
    assert eyes is not None
    eye_mid_x = ((eyes[0][0] + eyes[1][0]) / 2 - face[0]) / face[2]
    for local, peak in _components(score, threshold):
        box = _frame(local, region, score.shape)
        candidates.append(box)
        x, y, w, h = _fraction(box, face)
        if 0.16 <= w <= 0.56 and 0.024 <= h <= 0.18 and w >= 1.35 * h:
            if abs(x - eye_mid_x) <= 0.14 and 0.66 <= y <= 0.87:
                ranked.append(
                    (box, peak - baseline - 0.16 * abs(x - eye_mid_x) - 0.22 * abs(y - 0.77))
                )
    box, reason = _choose(ranked, 0.026)
    return PartLocation(
        "mouth", box, "heuristic" if box else "unavailable", region, tuple(candidates), reason
    )


def localize_nose(image: np.ndarray, face: Box, eyes: tuple[Point, Point] | None) -> PartLocation:
    """Search for a bilateral pair of compact dark residuals below detected eyes."""
    search = search_boxes(face)[0]
    if not _pose_supported(eyes, face):
        return PartLocation("nose", None, "unavailable", search, reason="needs visible level eyes")
    patch, region = _crop(image, search)
    if min(patch.shape[:2]) < 9:
        return PartLocation("nose", None, "unavailable", region, reason="search region too small")
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY) if patch.ndim == 3 else patch
    smooth = cv2.GaussianBlur(gray, (3, 3), 0)
    score = cv2.GaussianBlur(smooth, (0, 0), max(1.5, gray.shape[1] * 0.044)) - smooth
    assert eyes is not None
    eye_x = (eyes[0][0] + eyes[1][0]) / 2
    eye_y = (eyes[0][1] + eyes[1][1]) / 2
    iod = hypot(eyes[1][0] - eyes[0][0], eyes[1][1] - eyes[0][1])
    components = []
    candidates, ranked = [], []
    for local, strength in _components(score, 0.035):
        box = _frame(local, region, score.shape)
        candidates.append(box)
        bx, by, bw, bh = box
        cx, cy = bx + bw / 2, by + bh / 2
        if (
            abs(cx - eye_x) <= 0.34 * iod
            and 0.37 * iod <= cy - eye_y <= 0.85 * iod
            and 0.018 * iod <= bw <= 0.19 * iod
            and 0.012 * iod <= bh <= 0.15 * iod
        ):
            components.append((cx, cy, strength))
    # Bound the pair search on dense textures and decline to resolve an overcrowded ROI.
    if len(components) > 24:
        return PartLocation(
            "nose", None, "unavailable", region, tuple(candidates), "too many image candidates"
        )
    for (lx, ly, ls), (rx, ry, rs) in combinations(sorted(components), 2):
        gap = rx - lx
        cx, cy = (lx + rx) / 2, (ly + ry) / 2
        if not (
            0.14 * iod <= gap <= 0.43 * iod
            and abs(ly - ry) <= 0.085 * iod
            and abs(cx - eye_x) <= 0.12 * iod
            and min(ls, rs) >= 0.53 * max(ls, rs)
        ):
            continue
        bw, bh = 1.55 * gap, 1.15 * gap
        box = (cx - bw / 2, cy - 0.70 * bh, bw, bh)
        sx, sy, sw, sh = search
        if box[0] < sx or box[1] < sy or box[0] + bw > sx + sw or box[1] + bh > sy + sh:
            continue
        ranked.append((box, min(ls, rs) - abs(cx - eye_x) / iod * 0.20 - abs(ly - ry) / iod * 0.22))
    box, reason = _choose(ranked, 0.018)
    return PartLocation(
        "nose", box, "heuristic" if box else "unavailable", region, tuple(candidates), reason
    )
