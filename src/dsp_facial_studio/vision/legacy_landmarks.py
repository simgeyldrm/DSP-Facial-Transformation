"""Box-derived MATLAB reference points, separate from modern effect anchors."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from dsp_facial_studio.vision.contracts import (
    BoundingBoxOutsideImageError,
    Box,
    LandmarkSource,
    PartName,
    Point,
    clip_bbox_to_image,
)

if TYPE_CHECKING:
    from dsp_facial_studio.vision.contracts import FaceGeometry

LEGACY_NAMES = (
    "leftEye",
    "rightEye",
    "noseTip",
    "mouthCenter",
    "mouthLeft",
    "mouthRight",
    "chin",
    "forehead",
    "leftCheek",
    "rightCheek",
)
_MODERN_NAMES = (
    "left_eye_center",
    "right_eye_center",
    "nose_tip",
    "mouth_center",
    "mouth_left",
    "mouth_right",
    "chin",
    "forehead",
    "left_cheek",
    "right_cheek",
)


@dataclass(frozen=True)
class LegacyPoint:
    number: int
    name: str
    xy: Point | None
    source: LandmarkSource
    formula_xy: Point | None


@dataclass(frozen=True)
class LegacyReference:
    """Immutable source-space diagnostics. Unavailable points have no drawable coordinate."""

    points: tuple[LegacyPoint, ...]
    parts: tuple[tuple[PartName, Box, LandmarkSource], ...]

    def describe(self) -> str:
        lines = ["Legacy reference points · working pixels (x, y)"]
        for point in self.points:
            xy = point.xy
            if xy is None and point.formula_xy is not None:
                fx, fy = point.formula_xy
                value = f"({fx:.1f}, {fy:.1f}) outside raster"
            else:
                value = f"({xy[0]:.1f}, {xy[1]:.1f})" if xy is not None else "—"
            lines.append(f"{point.number:2d}  {point.name:<12} {value}  {point.source}")
        lines.extend(
            f"{name}: ({', '.join(f'{v:.1f}' for v in box)})  {source}"
            for name, box, source in self.parts
        )
        return "\n".join(lines)


def matlab_point(point: Point) -> Point:
    """Translate one-based MATLAB (column, row) centers into Python coordinates."""
    x, y = (float(v) for v in point)
    if not all(map(math.isfinite, (x, y))):
        raise ValueError("Expected finite MATLAB coordinates.")
    return x - 1, y - 1


def matlab_box(box: Box) -> Box:
    x, y, w, h = (float(v) for v in box)
    if not all(map(math.isfinite, (w, h))) or min(w, h) <= 0:
        raise ValueError("Expected positive, finite MATLAB box extents.")
    x, y = matlab_point((x, y))
    return x, y, w, h


def legacy_part_boxes(face: Box) -> dict[PartName, Box]:
    x, y, w, h = face
    return {
        "left_eye": (x + 0.17 * w, y + 0.31 * h, 0.26 * w, 0.14 * h),
        "right_eye": (x + 0.57 * w, y + 0.31 * h, 0.26 * w, 0.14 * h),
        "nose": (x + 0.38 * w, y + 0.45 * h, 0.24 * w, 0.25 * h),
        "mouth": (x + 0.30 * w, y + 0.74 * h, 0.40 * w, 0.20 * h),
    }


def _box_point(box: Box | None, relative: Point) -> Point | None:
    if box is None:
        return None
    x, y, w, h = box
    return x + relative[0] * w, y + relative[1] * h


def legacy_reference(
    image_shape: tuple[int, int],
    face: Box | None,
    *,
    parts: Mapping[PartName, tuple[Box, LandmarkSource]] | None = None,
    overrides: Mapping[str, tuple[Point, LandmarkSource]] | None = None,
) -> LegacyReference:
    """Apply MATLAB formulas to Python-coordinate rectangles without adding raster samples."""
    h, w = image_shape
    if min(h, w) <= 0:
        raise ValueError("Image dimensions must be positive.")
    if face is None:
        return LegacyReference(
            tuple(
                LegacyPoint(i, key, None, "unavailable", None)
                for i, key in enumerate(LEGACY_NAMES, 1)
            ),
            (),
        )
    face = clip_bbox_to_image(face, h, w)
    resolved: dict[PartName, tuple[Box | None, LandmarkSource]] = {}
    for key, fallback in legacy_part_boxes(face).items():
        box, source = parts[key] if parts and key in parts else (fallback, "estimated")
        try:
            resolved[key] = clip_bbox_to_image(box, h, w), source
        except BoundingBoxOutsideImageError:
            resolved[key] = None, "unavailable"
    formulas = (
        ("left_eye", (0.5, 0.5)),
        ("right_eye", (0.5, 0.5)),
        ("nose", (0.5, 0.7)),
        ("mouth", (0.5, 0.5)),
        ("mouth", (0.08, 0.5)),
        ("mouth", (0.92, 0.5)),
        (None, (0.5, 1.02)),
        (None, (0.5, 0.12)),
        (None, (0.22, 0.63)),
        (None, (0.78, 0.63)),
    )
    result = []
    for i, ((key, offset), legacy, modern) in enumerate(
        zip(formulas, LEGACY_NAMES, _MODERN_NAMES, strict=True), 1
    ):
        box, source = resolved[key] if key is not None else (face, "estimated")
        formula_xy = _box_point(box, offset)
        xy, source = (
            overrides.get(modern, (formula_xy, source)) if overrides else (formula_xy, source)
        )
        if xy is not None:
            x, y = xy
            if not all(map(math.isfinite, xy)):
                raise ValueError(f"Nonfinite legacy reference point: {legacy}.")
            if not (0 <= x <= w - 1 and 0 <= y <= h - 1):
                xy = None
        result.append(
            LegacyPoint(i, legacy, xy, source if xy is not None else "unavailable", formula_xy)
        )
    return LegacyReference(
        tuple(result), tuple((key, b, src) for key, (b, src) in resolved.items() if b is not None)
    )


def geometry_reference(geometry: FaceGeometry) -> LegacyReference:
    override = {
        key: (xy, geometry.landmark_sources[key])
        for key, xy in geometry.landmarks.items()
        if geometry.landmark_sources[key] == "manual"
        or (
            key in ("left_eye_center", "right_eye_center")
            and geometry.landmark_sources[key] == "detected"
        )
    }
    return legacy_reference(
        geometry.image_shape,
        geometry.bbox,
        parts={
            part.name: (part.box, part.source) for part in geometry.parts if part.box is not None
        },
        overrides=override,
    )
