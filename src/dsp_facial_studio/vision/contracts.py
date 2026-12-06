"""Data contracts and abstract provider interfaces for facial geometry and segmentation.

Coordinate, Anatomy & Representation Conventions
----------------------------------------------
1. **Image Coordinates (Pixel-Center Convention):**
   - Coordinates are stored in image-space pixels ``(x, y)`` as ``float32``.
   - ``(0.0, 0.0)`` is the top-left pixel center; valid pixel coordinates are
     bounded to ``[0.0, W - 1.0]`` horizontally and ``[0.0, H - 1.0]`` vertically.
   - ``to_normalized()`` converts image coordinates to ``[0.0, 1.0]`` via
     ``x_norm = x / W`` and ``y_norm = y / H`` (with bounding box ``(x/W, y/H, w/W, h/H)``).
2. **Bounding Boxes:**
   - Represented as ``(x, y, w, h)`` in image pixels (top-left corner ``(x, y)``,
     width ``w > 0``, height ``h > 0``), clipped strictly to ``[0, W] x [0, H]``.
3. **Left / Right Anatomical Convention:**
   - All named fields use **image/viewer perspective** for consistency across
     detectors and legacy MATLAB references: ``left_*`` lies on the viewer's left
     (smaller ``x``), and ``right_*`` lies on the viewer's right (larger ``x``).
   - Note that in unmirrored portraits, ``left_eye`` corresponds to the subject's
     anatomical right eye and ``right_eye`` corresponds to the subject's
     anatomical left eye.
4. **Canonical Segmentation Masks:**
   - Every mask is a contiguous ``numpy.ndarray`` of shape ``(H, W)``,
     ``dtype=np.float32``, finite, and strictly bounded to ``[0.0, 1.0]``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

Point = tuple[float, float]
Box = tuple[float, float, float, float]
LandmarkSource = Literal["detected", "heuristic", "estimated", "manual", "unavailable"]
PartName = Literal["left_eye", "right_eye", "nose", "mouth"]


@dataclass(frozen=True)
class PartLocation:
    """An image-based part box or its failure reason, with source-space ROI diagnostics."""

    name: PartName
    box: Box | None
    source: LandmarkSource
    search: Box | None = None
    candidates: tuple[Box, ...] = ()
    reason: str = ""


CANONICAL_LANDMARK_NAMES: tuple[str, ...] = (
    "left_eye_center",
    "right_eye_center",
    "left_eyebrow_center",
    "right_eyebrow_center",
    "nose_tip",
    "mouth_center",
    "mouth_left",
    "mouth_right",
    "chin",
    "forehead",
    "left_cheek",
    "right_cheek",
)

CANONICAL_MASK_NAMES: tuple[str, ...] = (
    "face_oval",
    "skin",
    "outer_lips",
    "inner_mouth_exclusion",
    "eyes",
    "eyelids",
    "eyebrows",
    "cheeks",
    "hair",
)


class BoundingBoxOutsideImageError(ValueError):
    """Raised when a positive-area box has no intersection with the image."""


def clip_bbox_to_image(
    bbox: tuple[float, float, float, float],
    height: int,
    width: int,
) -> tuple[float, float, float, float]:
    """Intersect an ``(x, y, w, h)`` box with the image, rejecting zero-area intersections."""
    if height <= 0 or width <= 0:
        raise ValueError(f"Image dimensions must be positive, got ({height}, {width}).")
    x, y, w, h = (float(v) for v in bbox)
    if not all(np.isfinite([x, y, w, h])):
        raise ValueError(f"Bounding box contains non-finite values: {bbox}.")
    if w <= 0.0 or h <= 0.0:
        raise ValueError(f"Bounding box width and height must be > 0, got {bbox}.")
    x1, y1 = max(x, 0.0), max(y, 0.0)
    x2, y2 = min(x + w, float(width)), min(y + h, float(height))
    if x2 <= x1 or y2 <= y1:
        raise BoundingBoxOutsideImageError(f"Bounding box does not overlap the image: {bbox}.")
    return (x1, y1, x2 - x1, y2 - y1)


def clip_point_to_image(
    point: tuple[float, float],
    height: int,
    width: int,
) -> tuple[float, float]:
    """Clamp an ``(x, y)`` coordinate to ``[0.0, width - 1.0] x [0.0, height - 1.0]``."""
    x, y = float(point[0]), float(point[1])
    if not (np.isfinite(x) and np.isfinite(y)):
        raise ValueError(f"Point contains non-finite values: {point}.")
    return (
        min(max(x, 0.0), float(width - 1)),
        min(max(y, 0.0), float(height - 1)),
    )


def clip_contour_to_image(contour: np.ndarray, height: int, width: int) -> np.ndarray:
    """Validate and clip an ``(N, 2)`` contour array to image bounds as float32."""
    arr = np.asarray(contour, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] == 0:
        raise ValueError(f"Expected non-empty (N, 2) contour, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Contour contains non-finite values.")
    clipped = arr.copy()
    clipped[:, 0] = np.clip(clipped[:, 0], 0.0, float(width - 1))
    clipped[:, 1] = np.clip(clipped[:, 1], 0.0, float(height - 1))
    return np.ascontiguousarray(clipped, dtype=np.float32)


@dataclass(frozen=True)
class FaceGeometry:
    """Structured facial bounding box, named landmarks, contours, and provenance."""

    image_shape: tuple[int, int]
    bbox: tuple[float, float, float, float]
    all_bboxes: tuple[tuple[float, float, float, float], ...]
    landmarks: dict[str, tuple[float, float]]
    landmark_sources: dict[str, LandmarkSource]
    contours: dict[str, np.ndarray]
    interocular_distance: float
    roll_angle_deg: float
    provider_name: str
    confidence: float
    is_estimated: bool
    dense_landmarks: np.ndarray | None = None
    warnings: tuple[str, ...] = field(default_factory=tuple)
    parts: tuple[PartLocation, ...] = ()

    def __post_init__(self) -> None:
        height, width = self.image_shape
        if height <= 0 or width <= 0:
            raise ValueError(f"image_shape must be positive, got {self.image_shape}.")
        if not (0.0 <= self.confidence <= 1.0) or not np.isfinite(self.confidence):
            raise ValueError(f"confidence must be in [0.0, 1.0], got {self.confidence}.")
        if self.interocular_distance < 0.0 or not np.isfinite(self.interocular_distance):
            raise ValueError(
                f"interocular_distance must be >= 0 and finite, got {self.interocular_distance}."
            )
        clipped_box = clip_bbox_to_image(self.bbox, height, width)
        object.__setattr__(self, "bbox", clipped_box)

        clipped_all = tuple(clip_bbox_to_image(b, height, width) for b in self.all_bboxes)
        object.__setattr__(self, "all_bboxes", clipped_all)

        clipped_landmarks = {
            name: clip_point_to_image(pt, height, width) for name, pt in self.landmarks.items()
        }
        object.__setattr__(self, "landmarks", clipped_landmarks)

        for name in self.landmarks:
            if name not in self.landmark_sources:
                raise ValueError(f"Missing landmark_sources provenance for '{name}'.")

        clipped_contours = {
            name: clip_contour_to_image(pts, height, width) for name, pts in self.contours.items()
        }
        object.__setattr__(self, "contours", clipped_contours)

        if self.dense_landmarks is not None:
            dense = np.asarray(self.dense_landmarks, dtype=np.float32)
            if dense.ndim != 2 or dense.shape[1] not in (2, 3):
                raise ValueError(f"dense_landmarks must have shape (N, 2|3), got {dense.shape}.")
            if not np.all(np.isfinite(dense)):
                raise ValueError("dense_landmarks contains non-finite values.")
            dense_c = dense.copy()
            dense_c[:, 0] = np.clip(dense_c[:, 0], 0.0, float(width - 1))
            dense_c[:, 1] = np.clip(dense_c[:, 1], 0.0, float(height - 1))
            object.__setattr__(self, "dense_landmarks", np.ascontiguousarray(dense_c))

    def to_normalized(self) -> dict[str, Any]:
        """Return image-normalized [0.0, 1.0] coordinates for bbox, landmarks, and contours."""
        height, width = self.image_shape
        w_f = float(width)
        h_f = float(height)
        x, y, w, h = self.bbox
        return {
            "bbox": (x / w_f, y / h_f, w / w_f, h / h_f),
            "landmarks": {k: (pt[0] / w_f, pt[1] / h_f) for k, pt in self.landmarks.items()},
            "contours": {
                k: np.column_stack([pts[:, 0] / w_f, pts[:, 1] / h_f]).astype(np.float32)
                for k, pts in self.contours.items()
            },
        }


def validate_mask(mask: np.ndarray, expected_shape: tuple[int, int], name: str) -> np.ndarray:
    """Validate canonical mask contract: (H, W), float32, finite, in [0.0, 1.0]."""
    if not isinstance(mask, np.ndarray):
        raise TypeError(f"Mask '{name}' must be a numpy.ndarray, got {type(mask).__name__}.")
    if mask.shape != expected_shape:
        raise ValueError(
            f"Mask '{name}' shape mismatch: expected {expected_shape}, got {mask.shape}."
        )
    if mask.dtype != np.float32:
        raise TypeError(f"Mask '{name}' must have dtype float32, got {mask.dtype}.")
    if not np.all(np.isfinite(mask)):
        raise ValueError(f"Mask '{name}' contains non-finite values.")
    min_val = float(np.min(mask))
    max_val = float(np.max(mask))
    if min_val < 0.0 or max_val > 1.0:
        raise ValueError(
            f"Mask '{name}' values must lie in [0.0, 1.0], got [{min_val}, {max_val}]."
        )
    return np.ascontiguousarray(mask, dtype=np.float32)


def mask_support_slices(mask: np.ndarray, *, pad: int = 0) -> tuple[slice, slice] | None:
    """Return the bounds of the nonzero pixels, with padding clipped to the mask."""
    rows = np.flatnonzero(mask.any(axis=1))
    if rows.size == 0:
        return None
    columns = np.flatnonzero(mask.any(axis=0))
    height, width = mask.shape
    return (
        slice(max(0, int(rows[0]) - pad), min(height, int(rows[-1]) + pad + 1)),
        slice(max(0, int(columns[0]) - pad), min(width, int(columns[-1]) + pad + 1)),
    )


@dataclass(frozen=True)
class SegmentationMasks:
    """Canonical soft facial and hair region masks in float32 [0.0, 1.0]."""

    image_shape: tuple[int, int]
    face_oval: np.ndarray
    skin: np.ndarray
    outer_lips: np.ndarray
    inner_mouth_exclusion: np.ndarray
    eyes: np.ndarray
    eyelids: np.ndarray
    eyebrows: np.ndarray
    cheeks: np.ndarray
    hair: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        height, width = self.image_shape
        if height <= 0 or width <= 0:
            raise ValueError(f"image_shape must be positive, got {self.image_shape}.")
        for name in CANONICAL_MASK_NAMES:
            validated = validate_mask(getattr(self, name), self.image_shape, name)
            object.__setattr__(self, name, validated)

    def as_dict(self) -> dict[str, np.ndarray]:
        """Return mapping from canonical mask name to (H, W) float32 array."""
        return {name: getattr(self, name) for name in CANONICAL_MASK_NAMES}


class GeometryProvider(ABC):
    """Abstract interface for persistent facial detection & landmark providers."""

    name: str
    is_ml: bool

    @abstractmethod
    def detect(
        self,
        img_rgb: np.ndarray,
        *,
        manual_box: tuple[float, float, float, float] | None = None,
    ) -> FaceGeometry | None:
        """Detect primary face geometry or return None when no face is found."""

    def close(self) -> None:  # noqa: B027
        """Release underlying native/inference resources."""

    def __enter__(self) -> GeometryProvider:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()


class SegmentationProvider(ABC):
    """Abstract interface for facial and hair segmentation providers."""

    name: str
    is_ml: bool

    @abstractmethod
    def segment(self, img_rgb: np.ndarray, geometry: FaceGeometry) -> SegmentationMasks:
        """Compute canonical soft masks constrained by facial geometry."""
