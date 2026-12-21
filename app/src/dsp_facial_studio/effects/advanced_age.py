"""Illustrative aging layers in source working-raster coordinates.

Masks and bounded wrinkle profiles are float32 weights. Color calculations use
linear relative D65 luminance and float64 RGB. Off-support pixels retain sRGB bytes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from dsp_facial_studio.core.image_io import validate_image
from dsp_facial_studio.vision.contracts import FaceGeometry, SegmentationMasks, mask_support_slices

from .age import SkinEffect, _effective_skin, _smoothstep
from .color import linear_luminance, linear_to_srgb, srgb_to_linear
from .contracts import _unit_value
from .hair import HAIR_EXCLUSIONS
from .tint import PROTECTED_CORE_THRESHOLD

GRAY_TARGET_Y = 0.33
GRAY_TONE_FRACTION = 0.08
GRAY_CHROMA_FRACTION = 0.85
WRINKLE_RELATIVE_DROP = 0.16
WRINKLE_MAX_DROP = 0.04


@dataclass(frozen=True)
class AdvancedAgeParams:
    """Independently controlled additions to an illustrative age mode."""

    effect: SkinEffect
    wrinkles: float = 0.0
    hair_gray: float = 0.0
    geometry: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "effect", SkinEffect(self.effect))
        for name in ("wrinkles", "hair_gray", "geometry"):
            object.__setattr__(self, name, _unit_value(getattr(self, name), name))
        if self.effect == SkinEffect.REJUVENATION and (self.wrinkles or self.hair_gray):
            raise ValueError("Wrinkles and hair graying are available in Aging mode.")


@dataclass(frozen=True, eq=False)
class AgeField:
    """Read-only weights over the smallest rectangular support."""

    shape: tuple[int, int]
    bounds: tuple[slice, slice] | None
    weights: np.ndarray | None

    @classmethod
    def from_coverage(cls, coverage: np.ndarray) -> AgeField:
        bounds = mask_support_slices(coverage)
        if bounds is None:
            return cls(coverage.shape, None, None)
        weights = np.array(coverage[bounds], dtype=np.float32, order="C", copy=True)
        weights.setflags(write=False)
        return cls(coverage.shape, bounds, weights)


@dataclass(frozen=True, eq=False)
class AgeLayer:
    image: np.ndarray
    effective_support: np.ndarray


def wrinkle_profile(distance_px: np.ndarray, width_px: float) -> np.ndarray:
    """Unit Gaussian w.r.t. 1/e width, with a smooth tail reaching zero at 3 widths."""
    q = np.abs(distance_px) / width_px
    return np.exp(-(q * q)) * _smoothstep(3.0 - q)


def _wrinkle_curves(u: np.ndarray, v: np.ndarray, width: float, height: float) -> np.ndarray:
    # u/v are fractional coordinates in a roll-aligned face rectangle.
    tau = max(0.65, 0.006 * width)
    field = np.zeros(u.shape, dtype=np.float32)
    lateral = np.exp(-(((u - 0.5) / 0.17) ** 2))
    lateral *= _smoothstep((u - 0.20) / 0.09) * _smoothstep((0.80 - u) / 0.09)
    for i in range(3):
        wave = 0.008 * width * np.sin(u / 0.06 + 1.7 * i)
        band = lateral * wrinkle_profile((v - 0.08 - 0.06 * i) * height - wave, tau)
        np.maximum(field, band, out=field)
    for side in (-1, 1):
        sx, sy = (u - (0.5 + side * 0.10)) * width, (v - 0.63) * height
        dx, dy = side * 0.07 * width, 0.21 * height
        t = np.clip((sx * dx + sy * dy) / (dx * dx + dy * dy), 0.0, 1.0)
        fade = _smoothstep(t / 0.22) * _smoothstep((1.0 - t) / 0.22)
        distance = np.hypot(sx - t * dx, sy - t * dy)
        np.maximum(field, fade * wrinkle_profile(distance, 1.30 * tau), out=field)
    return field


def prepare_wrinkles(geometry: FaceGeometry, masks: SegmentationMasks) -> AgeField:
    """Build only the forehead and paired nasolabial-region signals from MATLAB."""
    if geometry.image_shape != masks.image_shape:
        raise ValueError("Geometry and age masks must match.")
    shape = masks.image_shape
    x, y, width, height = geometry.bbox
    left = geometry.landmarks.get("left_eye_center")
    right = geometry.landmarks.get("right_eye_center")
    roll = geometry.roll_angle_deg
    if (
        left is None
        or right is None
        or min(width, height) < 24
        or not math.isfinite(roll)
        or abs(roll) > 25
        or geometry.landmark_sources.get("left_eye_center") == "unavailable"
        or geometry.landmark_sources.get("right_eye_center") == "unavailable"
    ):
        return AgeField(shape, None, None)
    eyes = np.asarray((left, right))
    h, w = shape
    if not np.all((eyes > 0) & (eyes < (w - 1, h - 1))) or right[0] - left[0] < 3:
        return AgeField(shape, None, None)
    coverage, _, _ = _effective_skin(masks)
    roi = mask_support_slices(coverage)
    if roi is None:
        return AgeField(shape, None, None)
    dy, dx = np.ogrid[roi[0].start : roi[0].stop, roi[1].start : roi[1].stop]
    dx, dy = dx - (x + width / 2), dy - (y + height / 2)
    angle = math.radians(roll)
    cs, sn = math.cos(angle), math.sin(angle)
    u = 0.5 + (dx * cs + dy * sn) / width
    v = 0.5 + (dy * cs - dx * sn) / height
    coverage[roi] *= _wrinkle_curves(u, v, width, height)
    return AgeField.from_coverage(coverage)


def prepare_hair_graying(masks: SegmentationMasks) -> AgeField:
    """Gate the existing soft hair mask with face and feature protection."""
    roi = mask_support_slices(masks.hair)
    if roi is None:
        return AgeField(masks.image_shape, None, None)
    protected = np.maximum.reduce(
        [getattr(masks, name)[roi] for name in (*HAIR_EXCLUSIONS, "face_oval", "eyelids")]
    )
    coverage = np.zeros(masks.image_shape, dtype=np.float32)
    coverage[roi] = masks.hair[roi] * (1.0 - _smoothstep(protected / PROTECTED_CORE_THRESHOLD))
    return AgeField.from_coverage(coverage)


def _render_age_layer(
    image: np.ndarray, field: AgeField, intensity: float, *, gray: bool
) -> AgeLayer:
    strength = _unit_value(intensity, "intensity")
    validate_image(image, allow_gray=False, require_unit_range=True)
    if image.dtype != np.float32 or image.shape[:2] != field.shape:
        raise ValueError("Age field requires a matching float32 RGB image.")
    out = image.copy()
    support = np.zeros(field.shape, dtype=bool)
    if not strength or field.bounds is None:
        return AgeLayer(out, support)
    assert field.weights is not None
    active = field.weights > 0.0
    alpha = field.weights[active].astype(np.float64) * strength
    pixels = srgb_to_linear(image[field.bounds][active])
    y = linear_luminance(pixels)
    if gray:
        # At fixed alpha, Y' retains a positive linear slope with source Y.
        # The neutral blend gives more display lift to dark hair than to highlights.
        moved_y = y + (GRAY_TONE_FRACTION * alpha) * (GRAY_TARGET_Y - y)
        chroma = (pixels - y[:, None]) * (1.0 - GRAY_CHROMA_FRACTION * alpha[:, None])
        limits = np.ones_like(chroma)
        np.divide(1.0 - moved_y[:, None], chroma, out=limits, where=chroma > 0.0)
        np.divide(moved_y[:, None], -chroma, out=limits, where=chroma < 0.0)
        linear = moved_y[:, None] + chroma * np.minimum(1.0, limits.min(axis=1))[:, None]
    else:
        # Shift channels together, limiting at channel headroom to preserve chroma.
        drop = alpha * np.minimum(WRINKLE_RELATIVE_DROP * y, WRINKLE_MAX_DROP)
        linear = pixels - np.minimum(drop, pixels.min(axis=1))[:, None]
    edited = np.any(np.abs(linear - pixels) > 1e-14, axis=1)
    dest = support[field.bounds]
    dest[active] = edited
    out[field.bounds][dest] = linear_to_srgb(np.clip(linear[edited], 0.0, 1.0))
    return AgeLayer(out, support)


def render_wrinkles(image: np.ndarray, field: AgeField, intensity: float) -> AgeLayer:
    return _render_age_layer(image, field, intensity, gray=False)


def render_hair_graying(image: np.ndarray, field: AgeField, intensity: float) -> AgeLayer:
    return _render_age_layer(image, field, intensity, gray=True)
