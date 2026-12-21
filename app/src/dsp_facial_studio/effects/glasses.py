"""Procedural glasses in viewer-relative, zero-based pixel-center coordinates."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real

import numpy as np

from dsp_facial_studio.core.image_io import validate_image
from dsp_facial_studio.vision.contracts import FaceGeometry

from .catalog import GlassesPreset, get_glasses_preset
from .color import linear_to_srgb, srgb_to_linear
from .contracts import _unit_value

_EYE_NAMES = ("left_eye_center", "right_eye_center")
_SUBPIXELS = (-0.375, -0.125, 0.125, 0.375)


@dataclass(frozen=True)
class GlassesSettings:
    """None selects the preset's default. Estimated anchors require opt-in."""

    preset_id: str
    opacity: float | None = None
    scale: float | None = None
    allow_estimated: bool = False

    def __post_init__(self) -> None:
        preset = get_glasses_preset(self.preset_id)
        if type(self.allow_estimated) is not bool:
            raise TypeError("allow_estimated must be a boolean.")
        opacity = preset.default_opacity if self.opacity is None else self.opacity
        scale = preset.default_scale if self.scale is None else self.scale
        object.__setattr__(self, "opacity", _unit_value(opacity, "opacity"))
        object.__setattr__(self, "scale", preset.validate_scale(scale))


@dataclass(frozen=True)
class EyeAnchors:
    left: tuple[float, float]
    right: tuple[float, float]
    provenance: tuple[str, str]
    confidence: float

    @classmethod
    def from_geometry(cls, geometry: FaceGeometry | None) -> EyeAnchors | None:
        if geometry is None or any(name not in geometry.landmarks for name in _EYE_NAMES):
            return None
        points = tuple(geometry.landmarks[name] for name in _EYE_NAMES)
        sources = tuple(geometry.landmark_sources.get(name, "unavailable") for name in _EYE_NAMES)
        return cls(*points, sources, geometry.confidence)


@dataclass(frozen=True)
class GlassesFit:
    midpoint: tuple[float, float]
    scale_px: float
    interocular_px: float
    roll_deg: float
    provenance: tuple[str, str]


@dataclass(frozen=True, eq=False)
class GlassesResult:
    image: np.ndarray
    alpha: np.ndarray
    fit: GlassesFit | None
    warning: str | None = None
    renderer: str | None = None


def _fit(
    anchors: EyeAnchors | None,
    shape: tuple[int, int],
    preset: GlassesPreset,
    settings: GlassesSettings,
) -> tuple[GlassesFit | None, str | None]:
    if not isinstance(anchors, EyeAnchors):
        return None, "Glasses require two usable eye anchors."
    try:
        points = np.asarray((anchors.left, anchors.right), dtype=np.float64)
    except (TypeError, ValueError):
        return None, "Invalid eye anchor coordinates."
    if points.shape != (2, 2) or not np.isfinite(points).all():
        return None, "Invalid eye anchor coordinates."
    h, w = shape
    # Phase 2 clips unseen points to the image boundary. A center exactly on
    # that boundary is ambiguous, so only the frame, not an anchor, may clip.
    if np.any(points <= 0) or np.any(points >= (w - 1, h - 1)):
        return None, "Both eye anchors must be inside the visible image."
    dx, dy = points[1] - points[0]
    iod = float(math.hypot(dx, dy))
    if dx < 0 or iod < 4:
        return None, "Eye anchors must follow viewer-relative order and be at least 4 px apart."
    evidence = anchors.provenance
    if (
        not isinstance(evidence, tuple)
        or len(evidence) != 2
        or any(source not in ("manual", "detected", "estimated") for source in evidence)
        or isinstance(anchors.confidence, bool)
        or not isinstance(anchors.confidence, Real)
        or not math.isfinite(anchors.confidence)
        or not 0 <= anchors.confidence <= 1
        or (evidence != ("manual", "manual") and anchors.confidence < 0.35)
    ):
        return None, "Eye anchor provenance or confidence is insufficient."
    estimated = "estimated" in evidence
    if estimated and not settings.allow_estimated:
        return None, "Estimated eye anchors require explicit opt-in for glasses."
    a, b = preset.reference_eyes
    assert settings.scale is not None
    return GlassesFit(
        tuple(float(v) for v in points.mean(axis=0)),
        iod * settings.scale / (b[0] - a[0]),
        iod,
        math.degrees(math.atan2(dy, dx)),
        evidence,
    ), "Glasses use estimated eye anchors." if estimated else None


def _segment_band(x, y, a, b, radius):
    vx, vy = b[0] - a[0], b[1] - a[1]
    projection = np.clip(((x - a[0]) * vx + (y - a[1]) * vy) / (vx * vx + vy * vy), 0, 1)
    return (x - a[0] - vx * projection) ** 2 + (y - a[1] - vy * projection) ** 2 <= radius**2


def _layers(x, y, preset):
    """Classify each subpixel as frame, transmissive lens, or background."""
    a, b = preset.reference_eyes
    rx, ry = preset.lens_radii
    rim = preset.rim
    frame = np.zeros(x.shape, dtype=bool)
    lens = np.zeros_like(frame)
    for cx, cy in (a, b):
        outer = ((x - cx) / (rx + rim)) ** 2 + ((y - cy) / (ry + rim)) ** 2 <= 1
        inner = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 < 1
        frame |= outer & ~inner
        lens |= inner
    cx, cy = a
    right = b[0]
    level = cy - 0.34 * ry
    inward = (rx + 0.5 * rim) * math.sqrt(1 - 0.34**2)
    frame |= _segment_band(x, y, (cx + inward, level), (right - inward, level), rim * 0.55)
    for eye, sign in ((cx, -1), (right, 1)):
        start = eye + sign * inward
        end = eye + sign * (rx + preset.temple_length)
        frame |= _segment_band(x, y, (start, level), (end, level - 0.23 * ry), rim * 0.55)
    return frame, lens & ~frame


def _coverage(preset, fit, shape):
    left, right = preset.reference_eyes
    rx, ry = preset.lens_radii
    pivot_x = (left[0] + right[0]) / 2
    pivot_y = left[1]
    cx, cy = fit.midpoint
    theta = math.radians(fit.roll_deg)
    ux, uy = math.cos(theta), math.sin(theta)
    width = (right[0] - left[0]) / 2 + rx + preset.temple_length + preset.rim
    height = ry + preset.rim
    margin_x = fit.scale_px * (abs(ux) * width + abs(uy) * height) + 0.5
    margin_y = fit.scale_px * (abs(uy) * width + abs(ux) * height) + 0.5
    h, w = shape
    roi = (
        slice(max(0, math.floor(cy - margin_y)), min(h, math.ceil(cy + margin_y) + 1)),
        slice(max(0, math.floor(cx - margin_x)), min(w, math.ceil(cx + margin_x) + 1)),
    )
    xs = np.arange(roi[1].start, roi[1].stop, dtype=np.float64)[None, :] - cx
    ys = np.arange(roi[0].start, roi[0].stop, dtype=np.float64)[:, None] - cy
    x = (ux * xs + uy * ys) / fit.scale_px + pivot_x
    y = (-uy * xs + ux * ys) / fit.scale_px + pivot_y
    # Integrate material alpha and color on a fixed 4×4 grid. This is area
    # sampling of premultiplied material, with no RGB from transparent samples.
    frame = np.zeros(x.shape)
    lens = np.zeros_like(frame)
    for j in _SUBPIXELS:
        for i in _SUBPIXELS:
            frame_sample, lens_sample = _layers(
                x + (ux * i + uy * j) / fit.scale_px,
                y + (-uy * i + ux * j) / fit.scale_px,
                preset,
            )
            frame += frame_sample
            lens += lens_sample
    return roi, frame / 16.0, lens / 16.0


def render_glasses(
    image: np.ndarray, anchors: EyeAnchors | None, settings: GlassesSettings
) -> GlassesResult:
    """Area-sample a procedural frame and lens, then blend in linear RGB."""
    if not isinstance(image, np.ndarray) or image.dtype != np.float32:
        raise TypeError("Expected RGB float32.")
    validate_image(image, allow_gray=False, require_unit_range=True)
    if not isinstance(settings, GlassesSettings):
        raise TypeError("Expected GlassesSettings.")
    out = image.copy()
    alpha = np.zeros(image.shape[:2], dtype=np.float32)
    if settings.opacity == 0:
        return GlassesResult(out, alpha, None)
    preset = get_glasses_preset(settings.preset_id)
    fit, warning = _fit(anchors, image.shape[:2], preset, settings)
    if fit is None:
        return GlassesResult(out, alpha, None, warning)
    roi, frame, lens = _coverage(preset, fit, image.shape[:2])
    frame *= settings.opacity
    lens *= settings.opacity * preset.lens_opacity
    weights = frame + lens
    active = weights > 0
    alpha[roi] = weights
    frame_color = srgb_to_linear(preset.frame_rgb)
    lens_color = srgb_to_linear(preset.lens_rgb)
    premultiplied = frame[active, None] * frame_color + lens[active, None] * lens_color
    background = srgb_to_linear(image[roi][active])
    straight = background * (1.0 - weights[active, None]) + premultiplied
    out[roi][active] = linear_to_srgb(np.clip(straight, 0.0, 1.0))
    return GlassesResult(out, alpha, fit, warning)
