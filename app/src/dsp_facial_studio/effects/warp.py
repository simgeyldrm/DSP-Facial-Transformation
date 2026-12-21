"""Compact inverse maps in Phase 2 pixel-center coordinates (x right, y down).

Each primitive maps the coordinates after its edit to the coordinates before it.
RGB uses one linear-light bilinear gather over the composed map's active region.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Real

import cv2
import numpy as np

from dsp_facial_studio.core.image_io import validate_image
from dsp_facial_studio.vision.contracts import mask_support_slices, validate_mask

from .color import linear_to_srgb, srgb_to_linear
from .contracts import _unit_value

MIN_RADIUS = 3.0
MAX_TRANSLATION = 0.25  # fraction of support radius
MAX_RADIAL = 0.35
MIN_JACOBIAN = 0.30
MAX_JACOBIAN = 2.50
_POINT_TOLERANCE = 1e-8


class UnsafeWarpError(ValueError):
    """A warp failed a displacement, boundary or deformation safety check."""


def _scalar(value: Real, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number.")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite.")
    return float(value)


def _vector(value: Sequence[Real], name: str) -> tuple[float, float]:
    x, y = value
    return _scalar(x, name), _scalar(y, name)


@dataclass(frozen=True)
class WarpPrimitive:
    """One translation or signed radial adjustment, with unit intensity.

    Positive radial strength magnifies. Translation gives the intended forward
    direction. Radius and displacement are in working-image pixels.
    """

    center: tuple[float, float]
    radius: float
    displacement: tuple[float, float] = (0.0, 0.0)
    radial: float = 0.0
    intensity: float = 1.0

    def __post_init__(self) -> None:
        center = _vector(self.center, "center")
        radius = _scalar(self.radius, "radius")
        displacement = _vector(self.displacement, "displacement")
        radial = _scalar(self.radial, "radial")
        if radius < MIN_RADIUS:
            raise ValueError(f"Radius must be at least {MIN_RADIUS} pixels.")
        if math.hypot(*displacement) > MAX_TRANSLATION * radius:
            raise ValueError(f"Displacement must be within {MAX_TRANSLATION} times the radius.")
        if abs(radial) > MAX_RADIAL:
            raise ValueError(f"Radial strength must be within +/-{MAX_RADIAL}.")
        if radial and displacement != (0.0, 0.0):
            raise ValueError("Choose directional displacement or radial strength per primitive.")
        object.__setattr__(self, "center", center)
        object.__setattr__(self, "radius", radius)
        object.__setattr__(self, "displacement", displacement)
        object.__setattr__(self, "radial", radial)
        object.__setattr__(self, "intensity", _unit_value(self.intensity, "intensity"))

    @property
    def max_displacement_bound(self) -> float:
        # max t*(1-t*t)**2 on [0, 1], attained at t=1/sqrt(5)
        radial_bound = abs(self.radial) * self.radius * 16 / (25 * math.sqrt(5))
        return self.intensity * (math.hypot(*self.displacement) + radial_bound)


def _shape(shape: tuple[int, int]) -> tuple[int, int]:
    h, w = shape
    if any(isinstance(n, bool) or not isinstance(n, (int, np.integer)) for n in (h, w)):
        raise TypeError("Warp image dimensions must be integers.")
    if not 2 <= h < 32767 or not 2 <= w < 32767:
        raise ValueError("Warp image dimensions must be in [2, 32766] for OpenCV remap.")
    return int(h), int(w)


def _identity_grid(roi: tuple[slice, slice]) -> tuple[np.ndarray, np.ndarray]:
    rows, cols = roi
    ys = np.arange(rows.start, rows.stop, dtype=np.float32)
    xs = np.arange(cols.start, cols.stop, dtype=np.float32)
    return np.meshgrid(xs, ys)


def identity_map(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Return float32 (source_x, source_y) identity grids of shape (H, W)."""
    h, w = _shape(shape)
    return _identity_grid((slice(0, h), slice(0, w)))


def _smooth_edge(distance: np.ndarray, width: float) -> np.ndarray:
    t = np.clip(distance / width, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _inverse_coordinates(
    x: np.ndarray,
    y: np.ndarray,
    primitive: WarpPrimitive,
    shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    h, w = shape
    cx, cy = primitive.center
    radius = primitive.radius
    dx, dy = x - cx, y - cy
    weight = np.maximum(0.0, 1.0 - (dx / radius) ** 2 - (dy / radius) ** 2)
    weight = weight * weight * primitive.intensity
    band = 2 * radius
    if cx < band + radius:
        weight *= _smooth_edge(x, band)
    if w - 1 - cx < band + radius:
        weight *= _smooth_edge(w - 1 - x, band)
    if cy < band + radius:
        weight *= _smooth_edge(y, band)
    if h - 1 - cy < band + radius:
        weight *= _smooth_edge(h - 1 - y, band)
    if primitive.radial:
        return x - dx * (primitive.radial * weight), y - dy * (primitive.radial * weight)
    tx, ty = primitive.displacement
    return x - tx * weight, y - ty * weight


def _forward_primitive(
    points: np.ndarray, primitive: WarpPrimitive, shape: tuple[int, int]
) -> np.ndarray:
    # Solve S(p) = a by fixed-point iteration p <- a + (p - S(p)).
    estimate = points.copy()
    for _ in range(96):
        sx, sy = _inverse_coordinates(estimate[:, 0], estimate[:, 1], primitive, shape)
        residual = points - np.column_stack((sx, sy))
        if np.max(np.abs(residual), initial=0.0) <= _POINT_TOLERANCE:
            return estimate
        estimate += residual
    raise UnsafeWarpError("Landmark transport did not converge.")


@dataclass(frozen=True)
class PreparedInverseMap:
    shape: tuple[int, int]
    primitives: tuple[WarpPrimitive, ...]
    roi: tuple[slice, slice]
    displacement_limit: float


def prepare_inverse_map(
    shape: tuple[int, int],
    primitives: Sequence[WarpPrimitive],
    *,
    displacement_limit: float | None = None,
) -> PreparedInverseMap:
    """Validate map inputs and compute a conservative destination rectangle."""
    h, w = _shape(shape)
    if displacement_limit is None:
        displacement_limit = math.hypot(w - 1, h - 1)
    displacement_limit = _scalar(displacement_limit, "displacement_limit")
    if displacement_limit <= 0:
        raise ValueError("Displacement limit must be positive.")
    active = []
    for primitive in primitives:
        if not isinstance(primitive, WarpPrimitive):
            raise TypeError("Expected WarpPrimitive instances.")
        x, y = primitive.center
        if not (0 <= x <= w - 1 and 0 <= y <= h - 1):
            raise ValueError("Warp center is outside the image.")
        if primitive.radius > 2 * max(h, w):
            raise ValueError("Warp radius exceeds twice the largest image dimension.")
        if primitive.max_displacement_bound:
            active.append(primitive)
    if active:
        # The backward evaluation can enter a later support through another
        # field's displacement. Include a conservative displacement and cell halo.
        pad = math.ceil(sum(p.max_displacement_bound for p in active)) + 1
        x0 = max(0, math.floor(min(p.center[0] - p.radius for p in active)) - pad)
        x1 = min(w, math.ceil(max(p.center[0] + p.radius for p in active)) + pad + 1)
        y0 = max(0, math.floor(min(p.center[1] - p.radius for p in active)) - pad)
        y1 = min(h, math.ceil(max(p.center[1] + p.radius for p in active)) + pad + 1)
    else:
        x0 = x1 = y0 = y1 = 0
    return PreparedInverseMap(
        (h, w), tuple(active), (slice(y0, y1), slice(x0, x1)), displacement_limit
    )


def _cell_determinants(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extrema of each bilinear interpolation cell's Jacobian determinant."""
    hx, hy = np.diff(x, axis=1), np.diff(y, axis=1)
    vx, vy = np.diff(x, axis=0), np.diff(y, axis=0)
    top_left = hx[:-1] * vy[:, :-1] - hy[:-1] * vx[:, :-1]
    top_right = hx[:-1] * vy[:, 1:] - hy[:-1] * vx[:, 1:]
    bottom_left = hx[1:] * vy[:, :-1] - hy[1:] * vx[:, :-1]
    bottom_right = hx[1:] * vy[:, 1:] - hy[1:] * vx[:, 1:]
    corners = top_left, top_right, bottom_left, bottom_right
    return np.minimum.reduce(corners), np.maximum.reduce(corners)


@dataclass(frozen=True, eq=False)
class InverseWarp:
    """A validated inverse map stored in its image-space ROI, identity elsewhere.

    Determinant arrays describe cells (between pixel centers) in the ROI.
    Public arrays are read-only. Use compose_inverse_map to construct a plan.
    """

    shape: tuple[int, int]
    primitives: tuple[WarpPrimitive, ...]
    roi: tuple[slice, slice]
    source_x: np.ndarray
    source_y: np.ndarray
    support: np.ndarray
    displacement: np.ndarray
    jacobian_min: np.ndarray
    jacobian_max: np.ndarray

    def transform_points(self, points: np.ndarray) -> np.ndarray:
        """Transport source landmarks/contours forward by solving each primitive."""
        array = np.asarray(points, dtype=np.float64)
        h, w = self.shape
        if array.ndim != 2 or array.shape[1] != 2 or not np.all(np.isfinite(array)):
            raise ValueError("Expected finite (N, 2) source points.")
        if np.any((array < 0) | (array > (w - 1, h - 1))):
            raise ValueError("Source points are outside the image.")
        result = _transport(array, self.primitives, self.shape)
        if np.any(
            (result < -_POINT_TOLERANCE)
            | (result > (w - 1 + _POINT_TOLERANCE, h - 1 + _POINT_TOLERANCE))
        ):
            raise UnsafeWarpError("Transported points left the image.")
        return np.clip(result, 0, (w - 1, h - 1))

    def source_points(self, points: np.ndarray) -> np.ndarray:
        """Evaluate the analytic composed backward map at output points."""
        result = np.asarray(points, dtype=np.float64)
        if result.ndim != 2 or result.shape[1] != 2 or not np.all(np.isfinite(result)):
            raise ValueError("Expected finite (N, 2) output points.")
        x, y = result.T
        for primitive in reversed(self.primitives):
            x, y = _inverse_coordinates(x, y, primitive, self.shape)
        return np.column_stack((x, y))


def _transport(
    points: np.ndarray, primitives: Sequence[WarpPrimitive], shape: tuple[int, int]
) -> np.ndarray:
    result = points.copy()
    for primitive in primitives:
        result = _forward_primitive(result, primitive, shape)
    return result


def compose_inverse_map(inputs: PreparedInverseMap) -> InverseWarp:
    """Compose inverse fields in reverse edit order and reject unsafe maps."""
    x, y = _identity_grid(inputs.roi)
    sx, sy = x, y
    for primitive in reversed(inputs.primitives):
        sx, sy = _inverse_coordinates(sx, sy, primitive, inputs.shape)
    sx, sy = sx.astype(np.float32, copy=False), sy.astype(np.float32, copy=False)
    h, w = inputs.shape
    if not np.isfinite(sx).all() or not np.isfinite(sy).all():
        raise UnsafeWarpError("Non-finite inverse map.")
    if np.any((sx < 0) | (sx > w - 1) | (sy < 0) | (sy > h - 1)):
        raise UnsafeWarpError("Inverse map would sample outside the image.")
    displacement = np.hypot(sx - x, sy - y)
    if displacement.max(initial=0) > inputs.displacement_limit:
        raise UnsafeWarpError("Composed displacement exceeds its limit.")
    minimum, maximum = _cell_determinants(sx, sy)
    if minimum.min(initial=1) < MIN_JACOBIAN or maximum.max(initial=1) > MAX_JACOBIAN:
        raise UnsafeWarpError("Composed cell Jacobian is outside the safety range.")
    support = (sx != x) | (sy != y)
    arrays = (sx, sy, support, displacement, minimum, maximum)
    for array in arrays:
        array.setflags(write=False)
    return InverseWarp(inputs.shape, inputs.primitives, inputs.roi, *arrays)


def _sampling_roi(
    warp: InverseWarp, active: tuple[slice, slice]
) -> tuple[tuple[slice, slice], np.ndarray, np.ndarray]:
    # Source rectangle includes both bilinear neighbors of every touched sample.
    x, y = warp.source_x[active], warp.source_y[active]
    col = math.floor(float(x.min()))
    row = math.floor(float(y.min()))
    h, w = warp.shape
    source = (
        slice(row, min(h, math.floor(float(y.max())) + 2)),
        slice(col, min(w, math.floor(float(x.max())) + 2)),
    )
    return source, x - col, y - row


def _apply_bilinear(image: np.ndarray, warp: InverseWarp, *, rgb: bool) -> np.ndarray:
    out = image.copy()
    active = mask_support_slices(warp.support)
    if active is None:
        return out
    source, x, y = _sampling_roi(warp, active)
    data = image[source]
    if rgb:
        data = srgb_to_linear(data).astype(np.float32)
    gathered = cv2.remap(data, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    changed = warp.support[active]
    values = gathered[changed]
    if rgb:
        values = linear_to_srgb(np.clip(values, 0.0, 1.0))
    # Preserve representable source samples at exact integer coordinates too.
    integer = changed & (x == np.floor(x)) & (y == np.floor(y))
    values[integer[changed]] = image[source][y[integer].astype(int), x[integer].astype(int)]
    out[warp.roi][active][changed] = values
    return out


def resample_rgb(image: np.ndarray, warp: InverseWarp) -> np.ndarray:
    """Return owned sRGB float32, with one RGB gather or zero for identity."""
    validate_image(image, allow_gray=False, require_unit_range=True)
    if image.dtype != np.float32 or image.shape[:2] != warp.shape:
        raise ValueError("Expected RGB float32 with the same shape as the inverse map.")
    return _apply_bilinear(image, warp, rgb=True)


def resample_soft_mask(mask: np.ndarray, warp: InverseWarp) -> np.ndarray:
    """Transport float32 coverage through the same map with bilinear weights."""
    mask = validate_mask(mask, warp.shape, "warp source coverage")
    return _apply_bilinear(mask, warp, rgb=False)


def resample_labels(labels: np.ndarray, warp: InverseWarp) -> np.ndarray:
    """Transport integer/bool labels by nearest pixel, with half ties upward."""
    if labels.shape != warp.shape or labels.dtype.kind not in "iub":
        raise ValueError("Expected a map-sized integer or boolean label raster.")
    out = labels.copy()
    changed = warp.support
    x = np.floor(warp.source_x[changed].astype(np.float64) + 0.5).astype(np.intp)
    y = np.floor(warp.source_y[changed].astype(np.float64) + 0.5).astype(np.intp)
    out[warp.roi][changed] = labels[y, x]
    return out
