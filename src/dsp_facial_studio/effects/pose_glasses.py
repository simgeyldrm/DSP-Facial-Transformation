"""Bounded perspective eyewear rasterization and linear-light compositing."""

from __future__ import annotations

import math

import cv2
import numpy as np

from dsp_facial_studio.core.image_io import validate_image
from dsp_facial_studio.vision.head_pose import POSE_POINTS, HeadPose, reference_point

from .catalog import get_glasses_preset
from .color import linear_to_srgb, srgb_to_linear
from .eyewear_mesh import NOSE_CONTACTS, EyewearMesh, eyewear_mesh
from .glasses import GlassesFit, GlassesResult, GlassesSettings

# Coarse opaque forehead/nose/temple surface, using the same canonical head as PnP.
_FACE_TRIANGLE_IDS = (
    (10, 54, 33),
    (10, 33, 168),
    (10, 168, 263),
    # Seal the orbital gaps so the far arm cannot project through a pupil.
    (33, 133, 168),
    (168, 362, 263),
    (10, 263, 284),
    (54, 127, 33),
    (284, 263, 356),
    (127, 234, 33),
    (356, 263, 454),
    (234, 93, 50),
    (454, 280, 323),
    (234, 50, 33),
    (454, 263, 280),
    (33, 50, 133),
    (263, 362, 280),
    (133, 50, 98),
    (362, 327, 280),
    (133, 98, 6),
    (362, 6, 327),
    (168, 133, 6),
    (168, 6, 362),
    (6, 98, 1),
    (6, 1, 327),
)
_FACE = np.array([[reference_point(i) for i in indices] for indices in _FACE_TRIANGLE_IDS])
_CHEEKS = np.array([reference_point(i) for i in (50, 280)])
_KEY = np.array([-0.43, -0.63, -0.646])
_FILL = np.array([0.62, -0.27, -0.736])
_MAX_SUBPIXELS = 1_500_000
_FIXED_SHIFT = 5


def _smooth(values):
    t = np.clip(values, 0, 1)
    return t * t * (3.0 - 2.0 * t)


def _facet_colors(mesh: EyewearMesh, pose: HeadPose):
    """Cull hidden facets and shade the remainder under broad neutral lights."""
    normals = mesh.normals @ pose.rotation.T
    view = -(mesh.faces.mean(axis=1) @ pose.rotation.T + pose.translation)
    view /= np.linalg.norm(view, axis=1, keepdims=True)
    visible = np.sum(view * normals, axis=1) > 0.015
    normals, view = normals[visible], view[visible]
    diffuse = 0.31 + 0.46 * np.maximum(normals @ _KEY, 0) + 0.20 * np.maximum(normals @ _FILL, 0)
    half_key = view + _KEY
    half_fill = view + _FILL
    half_key /= np.linalg.norm(half_key, axis=1, keepdims=True)
    half_fill /= np.linalg.norm(half_fill, axis=1, keepdims=True)
    key = np.maximum(np.sum(normals * half_key, axis=1), 0)
    fill = np.maximum(np.sum(normals * half_fill, axis=1), 0)
    if mesh.metallic:
        specular = (0.40 * key**25 + 0.19 * fill**14)[:, None] * (1.0, 0.91, 0.76)
    else:
        specular = (0.16 * key**26 + 0.057 * fill**12)[:, None] * (0.95, 0.98, 1.0)
    return visible, np.clip(mesh.material[visible] * diffuse[:, None] + specular, 0, 1)


def _temple_matte(image, roi, cheek_pixels, iod):
    """Conservative appearance cue for darker hair behind the front hinges."""
    rgb = image[roi]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    # Measure the darker of two plausible cheek patches to handle side lighting.
    radius = max(2, round(0.07 * iod))
    h, w = image.shape[:2]
    levels = []
    for x, y in np.rint(cheek_pixels).astype(int):
        if not radius <= x < w - radius or not radius <= y < h - radius:
            continue
        patch = image[y - radius : y + radius + 1, x - radius : x + radius + 1]
        levels.append(float(np.median(cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY))))
    if not levels:
        return np.zeros(gray.shape, np.float32)
    gray = cv2.GaussianBlur(gray, (5, 5), 0.82, borderType=cv2.BORDER_REFLECT_101)
    return _smooth((min(levels) - gray - 0.075) / 0.19).astype(np.float32, copy=False)


def _bridge_shadow(roi, pixels, iod, face_support, metallic):
    ys, xs = roi
    y, x = np.ogrid[ys.start : ys.stop, xs.start : xs.stop]
    sigma_x, sigma_y = max(0.6, iod * 0.016), max(0.8, iod * 0.025)
    shadow = np.zeros(face_support.shape, np.float32)
    down = (1.0 if metallic else 1.15) * sigma_y
    for cx, cy in pixels:
        distance = ((x - cx) / sigma_x) ** 2 + ((y - cy - down) / sigma_y) ** 2
        np.maximum(shadow, np.where(distance < 9, np.exp(-0.5 * distance), 0), out=shadow)
    return shadow * face_support * (0.11 if metallic else 0.087)


def _pupils_visible(coverage, roi, eye_corners, *, margin=0.0, checks=None):
    """Refuse placements whose opaque geometry would cross the central pupil."""
    centers = eye_corners.reshape(2, 2, 2).mean(axis=1)
    radius = max(1.0, 0.038 * np.linalg.norm(centers[1] - centers[0])) + margin
    h, w = coverage.shape
    # Measured iris targets are already in the current image, independent
    # of the display smoothing applied to the frame geometry.
    for target in centers if checks is None else checks:
        if target is None:
            continue
        cx, cy = np.asarray(target) - (roi[1].start, roi[0].start)
        x0, x1 = max(0, math.floor(cx - radius)), min(w, math.ceil(cx + radius) + 1)
        y0, y1 = max(0, math.floor(cy - radius)), min(h, math.ceil(cy + radius) + 1)
        if x0 >= x1 or y0 >= y1:
            continue
        yy, xx = np.ogrid[y0:y1, x0:x1]
        core = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius**2
        if np.any(coverage[y0:y1, x0:x1][core] >= 0.50):
            return False
    return True


class _Raster:
    """ROI-limited supersampled inverse depth and premultiplied material."""

    def __init__(self, roi: tuple[slice, slice], samples: int, hair: np.ndarray) -> None:
        ys, xs = roi
        self.origin = np.array([xs.start, ys.start])
        self.samples = samples
        self.size = (xs.stop - xs.start, ys.stop - ys.start)
        shape = (self.size[1] * samples, self.size[0] * samples)
        self.face = np.zeros(shape, np.float32)
        self.surface = np.zeros_like(self.face)
        self.material = np.zeros((*shape, 4), np.float32)
        self.hair = cv2.resize(hair, shape[::-1], interpolation=cv2.INTER_LINEAR)

    def grid(self, xy):
        return (xy - self.origin + 0.5) * self.samples - 0.5

    @staticmethod
    def mask(points, xmin, ymin, shape):
        plane = np.zeros(shape, np.uint8)
        polygon = np.rint((points - (xmin, ymin)) * (1 << _FIXED_SHIFT)).astype(np.int32)
        cv2.fillConvexPoly(plane, polygon, 1, lineType=cv2.LINE_8, shift=_FIXED_SHIFT)
        return plane.view(bool)

    def polygon(self, xy, z):
        points = self.grid(xy)
        low = np.maximum(np.floor(points.min(axis=0)).astype(int), 0)
        high = np.minimum(np.ceil(points.max(axis=0)).astype(int) + 1, self.face.shape[::-1])
        x0, y0 = low
        x1, y1 = high
        if x1 <= x0 or y1 <= y0:
            return None
        # Inverse depth is affine on a planar projected patch. Separate the
        # vertices for wide convex panes, and reject edge-on facets.
        k = len(points) // 3
        a, b = points[k] - points[0], points[2 * k] - points[0]
        determinant = a[0] * b[1] - a[1] * b[0]
        if abs(determinant) < 0.001:
            return None
        za, zb = 1.0 / z[k] - 1.0 / z[0], 1.0 / z[2 * k] - 1.0 / z[0]
        dx = (za * b[1] - zb * a[1]) / determinant
        dy = (a[0] * zb - b[0] * za) / determinant
        mask = self.mask(points, x0, y0, (y1 - y0, x1 - x0))
        invz = (
            dx * (np.arange(x0, x1) - points[0, 0])
            + dy * (np.arange(y0, y1)[:, None] - points[0, 1])
            + 1.0 / z[0]
        )
        return (slice(y0, y1), slice(x0, x1)), mask, invz.astype(np.float32)

    def occlude(self, xy, z):
        projected = self.polygon(xy, z)
        if projected is not None:
            roi, mask, invz = projected
            np.maximum(self.face[roi], invz, out=self.face[roi], where=mask)

    def visible(self, xy, z):
        projected = self.polygon(xy, z)
        if projected is None:
            return None
        roi, mask, invz = projected
        # The small inverse-depth tolerance accommodates canonical nose mismatch.
        visible = mask & (invz > self.surface[roi]) & (invz + 0.00010 >= self.face[roi])
        if not visible.any():
            return None
        return roi, visible, invz

    def paint_solid(self, xy, z, color, rear):
        coverage = self.visible(xy, z)
        if coverage is None:
            return
        roi, visible, invz = coverage
        layer = self.material[roi]
        if rear:
            # Hair only obscures rear temple geometry. Releasing uncovered
            # samples here also keeps an occluded facet from writing z.
            alpha = 1.0 - rear * self.hair[roi]
            visible &= alpha > 0.015
            layer[..., :3][visible] = color * alpha[visible, None]
            layer[..., 3][visible] = alpha[visible]
        else:
            layer[..., :3][visible] = color
            layer[..., 3][visible] = 1.0
        self.surface[roi][visible] = invz[visible]

    def paint_lens(self, xy, z, tint):
        coverage = self.visible(xy[:-1], z[:-1])
        if coverage is None:
            return
        roi, visible, invz = coverage
        coords = self.grid(xy)
        center = coords[-1]
        axes = np.column_stack((coords[0] - center, coords[(len(xy) - 1) // 4] - center))
        if abs(np.linalg.det(axes)) < 0.01:
            return
        y, x = np.nonzero(visible)
        screen = np.column_stack((x + roi[1].start, y + roi[0].start)) - center
        u, v = (screen @ np.linalg.inv(axes).T).T
        radial = np.hypot(u, v)
        edge = _smooth((radial - 0.37) / 0.58)
        # A broad, faint environment reflection lies above the optical center.
        # Its strength vanishes over the central pupil region.
        reflection = (
            0.030 * edge * np.exp(-(((u + 0.20 - 0.35 * v) / 0.83) ** 2) - ((v + 0.63) / 0.37) ** 2)
        )
        absorption = 0.020 + 0.012 * edge
        layer = self.material[roi]
        layer[y, x, :3] = absorption[:, None] * tint + reflection[:, None] * (0.72, 0.80, 0.89)
        layer[y, x, 3] = absorption + reflection
        self.surface[roi][visible] = invz[visible]

    def resolved(self):
        return cv2.resize(self.material, self.size, interpolation=cv2.INTER_AREA)

    def face_coverage(self):
        return cv2.resize(
            (self.face > 0).astype(np.float32), self.size, interpolation=cv2.INTER_AREA
        )


def _fit_roi(points, shape):
    h, w = shape
    x0, y0 = np.maximum(np.floor(points.min(axis=0)) - 1, 0)
    x1, y1 = np.minimum(np.ceil(points.max(axis=0)) + 2, (w, h))
    if x0 >= x1 or y0 >= y1:
        return None, 0
    area = (x1 - x0) * (y1 - y0)
    samples = min(3, math.isqrt(int(_MAX_SUBPIXELS / area)))
    if samples < 2:
        return None, 0
    return (slice(int(y0), int(y1)), slice(int(x0), int(x1))), samples


def render_pose_glasses(
    image: np.ndarray,
    pose: HeadPose | None,
    settings: GlassesSettings,
    *,
    screen_transform: np.ndarray | None = None,
) -> GlassesResult:
    """Render visible eyewear over the original raster without resampling it."""
    if not isinstance(image, np.ndarray) or image.dtype != np.float32:
        raise TypeError("Expected RGB float32.")
    validate_image(image, allow_gray=False, require_unit_range=True)
    out = image.copy()
    alpha = np.zeros(image.shape[:2], dtype=np.float32)
    if not settings.opacity:
        return GlassesResult(out, alpha, None)
    if pose is None or pose.shape != image.shape[:2]:
        return GlassesResult(out, alpha, None, "Glasses pose is unavailable.")
    preset = get_glasses_preset(settings.preset_id)
    mesh = eyewear_mesh(preset, settings.scale)
    visible, colors = _facet_colors(mesh, pose)
    frame_xy, frame_z = pose.project(mesh.faces[visible], screen_transform)
    lens_xy, lens_z = pose.project(mesh.lenses, screen_transform)
    vertices = np.concatenate((frame_xy.reshape(-1, 2), lens_xy.reshape(-1, 2)))
    if not np.isfinite(vertices).all():
        return GlassesResult(out, alpha, None, "Glasses projection is invalid.")
    roi, samples = _fit_roi(vertices, pose.shape)
    if roi is None:
        return GlassesResult(out, alpha, None, "Glasses projection is clipped or too large.")
    lens_centers, _ = pose.project(mesh.centers, screen_transform)
    dx, dy = lens_centers[1] - lens_centers[0]
    iod = math.hypot(dx, dy)
    cheeks, _ = pose.project(_CHEEKS, screen_transform)
    raster = _Raster(roi, samples, _temple_matte(image, roi, cheeks, iod))
    faces, face_depths = pose.project(_FACE, screen_transform)
    for xy, depth in zip(faces, face_depths, strict=True):
        raster.occlude(xy, depth)
    tint = srgb_to_linear(np.array(preset.lens_rgb) * 0.48 + 0.43)
    for xy, depth in zip(lens_xy, lens_z, strict=True):
        raster.paint_lens(xy, depth, tint)
    for xy, depth, color, rear in zip(
        frame_xy, frame_z, colors, mesh.rear_arm[visible], strict=True
    ):
        raster.paint_solid(xy, depth, color, rear)
    layer = raster.resolved()
    eye_corners, _ = pose.project(POSE_POINTS[:4], screen_transform)
    if not _pupils_visible(layer[..., 3], roi, eye_corners, checks=pose.pupil_checks):
        return GlassesResult(
            out, alpha, None, "Glasses would obscure an eye at this view or scale."
        )
    contacts, _ = pose.project(NOSE_CONTACTS, screen_transform)
    shadow = _bridge_shadow(roi, contacts, iod, raster.face_coverage(), mesh.metallic)
    # Resolve material over the shadow before applying the user's blend strength.
    coverage = layer[..., 3]
    weights = settings.opacity * np.minimum(coverage + (1.0 - coverage) * shadow, 1.0)
    active = weights > 0
    if not np.any(active):
        return GlassesResult(out, alpha, None, "Glasses are outside the visible face.")
    alpha[roi] = weights
    source = srgb_to_linear(image[roi][active])
    result = source * (1.0 - weights[active, None]) + settings.opacity * layer[active, :3]
    destination = out[roi]
    destination[active] = linear_to_srgb(np.clip(result, 0.0, 1.0))
    fit = GlassesFit(
        tuple(lens_centers.mean(axis=0)),
        iod / (preset.reference_eyes[1][0] - preset.reference_eyes[0][0]),
        iod,
        math.degrees(math.atan2(dy, dx)),
        ("detected", "detected"),
    )
    return GlassesResult(out, alpha, fit)
