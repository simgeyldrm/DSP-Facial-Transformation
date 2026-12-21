"""Deterministic, provider-independent facial cues using compact inverse warps."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from dsp_facial_studio.core.image_io import validate_image
from dsp_facial_studio.vision.contracts import FaceGeometry

from .age import SkinEffect
from .contracts import _unit_value
from .warp import (
    MAX_TRANSLATION,
    MIN_RADIUS,
    InverseWarp,
    PreparedInverseMap,
    WarpPrimitive,
    _transport,
    compose_inverse_map,
    prepare_inverse_map,
    resample_rgb,
)


class GeometricEffect(StrEnum):
    NEUTRAL = "neutral"
    SMILE = "smile"
    SAD = "sad"
    ANGRY = "angry"
    SURPRISE = "surprise"
    BROW_RAISE = "brow_raise"
    EYE_ENLARGE = "eye_enlarge"
    EYE_REDUCE = "eye_reduce"
    FACE_SLIM = "face_slim"


@dataclass(frozen=True)
class GeometryParams:
    effect: GeometricEffect
    intensity: float = 0.5

    def __post_init__(self) -> None:
        object.__setattr__(self, "effect", GeometricEffect(self.effect))
        object.__setattr__(self, "intensity", _unit_value(self.intensity, "intensity"))


@dataclass(frozen=True)
class AgeGeometryParams:
    effect: SkinEffect
    intensity: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "effect", SkinEffect(self.effect))
        object.__setattr__(self, "intensity", _unit_value(self.intensity, "intensity"))


GeometryCommand = GeometryParams | AgeGeometryParams


@dataclass(frozen=True)
class FacialWarpRecipe:
    """Ordered primitives with their facial reference scale and skipped cue names."""

    image_shape: tuple[int, int]
    scale: float
    scale_source: str
    primitives: tuple[WarpPrimitive, ...]
    skipped: tuple[str, ...]


@dataclass(frozen=True, eq=False)
class GeometricResult:
    image: np.ndarray
    warp: InverseWarp
    recipe: FacialWarpRecipe


def _visible(points: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    # Phase 2 clips coordinates to the frame. A center on that frame may be
    # an originally off-image estimate. Never mirror an available partner.
    return np.all((points > 0) & (points < (w - 1, h - 1)), axis=-1)


class _FaceCommands:
    def __init__(self, geometry: FaceGeometry) -> None:
        self.geometry = geometry
        if not math.isfinite(geometry.roll_angle_deg):
            raise ValueError("Geometry roll must be finite.")
        eyes = self.point("left_eye_center"), self.point("right_eye_center")
        box_width, box_height = geometry.bbox[2:]
        self.scale = 0.40 * min(box_width, box_height)
        self.scale_source = "visible_box"
        roll = math.radians(geometry.roll_angle_deg)
        self.horizontal = np.array([math.cos(roll), math.sin(roll)])
        if eyes[0] is not None and eyes[1] is not None:
            eye_vector = eyes[1] - eyes[0]
            distance = float(np.linalg.norm(eye_vector))
            if distance < 3 or np.dot(eye_vector, self.horizontal) <= 0:
                raise ValueError("Eye anchors are degenerate or inconsistent with face roll.")
            self.scale = distance
            self.scale_source = "interocular"
            self.horizontal = eye_vector / distance
        self.vertical = np.array([-self.horizontal[1], self.horizontal[0]])
        self.commands: list[WarpPrimitive] = []
        self.skipped: list[str] = []

    def point(self, name: str) -> np.ndarray | None:
        position = self.geometry.landmarks.get(name)
        if position is None:
            return None
        arr = np.asarray(position, dtype=np.float64)
        if arr.shape != (2,) or not np.all(np.isfinite(arr)):
            raise ValueError(f"Invalid geometry point: {name}.")
        return arr if _visible(arr, self.geometry.image_shape) else None

    def contour(self, name: str) -> np.ndarray:
        points = self.geometry.contours.get(name)
        if points is None:
            return np.empty((0, 2), dtype=np.float64)
        if not np.all(np.isfinite(points)):
            raise ValueError(f"Invalid geometry contour: {name}.")
        return points[_visible(points, self.geometry.image_shape)].astype(np.float64)

    def span(self, name: str, fallback: float) -> float:
        points = self.contour(name)
        if len(points) < 2:
            return self.scale * fallback
        return float(np.ptp(points @ self.horizontal))

    def add(
        self,
        name: str,
        center: np.ndarray | None,
        radius: float,
        amount: float,
        *,
        along: float = 0.0,
        down: float = 0.0,
        radial: float = 0.0,
    ) -> None:
        if (
            center is None
            or not _visible(center, self.geometry.image_shape)
            or radius < MIN_RADIUS
            or self.scale < 6
        ):
            self.skipped.append(name)
            return
        center = _transport(center[None, :], self.commands, self.geometry.image_shape)[0]
        delta = self.scale * (along * self.horizontal + down * self.vertical)
        magnitude = np.linalg.norm(delta)
        if magnitude > 0:
            delta *= min(1.0, MAX_TRANSLATION * 0.98 * radius / magnitude)
        self.commands.append(WarpPrimitive(tuple(center), radius, tuple(delta), radial, amount))

    def mouth_corners(self, amount: float, outward: float, down: float) -> None:
        mouth_width = self.span("outer_lips", 0.54)
        radius = min(0.24 * self.scale, 0.42 * mouth_width)
        for side, sign in (("left", -1), ("right", 1)):
            key = f"mouth_{side}"
            self.add(key, self.point(key), radius, amount, along=sign * outward, down=down)

    def brow(self, side: str, amount: float, *, medial: bool, along: float, down: float) -> None:
        name = f"{side}_eyebrow"
        center = self.point(f"{name}_center")
        span = self.span(name, 0.36)
        radius = min(0.32 * self.scale, 0.70 * span)
        if medial and center is not None:
            points = self.contour(name)
            if len(points) >= 3:
                target = center + (0.24 if side == "left" else -0.24) * span * self.horizontal
                center = points[np.argmin(np.linalg.norm(points - target, axis=1))]
                radius *= 0.83
            else:
                center = None
        self.add(name, center, radius, amount, along=along, down=down)

    def eye(self, side: str, amount: float, strength: float) -> None:
        name = f"{side}_eye"
        radius = min(0.36 * self.scale, 0.85 * self.span(name, 0.38))
        self.add(name, self.point(f"{name}_center"), radius, amount, radial=strength)

    def lower_face(self, side: str, amount: float, inward: int) -> None:
        name = f"{side}_cheek"
        cheek = self.point(name)
        chin = self.point("chin")
        center = None if cheek is None or chin is None else 0.78 * cheek + 0.22 * chin
        radius = 0.35 * self.scale
        lips = self.contour("outer_lips")
        if center is not None:
            # Keep the original mouth outside the direct cheek primitive.
            if len(lips):
                radius = min(radius, 0.90 * np.linalg.norm(lips - center, axis=1).min())
            else:
                mouth = self.point("mouth_center")
                if mouth is not None:
                    radius = min(radius, np.linalg.norm(mouth - center) - 0.26 * self.scale)
                else:
                    radius = min(radius, 0.19 * self.scale)
        self.add(name, center, radius, amount, along=inward * 0.047)

    def age_jaw(self, side: str, amount: float, inward: int, *, rejuvenate: bool) -> None:
        """Roll-align the legacy jaw cue and keep lips outside its direct support."""
        x, y, w, h = self.geometry.bbox
        center = np.array((x + 0.5 * w, y + 0.5 * h))
        lateral = 0.38 if rejuvenate else 0.30
        vertical = 0.30 if rejuvenate else 0.35
        center += -inward * lateral * w * self.horizontal + vertical * h * self.vertical
        radius = (0.30 if rejuvenate else 0.25) * w
        lips = self.contour("outer_lips")
        mouth = self.point("mouth_center")
        name = f"age_{side}_{'slim' if rejuvenate else 'jaw'}"
        if len(lips) < 4 or mouth is None:
            self.skipped.append(name)
            return
        transported = _transport(
            np.vstack((center, mouth, lips)), self.commands, self.geometry.image_shape
        )
        distance = float(np.linalg.norm(transported[1:] - transported[0], axis=1).min())
        radius = min(radius, 0.90 * distance)
        along = inward * 0.020 * w / self.scale if self.scale and rejuvenate else 0.0
        down = 0.040 * h / self.scale if self.scale and not rejuvenate else 0.0
        self.add(name, center, radius, amount, along=along, down=down)

    def age_eye(self, side: str, amount: float) -> None:
        key = f"{side}_eye"
        name = f"age_{key}"
        if (
            self.geometry.landmark_sources.get(f"{key}_center") == "unavailable"
            or len(self.contour(key)) < 4
        ):
            self.skipped.append(name)
            return
        width = self.geometry.bbox[2]
        radius = min(0.156 * width, 0.85 * self.span(key, 0.38))
        self.add(name, self.point(f"{key}_center"), radius, amount, radial=0.10)

    def surprise_mouth(self, amount: float) -> None:
        inner = self.contour("inner_lips")
        if self.geometry.is_estimated or len(inner) < 4:
            self.skipped.append("visible_mouth_opening")
            return
        aperture = float(np.ptp(inner @ self.vertical))
        if aperture < max(2.0, self.scale * 0.025):
            self.skipped.append("visible_mouth_opening")
            return
        midpoint = inner.mean(axis=0)
        lips = self.contour("outer_lips")
        if len(lips) < 4:
            self.skipped.append("visible_mouth_opening")
            return
        lower = np.max((lips - midpoint) @ self.vertical)
        center = midpoint + 0.70 * lower * self.vertical
        self.add(
            "visible_mouth_opening",
            center,
            min(0.20 * self.scale, 0.40 * self.span("outer_lips", 0.54)),
            amount,
            down=0.012,
        )


def _active_effects(effects: tuple[GeometryCommand, ...]) -> list[GeometryCommand]:
    requested = []
    for params in effects:
        if not isinstance(params, (GeometryParams, AgeGeometryParams)):
            raise TypeError("Expected face or age geometry parameters.")
        if params.intensity and params.effect != GeometricEffect.NEUTRAL:
            requested.append(params)
    return requested


def compile_facial_warps(
    geometry: FaceGeometry, effects: tuple[GeometryCommand, ...]
) -> FacialWarpRecipe:
    """Compile source anchors in edit order, transporting each before use."""
    if not isinstance(geometry, FaceGeometry):
        raise TypeError("Expected Phase 2 FaceGeometry.")
    requested = _active_effects(effects)
    if not requested:
        iod = geometry.interocular_distance
        if iod >= 3:
            return FacialWarpRecipe(geometry.image_shape, iod, "reported_interocular", (), ())
        scale = 0.40 * min(geometry.bbox[2:])
        return FacialWarpRecipe(geometry.image_shape, scale, "visible_box", (), ())
    face = _FaceCommands(geometry)
    for params in requested:
        effect, strength = params.effect, params.intensity
        if isinstance(params, AgeGeometryParams):
            rejuvenate = params.effect == SkinEffect.REJUVENATION
            if rejuvenate:
                for side in ("left", "right"):
                    face.age_eye(side, strength)
            for side, inward in (("left", 1), ("right", -1)):
                face.age_jaw(side, strength, inward, rejuvenate=rejuvenate)
            continue
        if effect == GeometricEffect.SMILE:
            face.mouth_corners(strength, 0.036, -0.048)
        elif effect == GeometricEffect.SAD:
            face.mouth_corners(strength, -0.021, 0.040)
        for side, inward in (("left", 1), ("right", -1)):
            if effect == GeometricEffect.SAD:
                face.brow(side, strength, medial=True, along=0, down=-0.027)
            elif effect == GeometricEffect.ANGRY:
                face.brow(side, strength, medial=True, along=inward * 0.030, down=0.035)
                if len(face.contour(f"{side}_eye")) >= 4:
                    face.eye(side, strength, -0.09)
                else:
                    face.skipped.append(f"{side}_eye_contour")
            elif effect in (GeometricEffect.SURPRISE, GeometricEffect.BROW_RAISE):
                face.brow(side, strength, medial=False, along=0, down=-0.047)
                if effect == GeometricEffect.SURPRISE:
                    face.eye(side, strength, 0.20)
            elif effect in (GeometricEffect.EYE_ENLARGE, GeometricEffect.EYE_REDUCE):
                face.eye(side, strength, 0.28 if effect == GeometricEffect.EYE_ENLARGE else -0.25)
            elif effect == GeometricEffect.FACE_SLIM:
                face.lower_face(side, strength, inward)
        if effect == GeometricEffect.SURPRISE:
            face.surprise_mouth(strength)
    return FacialWarpRecipe(
        geometry.image_shape,
        face.scale,
        face.scale_source,
        tuple(face.commands),
        tuple(face.skipped),
    )


def prepare_facial_map(recipe: FacialWarpRecipe) -> PreparedInverseMap:
    """Prepare the validated canvas and 0.30 facial-scale displacement limit."""
    return prepare_inverse_map(
        recipe.image_shape,
        recipe.primitives,
        displacement_limit=0.30 * recipe.scale if recipe.primitives else None,
    )


def render_geometry(
    image: np.ndarray, geometry: FaceGeometry | None, effects: tuple[GeometryCommand, ...]
) -> GeometricResult:
    """Apply headless geometry only, without mutating input or invoking a provider."""
    if geometry is None:
        if _active_effects(effects):
            raise ValueError("Active face effects require source geometry.")
        validate_image(image, allow_gray=False, require_unit_range=True)
        recipe = FacialWarpRecipe(image.shape[:2], 0.0, "unavailable", (), ())
    else:
        recipe = compile_facial_warps(geometry, effects)
    warp = compose_inverse_map(prepare_facial_map(recipe))
    return GeometricResult(resample_rgb(image, warp), warp, recipe)
