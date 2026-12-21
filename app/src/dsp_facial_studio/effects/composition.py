"""Deterministic still-image composition of the accepted classical effect stages."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, fields, is_dataclass, replace
from time import perf_counter_ns
from typing import TypeVar, cast

import numpy as np

from dsp_facial_studio.core.image_io import validate_image
from dsp_facial_studio.vision.contracts import FaceGeometry, SegmentationMasks
from dsp_facial_studio.vision.head_pose import POSE_IDS, HeadPose, fit_geometry_pose

from .advanced_age import (
    AdvancedAgeParams,
    prepare_hair_graying,
    prepare_wrinkles,
    render_hair_graying,
    render_wrinkles,
)
from .age import SkinScales, SkinTextureParams, apply_skin_texture, prepare_skin_texture
from .catalog import get_preset
from .contracts import LipstickParams, TintParams, _unit_value
from .expressions import (
    AgeGeometryParams,
    GeometricEffect,
    GeometryCommand,
    GeometryParams,
    compile_facial_warps,
    prepare_facial_map,
)
from .glasses import EyeAnchors, GlassesFit, GlassesResult, GlassesSettings, render_glasses
from .hair import render_hair_tint, render_multiscale_hair_tint, render_natural_hair_tint
from .makeup import render_blush, render_eyeshadow, render_lipstick
from .pose_glasses import render_pose_glasses
from .warp import InverseWarp, UnsafeWarpError, compose_inverse_map, resample_rgb

DEFAULT_CACHE_BYTES = 128 * 1024**2
_COLOR_ORDER = ("hair_tint", "lipstick", "eyeshadow", "blush")
_COLOR_RENDERERS = dict(
    zip(
        _COLOR_ORDER[1:],
        (
            render_lipstick,
            render_eyeshadow,
            render_blush,
        ),
        strict=True,
    )
)
T = TypeVar("T")


@dataclass(frozen=True)
class TintPresetRef:
    identifier: str
    intensity: float | None = None

    def __post_init__(self) -> None:
        get_preset(self.identifier)
        if self.intensity is not None:
            object.__setattr__(self, "intensity", _unit_value(self.intensity, "intensity"))


@dataclass(frozen=True)
class EffectRecipe:
    """A missing effect is disabled. Texture is one mutually exclusive mode."""

    skin: SkinTextureParams | None = None
    skin_scales: SkinScales | None = None
    hair_tint: TintParams | TintPresetRef | None = None
    lipstick: TintParams | TintPresetRef | None = None
    eyeshadow: TintParams | TintPresetRef | None = None
    blush: TintParams | TintPresetRef | None = None
    geometry: tuple[GeometryParams, ...] = ()
    glasses: GlassesSettings | None = None
    age: AdvancedAgeParams | None = None

    def __post_init__(self) -> None:
        if self.skin is not None and not isinstance(self.skin, SkinTextureParams):
            raise TypeError("Skin expects one SkinTextureParams, or None.")
        if self.skin_scales is not None and not isinstance(self.skin_scales, SkinScales):
            raise TypeError("skin_scales must be SkinScales.")
        if self.age is not None and not isinstance(self.age, AdvancedAgeParams):
            raise TypeError("age must be AdvancedAgeParams.")
        if self.skin and self.skin.intensity and self.age and self.skin.effect != self.age.effect:
            if self.age.wrinkles or self.age.hair_gray or self.age.geometry:
                raise ValueError("Active skin texture and advanced age effects must share a mode.")
        if self.glasses is not None and not isinstance(self.glasses, GlassesSettings):
            raise TypeError("glasses must be GlassesSettings.")
        if not isinstance(self.geometry, tuple) or any(
            not isinstance(effect, GeometryParams) for effect in self.geometry
        ):
            raise TypeError("geometry must be an ordered tuple of GeometryParams.")
        for name in _COLOR_ORDER:
            selection = getattr(self, name)
            if selection is None or isinstance(selection, TintParams):
                continue
            if not isinstance(selection, TintPresetRef):
                raise TypeError(f"Invalid {name} selection.")
            if get_preset(selection.identifier).effect_type != name:
                raise ValueError(f"Preset {selection.identifier!r} does not apply to {name}.")

    def tint(self, name: str) -> TintParams | None:
        choice = getattr(self, name)
        if isinstance(choice, TintPresetRef):
            choice = get_preset(choice.identifier).parameters(choice.intensity)
        if name == "lipstick" and isinstance(choice, TintParams):
            return LipstickParams(choice.target_rgb, choice.intensity)
        return choice

    @property
    def active_geometry(self) -> tuple[GeometryCommand, ...]:
        effects = tuple(
            effect
            for effect in self.geometry
            if effect.intensity and effect.effect != GeometricEffect.NEUTRAL
        )
        if self.age and self.age.geometry:
            return (*effects, AgeGeometryParams(self.age.effect, self.age.geometry))
        return effects

    @property
    def needs_masks(self) -> bool:
        return bool(
            (self.skin and self.skin.intensity)
            or (self.age and (self.age.wrinkles or self.age.hair_gray))
        ) or any(choice and choice.intensity for choice in map(self.tint, _COLOR_ORDER))

    @property
    def needs_geometry(self) -> bool:
        return self.needs_masks or bool(
            self.active_geometry or (self.glasses and self.glasses.opacity)
        )


@dataclass(frozen=True)
class GeometryDiagnostics:
    active_pixels: int
    max_displacement_px: float
    minimum_cell_jacobian: float
    maximum_cell_jacobian: float
    nonpositive_cells: int
    skipped_cues: tuple[str, ...]


@dataclass(frozen=True)
class CacheInfo:
    byte_limit: int
    retained_array_bytes: int
    stages: tuple[str, ...]


@dataclass(frozen=True, eq=False)
class RenderResult:
    image: np.ndarray
    effective_support: np.ndarray
    changed_pixels: np.ndarray
    geometry: GeometryDiagnostics | None
    output_eyes: EyeAnchors | None
    glasses_fit: GlassesFit | None
    warnings: tuple[str, ...]
    timings_ms: dict[str, float]
    cache_hits: tuple[str, ...]
    cache_misses: tuple[str, ...]
    rgb_resampling_calls: int
    renderers: tuple[str, ...] = ()


def _array_bytes(value: object) -> int:
    seen: set[int] = set()

    def measure(obj: object) -> int:
        if id(obj) in seen:
            return 0
        seen.add(id(obj))
        if isinstance(obj, np.ndarray):
            root = obj
            while isinstance(root.base, np.ndarray):
                root = root.base
            if root is not obj:
                return measure(root)
            return root.nbytes
        if is_dataclass(obj) and not isinstance(obj, type):
            return sum(measure(getattr(obj, field.name)) for field in fields(obj))
        if isinstance(obj, tuple):
            return sum(measure(item) for item in obj)
        return 0

    return measure(value)


class _StageCache:
    """One entry per stage, with aggregate retained array bytes bounded by LRU."""

    def __init__(self, limit: int) -> None:
        if type(limit) is not int or limit < 0:
            raise ValueError("cache_budget_bytes must be a nonnegative integer.")
        self.limit = limit
        self.bytes = 0
        self.entries: OrderedDict[str, tuple[object, object, int]] = OrderedDict()

    def discard(self, name: str) -> None:
        previous = self.entries.pop(name, None)
        if previous is not None:
            self.bytes -= previous[2]

    def retain(self, *names: str) -> None:
        for name in tuple(self.entries):
            if name not in names:
                self.discard(name)

    def store(self, name: str, key: object, value: object) -> None:
        self.discard(name)
        size = _array_bytes(value)
        if not self.limit or size > self.limit:
            return
        while self.bytes + size > self.limit:
            self.discard(next(iter(self.entries)))
        self.entries[name] = key, value, size
        self.bytes += size


class _RenderRun:
    def __init__(self, cache: _StageCache, enabled: bool) -> None:
        self.cache = cache
        self.enabled = enabled
        self.hits: list[str] = []
        self.misses: list[str] = []
        self.timings: dict[str, float] = {}
        self.rgb_calls = 0

    def stage(self, name: str, key: object, compute: Callable[[], T]) -> T:
        entry = self.cache.entries.get(name) if self.enabled else None
        if entry is not None and entry[0] == key:
            self.cache.entries.move_to_end(name)
            self.hits.append(name)
            return cast(T, entry[1])
        self.misses.append(name)
        start = perf_counter_ns()
        result = compute()
        self.timings[name] = (perf_counter_ns() - start) / 1e6
        if self.enabled:
            self.cache.store(name, key, result)
        return result


@dataclass(frozen=True, eq=False)
class _Frame:
    image: np.ndarray
    support: np.ndarray
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class _WarpPlan:
    warp: InverseWarp | None
    geometry: GeometryDiagnostics | None
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True, eq=False)
class _Warped:
    frame: _Frame
    plan: _WarpPlan


@dataclass(frozen=True, eq=False)
class _Final:
    frame: _Frame
    changed: np.ndarray
    geometry: GeometryDiagnostics | None
    anchors: EyeAnchors | None
    glasses_fit: GlassesFit | None
    renderers: tuple[str, ...]


class EffectComposer:
    """Own one source and analysis snapshot, with bounded optional render caches."""

    def __init__(
        self,
        image: np.ndarray,
        geometry: FaceGeometry | None = None,
        masks: SegmentationMasks | None = None,
        *,
        cache_budget_bytes: int = DEFAULT_CACHE_BYTES,
        natural_hair: bool = False,
        multiscale_hair: bool = False,
        pose_glasses: bool = False,
        pose_renderer=None,
    ) -> None:
        if not isinstance(image, np.ndarray) or image.dtype != np.float32:
            raise TypeError("Expected RGB float32.")
        validate_image(image, allow_gray=False, require_unit_range=True)
        self._source = image.copy(order="C")
        self._source.setflags(write=False)
        self._cache = _StageCache(cache_budget_bytes)
        if multiscale_hair:
            self._hair_renderer = render_multiscale_hair_tint
            self._hair_label = "Multiscale hair DSP"
        elif natural_hair:
            self._hair_renderer = render_natural_hair_tint
            self._hair_label = "Natural hair DSP"
        else:
            self._hair_renderer = render_hair_tint
            self._hair_label = "Fixed-luminance hair DSP"
        self._pose_glasses = pose_glasses
        self._pose_renderer = pose_renderer
        self._eyewear_matte: np.ndarray | None = None
        self.set_analysis(geometry, masks)

    @property
    def cache_info(self) -> CacheInfo:
        return CacheInfo(self._cache.limit, self._cache.bytes, tuple(self._cache.entries))

    def clear_cache(self) -> None:
        self._cache.retain()

    def set_eyewear_matte(self, matte: np.ndarray | None) -> None:
        if matte is None and self._eyewear_matte is None:
            return
        if matte is not None:
            if matte.shape != self._source.shape[:2]:
                raise ValueError("Eyewear matte and source dimensions must match.")
            matte = matte.copy()
            matte.setflags(write=False)
        self._eyewear_matte = matte
        self.clear_cache()

    def source_image(self) -> np.ndarray:
        return self._source.copy()

    def source_analysis(self) -> tuple[FaceGeometry | None, SegmentationMasks | None]:
        """Return detached source-coordinate geometry and masks for explicit inspection."""
        return self._snapshot_geometry(self._geometry), self._snapshot_masks(self._masks)

    def _snapshot_masks(self, masks: SegmentationMasks | None) -> SegmentationMasks | None:
        if masks is None:
            return None
        if not isinstance(masks, SegmentationMasks) or masks.image_shape != self._source.shape[:2]:
            raise ValueError("Expected masks matching the source image.")
        layers = {name: layer.copy(order="C") for name, layer in masks.as_dict().items()}
        for layer in layers.values():
            layer.setflags(write=False)
        return SegmentationMasks(masks.image_shape, **layers, metadata=deepcopy(masks.metadata))

    def _snapshot_geometry(self, geometry: FaceGeometry | None) -> FaceGeometry | None:
        if geometry is not None and (
            not isinstance(geometry, FaceGeometry) or geometry.image_shape != self._source.shape[:2]
        ):
            raise ValueError("Expected geometry matching the source image.")
        return deepcopy(geometry)

    def set_analysis(self, geometry: FaceGeometry | None, masks: SegmentationMasks | None) -> None:
        """Replace geometry and masks by value, invalidating all dependent stages."""
        geometry_snapshot = self._snapshot_geometry(geometry)
        masks_snapshot = self._snapshot_masks(masks)
        self._geometry = geometry_snapshot
        self._masks = masks_snapshot
        self.clear_cache()

    def set_geometry(self, geometry: FaceGeometry | None) -> None:
        """Replace geometry while retaining explicitly supplied source masks."""
        self._geometry = self._snapshot_geometry(geometry)
        self.clear_cache()

    def set_masks(self, masks: SegmentationMasks | None) -> None:
        """Replace only masks and keep source-geometry map and anchor caches."""
        self._masks = self._snapshot_masks(masks)
        self._cache.retain("geometry_map", "output_anchors", "glasses_pose")

    def _color(self, run: _RenderRun, recipe: EffectRecipe) -> _Frame:
        frame = _Frame(self._source, np.zeros(self._source.shape[:2], dtype=bool))
        key: tuple[object, ...] = ()
        if recipe.skin is not None and recipe.skin.intensity:
            key = (recipe.skin, recipe.skin_scales)
            frame = run.stage("skin", key, lambda: self._skin(run, frame, recipe))
        if recipe.age and recipe.age.wrinkles:
            strength = recipe.age.wrinkles
            key = (*key, "wrinkles", strength)
            frame = run.stage("wrinkles", key, lambda: self._wrinkles(run, frame, strength))
        for name in _COLOR_ORDER:
            params = recipe.tint(name)
            if params is not None and params.intensity:
                key = (*key, name, params)
                frame = run.stage(name, key, lambda f=frame, n=name, p=params: self._tint(f, n, p))
            if name == "hair_tint" and recipe.age and recipe.age.hair_gray:
                strength = recipe.age.hair_gray
                key = (*key, "hair_gray", strength)
                frame = run.stage(
                    "hair_gray", key, lambda f=frame, s=strength: self._gray_hair(run, f, s)
                )
        return frame

    def _skin(self, run: _RenderRun, frame: _Frame, recipe: EffectRecipe) -> _Frame:
        if self._masks is None:
            return replace(frame, warnings=(*frame.warnings, "Skin effect requires source masks."))
        assert recipe.skin is not None
        prepared = run.stage(
            "skin_decomposition",
            recipe.skin_scales,
            lambda: prepare_skin_texture(self._source, self._masks, scales=recipe.skin_scales),
        )
        result = apply_skin_texture(prepared, recipe.skin)
        return _Frame(result.image, prepared.coverage > 0, frame.warnings)

    def _wrinkles(self, run: _RenderRun, frame: _Frame, strength: float) -> _Frame:
        if self._geometry is None or self._masks is None:
            return replace(
                frame, warnings=(*frame.warnings, "Wrinkles require face geometry and skin masks.")
            )
        field = run.stage(
            "wrinkle_field", None, lambda: prepare_wrinkles(self._geometry, self._masks)
        )
        if field.bounds is None:
            return replace(
                frame, warnings=(*frame.warnings, "No eligible skin or eye geometry for wrinkles.")
            )
        layer = render_wrinkles(frame.image, field, strength)
        return _Frame(layer.image, frame.support | layer.effective_support, frame.warnings)

    def _gray_hair(self, run: _RenderRun, frame: _Frame, strength: float) -> _Frame:
        if self._masks is None:
            return replace(
                frame, warnings=(*frame.warnings, "Hair graying requires a source hair mask.")
            )
        field = run.stage("hair_gray_field", None, lambda: prepare_hair_graying(self._masks))
        if field.bounds is None:
            return replace(
                frame, warnings=(*frame.warnings, "No eligible hair support for graying.")
            )
        layer = render_hair_graying(frame.image, field, strength)
        return _Frame(layer.image, frame.support | layer.effective_support, frame.warnings)

    def _tint(self, frame: _Frame, name: str, params: TintParams) -> _Frame:
        if self._masks is None or (name == "blush" and self._geometry is None):
            return replace(frame, warnings=(*frame.warnings, f"{name} requires source analysis."))
        kwargs = {"geometry": self._geometry} if name == "blush" else {}
        renderer = self._hair_renderer if name == "hair_tint" else _COLOR_RENDERERS[name]
        result = renderer(frame.image, self._masks, params, **kwargs)
        return _Frame(result.image, frame.support | (result.effective_mask > 0), frame.warnings)

    def _make_warp(self, effects: tuple[GeometryCommand, ...]) -> _WarpPlan:
        if self._geometry is None:
            return _WarpPlan(None, None, ("Face geometry is unavailable for the requested warp.",))
        try:
            compiled = compile_facial_warps(self._geometry, effects)
            warp = compose_inverse_map(prepare_facial_map(compiled))
        except UnsafeWarpError as exc:
            return _WarpPlan(None, None, (f"Geometry skipped: {exc}",))
        except ValueError as exc:
            if not any(isinstance(p, AgeGeometryParams) for p in effects):
                raise
            return _WarpPlan(None, None, (f"Age geometry unavailable: {exc}",))
        summary = GeometryDiagnostics(
            int(np.count_nonzero(warp.support)),
            float(warp.displacement.max(initial=0.0)),
            float(warp.jacobian_min.min(initial=1.0)),
            float(warp.jacobian_max.max(initial=1.0)),
            int(np.count_nonzero(warp.jacobian_min <= 0)),
            compiled.skipped,
        )
        warnings = tuple(f"Geometry cue unavailable: {name}" for name in compiled.skipped)
        return _WarpPlan(warp, summary, warnings)

    def _gather(
        self, run: _RenderRun, recipe: EffectRecipe, effects: tuple[GeometryCommand, ...]
    ) -> _Warped:
        frame = self._color(run, recipe)
        plan = (
            run.stage("geometry_map", effects, lambda: self._make_warp(effects))
            if effects
            else (_WarpPlan(None, None))
        )
        warnings = (*frame.warnings, *plan.warnings)
        if plan.warp is None or plan.geometry is None or not plan.geometry.active_pixels:
            return _Warped(replace(frame, warnings=warnings), plan)
        warp = plan.warp
        # Outside the warp footprint the map is identity. Inside it geometry
        # already contributes support, even if a source color mask moves.
        support = frame.support.copy()
        support[warp.roi] |= warp.support
        run.rgb_calls += 1
        image = resample_rgb(frame.image, warp)
        return _Warped(_Frame(image, support, warnings), plan)

    def _anchors(self, warp: InverseWarp | None) -> tuple[EyeAnchors | None, str | None]:
        source = EyeAnchors.from_geometry(self._geometry)
        if source is None or warp is None:
            return source, None
        try:
            destination = warp.transform_points(np.array((source.left, source.right)))
        except (UnsafeWarpError, ValueError) as exc:
            return None, f"Eye anchor transport unavailable: {exc}"
        return replace(source, left=tuple(destination[0]), right=tuple(destination[1])), None

    def _glasses(
        self,
        image: np.ndarray,
        anchors: EyeAnchors | None,
        settings: GlassesSettings,
        warp: InverseWarp | None,
        run: _RenderRun,
        effects: tuple[GeometryCommand, ...],
    ) -> GlassesResult:
        geometry = self._geometry
        if not self._uses_pose_glasses:
            return render_glasses(image, anchors, settings)
        assert geometry is not None

        def prepare_pose() -> tuple[HeadPose | None, str | None]:
            points = None
            dense = geometry.dense_landmarks
            if warp is not None and dense is not None and len(dense) == 478:
                try:
                    points = warp.transform_points(dense[list(POSE_IDS), :2])
                except (UnsafeWarpError, ValueError):
                    return None, "Glasses pose anchors could not be transported through the warp."
            return fit_geometry_pose(geometry, points)

        pose, warning = run.stage("glasses_pose", effects, prepare_pose)
        if self._pose_renderer is None:
            result = render_pose_glasses(image, pose, settings)
        else:
            matte = self._eyewear_matte if warp is None else None
            result = self._pose_renderer(image, pose, settings, hair_alpha=matte)
        return replace(result, warning=warning) if warning else result

    @property
    def _uses_pose_glasses(self) -> bool:
        return (
            self._pose_glasses
            and self._geometry is not None
            and self._geometry.provider_name == "onnx_landmarker"
        )

    def _finish(self, run: _RenderRun, recipe: EffectRecipe) -> _Final:
        effects = recipe.active_geometry
        base_key = (
            recipe.skin,
            recipe.skin_scales,
            *tuple(getattr(recipe, s) for s in _COLOR_ORDER),
            effects,
            recipe.age.wrinkles if recipe.age else 0.0,
            recipe.age.hair_gray if recipe.age else 0.0,
        )
        warped = run.stage("warped_rgb", base_key, lambda: self._gather(run, recipe, effects))
        frame, plan = warped.frame, warped.plan
        anchors, warning = run.stage("output_anchors", effects, lambda: self._anchors(plan.warp))
        if warning:
            frame = replace(frame, warnings=(*frame.warnings, warning))
        fit = None
        renderers = []
        hair = recipe.tint("hair_tint")
        if hair and hair.intensity and self._masks is not None:
            renderers.append(self._hair_label)
        if recipe.glasses is not None and recipe.glasses.opacity:
            glasses = run.stage(
                "glasses",
                (base_key, recipe.glasses),
                lambda: self._glasses(
                    frame.image,
                    anchors,
                    recipe.glasses,
                    plan.warp,
                    run,
                    effects,
                ),
            )
            warnings = (*frame.warnings, glasses.warning) if glasses.warning else frame.warnings
            frame = _Frame(glasses.image, frame.support | (glasses.alpha > 0), warnings)
            fit = glasses.fit
            if fit is not None:
                renderers.append(
                    glasses.renderer
                    or ("Pose-aware glasses (CPU)" if self._uses_pose_glasses else "Planar glasses")
                )
                if self._pose_glasses and not self._uses_pose_glasses:
                    frame = replace(
                        frame,
                        warnings=(
                            *frame.warnings,
                            "Pose-aware glasses require ONNX landmarks. Using planar glasses.",
                        ),
                    )
        changed = np.any(frame.image != self._source, axis=2)
        if changed.any() and not renderers:
            renderers.append("Classical DSP")
        return _Final(frame, changed, plan.geometry, anchors, fit, tuple(renderers))

    def render(self, recipe: EffectRecipe, *, use_cache: bool = True) -> RenderResult:
        if not isinstance(recipe, EffectRecipe):
            raise TypeError("Expected EffectRecipe.")
        run = _RenderRun(self._cache, use_cache)
        start = perf_counter_ns()
        result = run.stage("final", recipe, lambda: self._finish(run, recipe))
        frame = result.frame
        image = frame.image.copy()
        support = frame.support.copy()
        changed = result.changed.copy()
        run.timings["total"] = (perf_counter_ns() - start) / 1e6
        return RenderResult(
            image,
            support,
            changed,
            result.geometry,
            result.anchors,
            result.glasses_fit,
            frame.warnings,
            run.timings,
            tuple(run.hits),
            tuple(run.misses),
            run.rgb_calls,
            result.renderers,
        )
