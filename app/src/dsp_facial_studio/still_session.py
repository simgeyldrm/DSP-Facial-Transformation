"""Local headless still-image workflow, provider lifecycle, comparison and export."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from dsp_facial_studio.core.image_io import fit_image_dimensions, load_image, validate_image
from dsp_facial_studio.effects.catalog import get_glasses_preset
from dsp_facial_studio.effects.composition import (
    DEFAULT_CACHE_BYTES,
    CacheInfo,
    EffectComposer,
    EffectRecipe,
    RenderResult,
)
from dsp_facial_studio.effects.metrics import (
    QualityMeasurements,
    StillDiagnostics,
    analyze_still,
    measure_quality,
    measurement_payload,
)
from dsp_facial_studio.scientific_lab import StillSnapshot
from dsp_facial_studio.vision import (
    ClassicalHaarGeometryProvider,
    ClassicalSegmentationProvider,
    ManualGeometryProvider,
    OnnxFaceLandmarkerProvider,
)
from dsp_facial_studio.vision.compute import DEFAULT_COMPUTE, ComputeConfig, ExecutionSummary
from dsp_facial_studio.vision.contracts import (
    CANONICAL_LANDMARK_NAMES,
    FaceGeometry,
    GeometryProvider,
    SegmentationMasks,
)
from dsp_facial_studio.vision.model_registry import ModelIntegrityError
from dsp_facial_studio.vision.onnx_provider import OptionalProviderUnavailableError
from dsp_facial_studio.vision.selfie_segmentation import HybridHairSegmentationProvider

_PROVIDER_NAMES = ("classical_haar", "manual", "onnx_landmarker", "classical_parts")
_PROVIDER_ERRORS = (
    OptionalProviderUnavailableError,
    ModelIntegrityError,
    OSError,
    RuntimeError,
    cv2.error,
)


@dataclass(frozen=True)
class AnalysisCalls:
    geometry: int
    segmentation: int


@dataclass(frozen=True)
class _ProviderSettings:
    name: str = "classical_haar"
    manual_box: tuple[float, float, float, float] | None = None
    manual_points: tuple[tuple[str, tuple[float, float]], ...] = ()
    fallback: bool = True


class StillImageSession:
    """Synchronous owner of one source, provider analysis and render cache.

    A caller serializes commands to a session. Providers are lazy and persistent
    until close. Configure manual overrides in working-raster pixel coordinates.
    """

    def __init__(
        self,
        *,
        enable_onnx: bool = False,
        compute: ComputeConfig = DEFAULT_COMPUTE,
        hybrid_quality: bool = False,
        max_dimension: int | None = None,
        cache_budget_bytes: int = DEFAULT_CACHE_BYTES,
        eyewear_factory=None,
    ) -> None:
        if max_dimension is not None and (type(max_dimension) is not int or max_dimension < 1):
            raise ValueError("max_dimension must be a positive integer or None.")
        if type(cache_budget_bytes) is not int or cache_budget_bytes < 0:
            raise ValueError("cache_budget_bytes must be a nonnegative integer.")
        if type(enable_onnx) is not bool:
            raise TypeError("enable_onnx must be a boolean.")
        if type(hybrid_quality) is not bool:
            raise TypeError("hybrid_quality must be a boolean.")
        self._enable_onnx = enable_onnx
        self._compute = compute
        self._hybrid_quality = hybrid_quality
        self._eyewear = eyewear_factory() if eyewear_factory is not None else None
        self._max_dimension = max_dimension
        self._budget = cache_budget_bytes
        self._providers: dict[str, GeometryProvider] = {}
        self._segmenter = (
            HybridHairSegmentationProvider(**compute.kwargs())
            if hybrid_quality
            else ClassicalSegmentationProvider()
        )
        self._settings = _ProviderSettings(
            name="onnx_landmarker" if hybrid_quality and enable_onnx else "classical_haar"
        )
        self._failed_onnx: str | None = None
        self._closed = False
        self._image: np.ndarray | None = None
        self._path: Path | None = None
        self._native_shape: tuple[int, int] | None = None
        self._composer: EffectComposer | None = None
        self._recipe = EffectRecipe()
        self._geometry_calls = self._segmentation_calls = 0
        self._invalidate_analysis()

    def __enter__(self) -> StillImageSession:
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("The still-image session is closed.")

    def _require_image(self) -> tuple[np.ndarray, EffectComposer]:
        self._ensure_open()
        if self._image is None or self._composer is None:
            raise RuntimeError("Load a source image first.")
        return self._image, self._composer

    @property
    def calls(self) -> AnalysisCalls:
        return AnalysisCalls(self._geometry_calls, self._segmentation_calls)

    @property
    def cache_info(self) -> CacheInfo:
        if self._composer is None:
            return CacheInfo(self._budget, 0, ())
        return self._composer.cache_info

    @property
    def selected_recipe(self) -> EffectRecipe:
        return self._recipe

    def _invalidate_analysis(self) -> None:
        self._face: FaceGeometry | None = None
        self._detected = self._segmented = self._override_masks = False
        self._detail_segmented = False
        self._mask_metadata = {}
        self._eyewear_hair_checked = False
        self._eyewear_hair_status = None
        self._eyewear_hair_warning = None
        self._provider_used: str | None = None
        self._warnings: tuple[str, ...] = ()
        if self._composer is not None:
            self._composer.set_analysis(None, None)
            self._composer.set_eyewear_matte(None)

    def load(self, path: str | Path) -> tuple[int, int]:
        self._ensure_open()
        source = Path(path).resolve(strict=True)
        return self._load_image(load_image(source), source)

    def load_rgb(self, rgb: np.ndarray) -> tuple[int, int]:
        """Load an owned copy of a captured sRGB raster without touching the filesystem."""
        self._ensure_open()
        validate_image(rgb, allow_gray=False, require_unit_range=True)
        if rgb.dtype != np.float32:
            raise ValueError("A captured image must be float32 RGB.")
        return self._load_image(rgb.copy(order="C"), None)

    def _load_image(self, decoded: np.ndarray, source: Path | None) -> tuple[int, int]:
        working = fit_image_dimensions(decoded, self._max_dimension)
        composer = EffectComposer(
            working,
            cache_budget_bytes=self._budget,
            natural_hair=self._hybrid_quality,
            multiscale_hair=self._hybrid_quality,
            pose_glasses=self._hybrid_quality,
            pose_renderer=self._eyewear.render if self._eyewear else None,
        )
        if self._image is not None:
            # Manual coordinates belong to the previous subject, even when the
            # replacement image has identical dimensions.
            self._settings = replace(self._settings, manual_box=None, manual_points=())
        self._invalidate_analysis()
        self._native_shape = decoded.shape[:2]
        working.setflags(write=False)
        self._image, self._path, self._composer = working, source, composer
        self._recipe = EffectRecipe()
        return working.shape[:2]

    @property
    def native_shape(self) -> tuple[int, int]:
        self._require_image()
        assert self._native_shape is not None
        return self._native_shape

    @property
    def geometry_status(self) -> tuple[bool, FaceGeometry | None, tuple[str, ...]]:
        """Report source geometry from the session owner without repeating detection."""
        self._ensure_open()
        return self._detected, self._face, self._warnings

    def original(self) -> np.ndarray:
        return self._require_image()[0].copy()

    def configure_provider(
        self,
        name: str,
        *,
        manual_box: tuple[float, float, float, float] | None = None,
        manual_points: Mapping[str, tuple[float, float]] | None = None,
        fallback: bool = True,
    ) -> None:
        self._ensure_open()
        if name not in _PROVIDER_NAMES or (name == "onnx_landmarker" and not self._enable_onnx):
            raise ValueError(
                "Select Haar, classical facial parts, manual, or explicitly enabled ONNX geometry."
            )
        if type(fallback) is not bool:
            raise TypeError("fallback must be a boolean.")
        box = None
        if manual_box is not None:
            x, y, w, h = (float(component) for component in manual_box)
            if not all(math.isfinite(v) for v in (x, y, w, h)) or min(w, h) <= 0:
                raise ValueError("Manual box must be finite and have positive area.")
            box = (x, y, w, h)
        if manual_points and box is None:
            raise ValueError("Supply a manual face box with manual landmarks.")
        points = []
        for name_key, point in (manual_points or {}).items():
            x, y = (float(component) for component in point)
            if name_key not in CANONICAL_LANDMARK_NAMES or not all(map(math.isfinite, (x, y))):
                raise ValueError("Manual landmarks must be finite and use canonical names.")
            points.append((name_key, (x, y)))
        settings = _ProviderSettings(name, box, tuple(sorted(points)), fallback)
        if settings != self._settings:
            self._settings = settings
            self._invalidate_analysis()

    def set_masks(self, masks: SegmentationMasks | None) -> None:
        """Override automatic segmentation with masks in working coordinates."""
        _, composer = self._require_image()
        composer.set_masks(masks)
        self._override_masks = self._segmented = masks is not None
        self._detail_segmented = False
        self._mask_metadata = {"provider_name": "Manual masks"} if masks is not None else {}

    def clear_cache(self) -> None:
        if self._composer is not None:
            self._composer.clear_cache()

    def _detect_with(self, name: str, image: np.ndarray) -> FaceGeometry | None:
        if name == "manual":
            box = self._settings.manual_box
            if box is None:
                return None
            h, w = image.shape[:2]
            if any(not (0 <= x < w and 0 <= y < h) for _, (x, y) in self._settings.manual_points):
                raise ValueError("Manual landmark lies outside the working image.")
            provider = ManualGeometryProvider(box, dict(self._settings.manual_points))
        else:
            if name == "onnx_landmarker" and self._failed_onnx is not None:
                raise OptionalProviderUnavailableError(self._failed_onnx)
            if name not in self._providers:
                if name == "classical_parts":
                    self._providers[name] = ClassicalHaarGeometryProvider(localize_parts=True)
                elif name == "classical_haar":
                    self._providers[name] = ClassicalHaarGeometryProvider()
                else:
                    self._providers[name] = OnnxFaceLandmarkerProvider(
                        allow_download=False, **self._compute.kwargs()
                    )
            provider = self._providers[name]
        self._geometry_calls += 1
        return provider.detect(image)

    def _detect(self, image: np.ndarray) -> None:
        settings = self._settings
        order = [settings.name]
        if settings.fallback and settings.name != "manual":
            if settings.name == "onnx_landmarker":
                order.append("classical_haar")
            if settings.manual_box is not None:
                order.append("manual")
        warnings = []
        for provider in order:
            try:
                face = self._detect_with(provider, image)
            except _PROVIDER_ERRORS as exc:
                warnings.append(f"{provider} unavailable: {exc}")
                if provider == "onnx_landmarker":
                    self._failed_onnx = str(exc)
                    failed = self._providers.pop(provider, None)
                    if failed is not None:
                        failed.close()
                continue
            if face is not None:
                self._face, self._provider_used = face, provider
                warnings.extend(face.warnings)
                break
            warnings.append(f"{provider}: no face available.")
        self._warnings = tuple(warnings)
        self._detected = True

    def prepare_geometry(self) -> dict[str, float]:
        """Allow a manual edit or geometry inspection without activating an effect."""
        image, composer = self._require_image()
        if self._detected:
            return {}
        start = perf_counter_ns()
        self._detect(image)
        if self._override_masks:
            composer.set_geometry(self._face)
        else:
            composer.set_analysis(self._face, None)
        return {"source_geometry": (perf_counter_ns() - start) / 1e6}

    def prepare(self, recipe: EffectRecipe) -> dict[str, float]:
        """Analyze only inputs needed by an active recipe. Returns actual timings."""
        if not isinstance(recipe, EffectRecipe):
            raise TypeError("Expected EffectRecipe.")
        image, composer = self._require_image()
        timings = {}
        needs_face = recipe.needs_geometry
        if self._override_masks:
            blush = recipe.tint("blush")
            needs_face = bool(
                recipe.active_geometry
                or (recipe.age and recipe.age.wrinkles)
                or (recipe.glasses and recipe.glasses.opacity)
                or (blush and blush.intensity)
            )
        if needs_face:
            timings.update(self.prepare_geometry())
        if self._uses_eyewear_hair(recipe) and not self._eyewear_hair_checked:
            self._eyewear_hair_checked = True
            start = perf_counter_ns()
            try:
                hair_occlusion = self._segmenter.hair_coverage(image, self._face)
                composer.set_eyewear_matte(hair_occlusion.alpha)
                self._eyewear_hair_status = self._segmenter.execution
            except _PROVIDER_ERRORS as exc:
                self._eyewear_hair_warning = f"Using appearance-based eyewear occlusion. {exc}"
            timings["eyewear_source_matte"] = (perf_counter_ns() - start) / 1e6
        hair = recipe.tint("hair_tint")
        needs_detail = (
            bool(hair and hair.intensity)
            and isinstance(self._segmenter, HybridHairSegmentationProvider)
            and not self._override_masks
        )
        if (
            recipe.needs_masks
            and self._face is not None
            and (not self._segmented or (needs_detail and not self._detail_segmented))
        ):
            start = perf_counter_ns()
            self._segmentation_calls += 1
            try:
                if needs_detail:
                    masks = self._segmenter.segment_advanced(image, self._face)
                else:
                    masks = self._segmenter.segment(image, self._face)
                composer.set_masks(masks)
                self._mask_metadata = masks.metadata.copy()
            except _PROVIDER_ERRORS as exc:
                self._mask_metadata = {"segmentation_fallback": f"Segmentation: {exc}"}
            self._segmented = True
            self._detail_segmented = needs_detail
            timings["source_segmentation"] = (perf_counter_ns() - start) / 1e6
        return timings

    def _uses_eyewear_hair(self, recipe: EffectRecipe) -> bool:
        return bool(
            self._eyewear
            and self._eyewear.requested == "opengl"
            and self._eyewear.surface is not None
            and self._eyewear.failure is None
            and recipe.glasses
            and recipe.glasses.opacity
            and not recipe.active_geometry
            and self._provider_used == "onnx_landmarker"
        )

    def execution_summary(
        self, recipe: EffectRecipe, result: RenderResult, *, inspect: bool = False
    ) -> ExecutionSummary:
        analyzed = inspect or recipe.needs_geometry
        masked = recipe.needs_masks
        geometry = self._provider_used if analyzed else None
        metadata = self._mask_metadata if masked else {}
        geom_execution = getattr(self._providers.get(geometry), "execution", None)
        skin_only = not (hair := recipe.tint("hair_tint")) or not hair.intensity
        segmentation = (
            metadata.get("provider_name")
            if skin_only or not metadata.get("hair_model")
            else metadata["hair_model"]
        )
        if skin_only and metadata.get("hair_model"):
            segmentation = "Classical feature masks"
        inference = ((geom_execution,) if geom_execution else ()) + (
            metadata.get("model_execution", ()) if not skin_only else ()
        )
        if "Asset OpenGL glasses" in result.renderers and self._eyewear_hair_status:
            segmentation = (
                f"{segmentation} + 256 eyewear matte" if segmentation else "SelfieMulticlass 256"
            )
            inference = tuple(dict.fromkeys((*inference, self._eyewear_hair_status)))
        reasons = tuple(dict.fromkeys((*self._warnings, *result.warnings))) if analyzed else ()
        return ExecutionSummary(
            self._compute.mode,
            self._settings.name,
            geometry,
            segmentation,
            result.renderers,
            inference,
            reasons,
            self._eyewear.requested if self._eyewear else "cpu",
            getattr(self._eyewear, "device", None)
            if "Asset OpenGL glasses" in result.renderers
            else None,
        )

    def render(self, recipe: EffectRecipe, *, use_cache: bool = True) -> RenderResult:
        start = perf_counter_ns()
        timings = self.prepare(recipe)
        _, composer = self._require_image()
        result = composer.render(recipe, use_cache=use_cache)
        self._recipe = recipe
        timings.update(result.timings_ms)
        timings["session_total"] = (perf_counter_ns() - start) / 1e6
        warnings = self._warnings if recipe.needs_geometry else ()
        if recipe.needs_masks and (fallback := self._mask_metadata.get("segmentation_fallback")):
            warnings = (*warnings, fallback)
        if self._uses_eyewear_hair(recipe) and self._eyewear_hair_warning:
            warnings = (*warnings, self._eyewear_hair_warning)
        return replace(result, timings_ms=timings, warnings=(*warnings, *result.warnings))

    def reset(self) -> RenderResult:
        return self.render(EffectRecipe())

    def compare(self) -> tuple[np.ndarray, RenderResult]:
        """Return synchronized working-resolution original and selected result."""
        return self.original(), self.render(self._recipe)

    def analyze(self, *, cutoff_ratio: float = 0.15) -> StillDiagnostics:
        original, final = self.compare()
        return analyze_still(original, final, cutoff_ratio=cutoff_ratio)

    def measure_render(self, rendered_image: np.ndarray) -> QualityMeasurements:
        """Use the caller-owned accepted float32 render, with source geometry on demand."""
        image, _ = self._require_image()
        self.prepare_geometry()
        return measure_quality(image, rendered_image, self._face)

    def scientific_snapshot(
        self, rendered: RenderResult, *, source_id: int, revision: int, name: str
    ) -> StillSnapshot:
        """Pin the current analysis without detecting, segmenting or rendering again."""
        image, composer = self._require_image()
        if rendered.image.shape != image.shape:
            raise ValueError("Scientific snapshot requires the current working dimensions.")

        def immutable(array: np.ndarray) -> np.ndarray:
            if array.flags.writeable:
                array = array.copy()
                array.setflags(write=False)
            return array.view()

        geometry, masks = composer.source_analysis()
        return StillSnapshot(
            source_id,
            revision,
            name,
            image.view(),
            replace(
                rendered,
                image=immutable(rendered.image),
                effective_support=immutable(rendered.effective_support),
                changed_pixels=immutable(rendered.changed_pixels),
            ),
            geometry,
            masks,
            self._settings.name,
            self._recipe,
        )

    def export_measurements(
        self, path: str | Path, report: QualityMeasurements, *, source_id: int, revision: int
    ) -> None:
        """Serialize metadata only; the Still worker checks render ownership and revision."""
        self._require_image()
        target = Path(path).resolve()
        if target.suffix.lower() != ".json":
            raise ValueError("Select a JSON measurement report.")
        payload = {
            "schema_version": 1,
            "source_id": source_id,
            "render_revision": revision,
            "native_shape_hw": self.native_shape,
            "recipe": self._recipe_manifest(),
            "requested_provider": self._settings.name,
            "used_provider": self._provider_used,
            "measurements": measurement_payload(report),
        }
        encoded = json.dumps(payload, allow_nan=False, indent=2)
        with target.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(encoded + "\n")

    def export(self, path: str | Path, *, allow_working_resolution: bool = False) -> dict:
        """Write selected output once. Return its local recipe/resolution manifest."""
        image, _ = self._require_image()
        original_path = self._path
        target = Path(path).resolve()
        if original_path is not None and (
            target == original_path or (target.exists() and target.samefile(original_path))
        ):
            raise ValueError("Export destination must differ from the source.")
        ext = target.suffix.lower()
        if ext not in (".png", ".jpg", ".jpeg"):
            raise ValueError("Select PNG or JPEG export.")
        if image.shape[:2] != self._native_shape and not allow_working_resolution:
            raise ValueError("Export is at reduced working resolution. Explicitly allow it.")
        result = self.render(self._recipe)
        encoded = np.rint(result.image * 255.0).astype(np.uint8)
        ok, data = cv2.imencode(ext, cv2.cvtColor(encoded, cv2.COLOR_RGB2BGR))
        if not ok:
            raise OSError("OpenCV failed to encode the selected image.")
        with target.open("xb") as handle:
            handle.write(data.tobytes())
        return {
            "path": str(target),
            "native_shape_hw": self._native_shape,
            "working_shape_hw": image.shape[:2],
            "export_shape_hw": result.image.shape[:2],
            "encoding": "8-bit display-referred sRGB assumption; no source metadata copied",
            "requested_provider": self._settings.name,
            "used_provider": self._provider_used,
            "recipe": self._recipe_manifest(),
            "warnings": result.warnings,
            "changed_pixel_count": int(np.count_nonzero(result.changed_pixels)),
        }

    def _recipe_manifest(self) -> dict:
        recipe = asdict(self._recipe)
        if not self._recipe.age or not any(
            (self._recipe.age.wrinkles, self._recipe.age.hair_gray, self._recipe.age.geometry)
        ):
            recipe.pop("age")
        if self._recipe.glasses is not None:
            recipe["glasses_preset"] = asdict(get_glasses_preset(self._recipe.glasses.preset_id))
        recipe["resolved_tints"] = {
            name: asdict(tint)
            for name in ("hair_tint", "lipstick", "eyeshadow", "blush")
            if (tint := self._recipe.tint(name)) is not None
        }
        return recipe

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._composer = None
        self._image = self._path = self._native_shape = None
        self._recipe = EffectRecipe()
        self._invalidate_analysis()
        providers, self._providers = self._providers, {}
        for provider in providers.values():
            provider.close()
        if isinstance(self._segmenter, HybridHairSegmentationProvider):
            self._segmenter.close()
        if self._eyewear is not None:
            self._eyewear.close()
