"""Headless inspection engine and rendering helpers for Geometry & Segmentation."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Literal

import cv2
import numpy as np

from dsp_facial_studio.core.image_io import load_image
from dsp_facial_studio.vision.classical import (
    ClassicalHaarGeometryProvider,
    ManualGeometryProvider,
)
from dsp_facial_studio.vision.compute import DEFAULT_COMPUTE, ComputeConfig
from dsp_facial_studio.vision.contracts import (
    CANONICAL_MASK_NAMES,
    FaceGeometry,
    GeometryProvider,
    SegmentationMasks,
    mask_support_slices,
)
from dsp_facial_studio.vision.legacy_landmarks import LegacyReference, geometry_reference
from dsp_facial_studio.vision.model_registry import ModelIntegrityError
from dsp_facial_studio.vision.onnx_provider import (
    OnnxFaceLandmarkerProvider,
    OptionalProviderUnavailableError,
)
from dsp_facial_studio.vision.segmentation import ClassicalSegmentationProvider

ProviderChoice = Literal["classical_haar", "onnx_landmarker", "manual", "classical_parts"]
MaskSelection = Literal[
    "combined",
    "face_oval",
    "skin",
    "outer_lips",
    "inner_mouth_exclusion",
    "eyes",
    "eyelids",
    "eyebrows",
    "cheeks",
    "hair",
    "none",
]

MASK_COLORS_RGB: dict[str, tuple[float, float, float]] = {
    "hair": (0.95, 0.75, 0.15),
    "face_oval": (0.35, 0.65, 0.95),
    "skin": (0.15, 0.80, 0.85),
    "cheeks": (0.95, 0.45, 0.45),
    "eyelids": (0.65, 0.35, 0.90),
    "eyebrows": (0.95, 0.45, 0.85),
    "eyes": (0.15, 0.40, 1.00),
    "outer_lips": (0.95, 0.10, 0.25),
    "inner_mouth_exclusion": (0.20, 0.95, 0.35),
}

_COMBINED_MASK_ORDER = (
    "hair",
    "skin",
    "cheeks",
    "eyelids",
    "eyebrows",
    "eyes",
    "outer_lips",
    "inner_mouth_exclusion",
)


@dataclass(frozen=True)
class InspectionResult:
    """Output bundle from one geometry & segmentation inspection pass."""

    original: np.ndarray
    overlay_view: np.ndarray
    geometry: FaceGeometry | None
    masks: SegmentationMasks | None
    provider_name: str
    detection_ms: float
    segmentation_ms: float
    total_ms: float
    missing_face: bool
    provider_warning: str | None = None
    legacy: LegacyReference | None = None


def _blend_mask_layer(
    canvas: np.ndarray, mask: np.ndarray, opacity: float, color: tuple[float, float, float]
) -> np.ndarray:
    """Apply the existing float32 blend within a layer's nonzero bounds."""
    bounds = mask_support_slices(mask)
    if bounds is not None:
        weights = (mask[bounds] * opacity)[:, :, None]
        roi = canvas[bounds]
        np.multiply(roi, 1.0 - weights, out=roi)
        roi += np.asarray(color, dtype=np.float32) * weights
    return canvas


def render_inspection_overlay(
    img_rgb: np.ndarray,
    geometry: FaceGeometry | None,
    masks: SegmentationMasks | None,
    *,
    mask_selection: MaskSelection = "combined",
    mask_opacity: float = 0.55,
    show_bbox: bool = True,
    show_landmarks: bool = True,
    show_contours: bool = True,
) -> np.ndarray:
    """Render geometry and/or segmentation masks onto an RGB float32 [0, 1] image."""
    canvas = img_rgb.astype(np.float32, copy=True)
    opacity = float(np.clip(mask_opacity, 0.0, 1.0))

    if masks is not None and mask_selection != "none" and opacity > 0.0:
        if mask_selection == "combined":
            for name in _COMBINED_MASK_ORDER:
                canvas = _blend_mask_layer(
                    canvas, getattr(masks, name), opacity, MASK_COLORS_RGB[name]
                )
        elif mask_selection in CANONICAL_MASK_NAMES:
            canvas = _blend_mask_layer(
                canvas, getattr(masks, mask_selection), opacity, MASK_COLORS_RGB[mask_selection]
            )

    out_u8 = np.clip(canvas * 255.0, 0.0, 255.0).astype(np.uint8)
    if geometry is not None:
        if show_bbox:
            x, y, w, h = (int(round(v)) for v in geometry.bbox)
            cv2.rectangle(out_u8, (x, y), (x + w, y + h), (40, 235, 90), 2)
        if show_contours:
            open_contours = {"jawline", "nose_bridge", "left_eyebrow", "right_eyebrow"}
            for cname, pts in geometry.contours.items():
                cv2.polylines(
                    out_u8,
                    [np.rint(pts).astype(np.int32)],
                    isClosed=cname not in open_contours,
                    color=(0, 215, 255),
                    thickness=1,
                    lineType=cv2.LINE_AA,
                )
        if show_landmarks:
            for lname, pt in geometry.landmarks.items():
                src = geometry.landmark_sources.get(lname, "estimated")
                if src == "detected":
                    col_rgb = (0, 255, 120)
                elif src == "manual":
                    col_rgb = (255, 80, 220)
                elif src == "heuristic":
                    col_rgb = (95, 195, 255)
                else:
                    col_rgb = (255, 165, 0)
                cv2.circle(
                    out_u8,
                    (int(round(pt[0])), int(round(pt[1]))),
                    4,
                    col_rgb,
                    -1,
                    cv2.LINE_AA,
                )

    return (out_u8.astype(np.float32)) / np.float32(255.0)


def draw_legacy_overlay(image: np.ndarray, reference: LegacyReference) -> np.ndarray:
    """Draw legacy rectangles and numbers onto an existing overlay."""
    marked = np.rint(image * 255).astype(np.uint8)
    colors = {
        "detected": (0, 255, 120),
        "heuristic": (95, 195, 255),
        "manual": (255, 80, 220),
        "estimated": (255, 165, 0),
    }
    for _, (x, y, w, h), source in reference.parts:
        if source != "unavailable":
            cv2.rectangle(
                marked, (round(x), round(y)), (round(x + w), round(y + h)), colors[source], 1
            )
    for point in reference.points:
        if point.xy is not None:
            x, y = (round(v) for v in point.xy)
            color = colors[point.source]
            cv2.circle(marked, (x, y), 3, color, -1, cv2.LINE_AA)
            origin = (min(x + 5, marked.shape[1] - 13), max(10, y - 4))
            cv2.putText(marked, str(point.number), origin, 0, 0.42, (20, 20, 20), 3, cv2.LINE_AA)
            cv2.putText(marked, str(point.number), origin, 0, 0.42, color, 1, cv2.LINE_AA)
    return marked.astype(np.float32) / np.float32(255)


class GeometryInspectorEngine:
    """Persistent, thread-safe controller for Geometry & Segmentation inspection."""

    def __init__(
        self,
        image_path: str | Path | None = None,
        *,
        max_dimension: int = 800,
        enable_onnx: bool = False,
        compute: ComputeConfig = DEFAULT_COMPUTE,
    ) -> None:
        self.max_dimension = max_dimension
        self._image_lock = Lock()
        self._provider_lock = Lock()
        self._closed = False
        self._enable_onnx = enable_onnx
        self._compute = compute
        self._image_path: Path | None = None
        self._original: np.ndarray | None = None
        self._providers: dict[str, GeometryProvider] = {
            "classical_haar": ClassicalHaarGeometryProvider(),
            "manual": ManualGeometryProvider(),
        }
        self._onnx_error: str | None = None

        self._segmenter = ClassicalSegmentationProvider()

        if image_path is not None and Path(image_path).is_file():
            self.load(image_path)

    @property
    def image_path(self) -> Path | None:
        with self._image_lock:
            return self._image_path

    @property
    def original_image(self) -> np.ndarray:
        with self._image_lock:
            if self._original is None:
                raise RuntimeError("No image loaded in GeometryInspectorEngine.")
            return self._original.view()

    @property
    def available_providers(self) -> tuple[ProviderChoice, ...]:
        """Return selectable providers. The optional model is checked on first use."""
        if self._enable_onnx:
            return ("classical_haar", "manual", "onnx_landmarker", "classical_parts")
        return ("classical_haar", "manual", "classical_parts")

    @property
    def onnx_unavailable_reason(self) -> str | None:
        """Return the failure from the optional provider's first unsuccessful request."""
        with self._provider_lock:
            return self._onnx_error

    def load(self, image_path: str | Path) -> np.ndarray:
        path = Path(image_path)
        image = load_image(path, max_dimension=self.max_dimension)
        # A bytes-backed array keeps old requests valid across reloads and cannot be made writable.
        snapshot = np.frombuffer(image.tobytes(), dtype=image.dtype).reshape(image.shape)
        with self._image_lock:
            self._original = snapshot
            self._image_path = path
        return snapshot.view()

    def _detect(
        self,
        img_rgb: np.ndarray,
        provider: ProviderChoice,
        manual_box: tuple[float, float, float, float] | None,
    ) -> tuple[FaceGeometry | None, str, str | None]:
        with self._provider_lock:
            if self._closed:
                raise RuntimeError("Geometry inspector is closed.")
            if provider == "onnx_landmarker" and self._onnx_error is None:
                try:
                    if provider not in self._providers:
                        self._providers[provider] = OnnxFaceLandmarkerProvider(
                            allow_download=False, **self._compute.kwargs()
                        )
                    geometry = self._providers[provider].detect(img_rgb, manual_box=manual_box)
                except (OptionalProviderUnavailableError, ModelIntegrityError, OSError) as exc:
                    self._onnx_error = str(exc)
                    failed = self._providers.pop(provider, None)
                    if failed is not None:
                        failed.close()
                else:
                    return geometry, provider, None

            warning = None
            if provider == "onnx_landmarker":
                warning = f"ONNX unavailable. Using Haar. {self._onnx_error}"
                provider = "classical_haar"
            if provider == "classical_parts" and provider not in self._providers:
                self._providers[provider] = ClassicalHaarGeometryProvider(localize_parts=True)
            geometry = self._providers[provider].detect(img_rgb, manual_box=manual_box)
            return geometry, provider, warning

    def inspect(
        self,
        *,
        snapshot: np.ndarray | None = None,
        provider: ProviderChoice = "classical_haar",
        manual_box: tuple[float, float, float, float] | None = None,
        mask_selection: MaskSelection = "combined",
        mask_opacity: float = 0.55,
        show_bbox: bool = True,
        show_landmarks: bool = True,
        show_contours: bool = True,
    ) -> InspectionResult:
        image = self.original_image if snapshot is None else snapshot
        if image.flags.writeable:
            raise ValueError("Inspection requires a read-only image snapshot from the engine.")
        if provider not in self.available_providers:
            raise ValueError(
                f"Provider '{provider}' unavailable. Available: {self.available_providers}."
            )

        t0 = time.perf_counter()
        geometry, provider_name, warning = self._detect(image, provider, manual_box)
        t1 = time.perf_counter()

        masks: SegmentationMasks | None = None
        if geometry is not None:
            masks = self._segmenter.segment(image, geometry)
        t2 = time.perf_counter()

        overlay = render_inspection_overlay(
            image,
            geometry,
            masks,
            mask_selection=mask_selection,
            mask_opacity=mask_opacity,
            show_bbox=show_bbox,
            show_landmarks=show_landmarks,
            show_contours=show_contours,
        )

        return InspectionResult(
            original=image,
            overlay_view=overlay,
            geometry=geometry,
            masks=masks,
            provider_name=provider_name,
            detection_ms=(t1 - t0) * 1000.0,
            segmentation_ms=(t2 - t1) * 1000.0,
            total_ms=(t2 - t0) * 1000.0,
            missing_face=geometry is None,
            provider_warning=warning,
            legacy=geometry_reference(geometry) if geometry is not None else None,
        )

    def close(self) -> None:
        with self._provider_lock:
            if self._closed:
                return
            self._closed = True
            for provider in self._providers.values():
                provider.close()
            self._providers.clear()
