"""Classical keyframe validation and one-hop transport for live facial effects."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from time import perf_counter_ns

import cv2
import numpy as np

from dsp_facial_studio.camera import LiveFrame
from dsp_facial_studio.effects.glasses import EyeAnchors
from dsp_facial_studio.vision import (
    ClassicalHaarGeometryProvider,
    ClassicalSegmentationProvider,
    OnnxFaceLandmarkerProvider,
)
from dsp_facial_studio.vision.compute import DEFAULT_COMPUTE, ComputeConfig, InferenceStatus
from dsp_facial_studio.vision.contracts import FaceGeometry, GeometryProvider, mask_support_slices
from dsp_facial_studio.vision.head_pose import HeadPose, fit_geometry_pose
from dsp_facial_studio.vision.model_registry import ModelIntegrityError
from dsp_facial_studio.vision.onnx_provider import OptionalProviderUnavailableError


@dataclass(frozen=True)
class TemporalPolicy:
    refresh_seconds: float = 0.33
    max_age_seconds: float = 0.55
    retry_seconds: float = 0.15
    min_features: int = 10
    max_forward_backward_px: float = 1.0
    max_fit_error_px: float = 2.5
    max_translation_face_fraction: float = 0.18
    max_scale_delta: float = 0.14
    max_roll_deg: float = 12.0

    def __post_init__(self) -> None:
        values = (
            self.refresh_seconds,
            self.max_age_seconds,
            self.retry_seconds,
            self.max_forward_backward_px,
            self.max_fit_error_px,
            self.max_translation_face_fraction,
            self.max_scale_delta,
            self.max_roll_deg,
        )
        if not all(math.isfinite(value) and value > 0 for value in values):
            raise ValueError("Temporal thresholds must be positive and finite.")
        if (
            self.refresh_seconds > self.max_age_seconds
            or not 0 < self.max_scale_delta < 1
            or not 0 < self.max_translation_face_fraction <= 1
            or self.max_roll_deg >= 90
            or type(self.min_features) is not int
            or not 3 <= self.min_features <= 80
        ):
            raise ValueError("Inconsistent temporal thresholds.")


LipPlanes = tuple[np.ndarray, np.ndarray]


@dataclass(frozen=True, eq=False)
class KeyframeAnalysis:
    generation: int
    sequence: int
    captured_ns: int
    source_shape: tuple[int, int]
    geometry: FaceGeometry | None
    gray: np.ndarray
    thumbnail: np.ndarray
    features: np.ndarray
    lips: LipPlanes | None
    detection_ms: float
    lip_ms: float
    total_ms: float
    lip_warning: str | None = None
    geometry_warning: str | None = None
    glasses_pose: HeadPose | None = None
    pose_warning: str | None = None
    inference: InferenceStatus | None = None
    detection_rejection: str | None = None
    retried: bool = False


@dataclass(frozen=True, eq=False)
class ProjectedAnalysis:
    eyes: EyeAnchors | None
    mouth_center: tuple[float, float] | None
    lips: LipPlanes | None
    transform: np.ndarray | None
    reason: str | None = None
    lip_warning: str | None = None
    tracked_features: int = 0
    glasses_pose: HeadPose | None = None
    pose_warning: str | None = None
    refresh_requested: bool = False

    @property
    def valid(self) -> bool:
        return self.transform is not None


def _gray(rgb: np.ndarray) -> np.ndarray:
    return np.rint(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) * 255).astype(np.uint8)


def _thumbnail(rgb: np.ndarray) -> np.ndarray:
    return cv2.resize(rgb, (40, 30), interpolation=cv2.INTER_AREA)


def _face_features(gray: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray:
    x, y, w, h = box
    area = np.zeros(gray.shape, dtype=np.uint8)
    area[
        math.ceil(y + 0.12 * h) : math.floor(y + 0.86 * h),
        math.ceil(x + 0.12 * w) : math.floor(x + 0.88 * w),
    ] = 255
    points = cv2.goodFeaturesToTrack(gray, 80, 0.012, 5, mask=area, blockSize=5)
    return points if points is not None else np.empty((0, 1, 2), np.float32)


def _lip_visible(geometry: FaceGeometry) -> bool:
    if geometry.confidence < 0.45:
        return False
    contour = geometry.contours.get("outer_lips")
    if contour is None or "inner_lips" not in geometry.contours or len(contour) < 6:
        return False
    h, w = geometry.image_shape
    if np.any(contour < 2) or np.any(contour > (w - 3, h - 3)):
        return False
    return (
        all(name in geometry.landmarks for name in ("mouth_left", "mouth_right", "mouth_center"))
        and np.ptp(contour[:, 0]) >= 8
        and np.ptp(contour[:, 1]) >= 3
    )


class LiveAnalyzer:
    """One persistent provider, used only by the analysis worker."""

    def __init__(
        self,
        provider_factory: Callable[[], GeometryProvider] = ClassicalHaarGeometryProvider,
        *,
        fallback_factory: Callable[[], GeometryProvider] | None = None,
        pose_glasses: bool = False,
    ) -> None:
        self._provider_factory = provider_factory
        self._fallback_factory = fallback_factory
        self._provider: GeometryProvider | None = None
        self._fallback_warning: str | None = None
        self._pose_glasses = pose_glasses
        self._segmenter = ClassicalSegmentationProvider()

    def _detect(self, rgb: np.ndarray) -> FaceGeometry | None:
        try:
            if self._provider is None:
                self._provider = self._provider_factory()
                if self._pose_glasses and hasattr(self._provider, "live_retry"):
                    self._provider.live_retry = True
            return self._provider.detect(rgb)
        except (OptionalProviderUnavailableError, ModelIntegrityError, OSError) as exc:
            if self._fallback_factory is None or self._fallback_warning is not None:
                raise
            self.close()
            self._fallback_warning = f"Live ONNX geometry unavailable. Using Haar. {exc}"
            self._provider = self._fallback_factory()
            return self._provider.detect(rgb)

    def analyze(self, frame: LiveFrame, needs_lips: bool) -> KeyframeAnalysis:
        start = perf_counter_ns()
        face = self._detect(frame.rgb)
        pose, pose_warning = (
            fit_geometry_pose(face)
            if self._pose_glasses and face is not None and face.provider_name == "onnx_landmarker"
            else (None, None)
        )
        detected = perf_counter_ns()
        lips, warning = None, None
        if face is not None and needs_lips:
            if _lip_visible(face):
                lips = self._segmenter.segment_lips(frame.rgb, face)
                if not np.any(lips[0] > 0):
                    lips = None
                    warning = "Lip coverage is empty."
            else:
                warning = "Lip geometry is unavailable or clipped."
        segmented = perf_counter_ns()
        gray = _gray(frame.rgb)
        thumbnail = _thumbnail(frame.rgb)
        features = (
            _face_features(gray, face.bbox)
            if face is not None
            else (np.empty((0, 1, 2), np.float32))
        )
        for array in (gray, thumbnail, features, *(lips or ())):
            array.setflags(write=False)
        return KeyframeAnalysis(
            frame.generation,
            frame.sequence,
            frame.captured_ns,
            frame.source_shape,
            face,
            gray,
            thumbnail,
            features,
            lips,
            (detected - start) / 1e6,
            (segmented - detected) / 1e6,
            (perf_counter_ns() - start) / 1e6,
            warning,
            geometry_warning=self._fallback_warning,
            glasses_pose=pose,
            pose_warning=pose_warning,
            inference=getattr(self._provider, "execution", None),
            detection_rejection=getattr(self._provider, "last_rejection", None),
            retried=getattr(self._provider, "retried", False),
        )

    def close(self) -> None:
        provider, self._provider = self._provider, None
        self._fallback_warning = None
        if provider is not None:
            provider.close()


def hybrid_live_analyzer(compute: ComputeConfig = DEFAULT_COMPUTE) -> LiveAnalyzer:
    """Create the opt-in analyzer for the existing live-session worker lane."""
    return LiveAnalyzer(
        partial(OnnxFaceLandmarkerProvider, **compute.kwargs()),
        fallback_factory=ClassicalHaarGeometryProvider,
        pose_glasses=True,
    )


def _fit_similarity(first: np.ndarray, last: np.ndarray) -> np.ndarray | None:
    """Least-squares rotation and uniform scale, represented as a complex gain."""
    source = first[:, 0] + 1j * first[:, 1]
    dest = last[:, 0] + 1j * last[:, 1]
    centered = source - source.mean()
    variance = np.vdot(centered, centered).real
    if variance < 1:
        return None
    gain = np.vdot(centered, dest - dest.mean()) / variance
    shift = dest.mean() - gain * source.mean()
    return np.array([[gain.real, -gain.imag, shift.real], [gain.imag, gain.real, shift.imag]])


def _apply(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    return points @ matrix[:, :2].T + matrix[:, 2]


def _track(
    analysis: KeyframeAnalysis, current: np.ndarray, policy: TemporalPolicy
) -> tuple[np.ndarray | None, int]:
    points = analysis.features
    if len(points) < policy.min_features:
        return None, 0
    settings = {"winSize": (21, 21), "maxLevel": 2}
    moved, forward, _ = cv2.calcOpticalFlowPyrLK(analysis.gray, current, points, None, **settings)
    if moved is None or forward is None:
        return None, 0
    valid = forward.ravel().astype(bool) & np.isfinite(moved[:, 0]).all(axis=1)
    points, moved = points[valid], moved[valid]
    if len(points) < policy.min_features:
        return None, 0
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(current, analysis.gray, moved, None, **settings)
    if back is None or reverse is None:
        return None, 0
    agree = reverse.ravel().astype(bool) & (
        np.linalg.norm((points - back)[:, 0], axis=1) <= policy.max_forward_backward_px
    )
    first, last = points[agree, 0].astype(np.float64), moved[agree, 0].astype(np.float64)
    minimum = max(policy.min_features, math.ceil(0.60 * len(analysis.features)))
    if len(first) < minimum:
        return None, len(first)
    matrix = _fit_similarity(first, last)
    if matrix is None:
        return None, 0
    inliers = np.linalg.norm(_apply(matrix, first) - last, axis=1) <= policy.max_fit_error_px
    kept = int(inliers.sum())
    assert analysis.geometry is not None
    if kept < minimum or np.any(
        np.ptp(first[inliers], axis=0) < 0.22 * np.array(analysis.geometry.bbox[2:])
    ):
        return None, kept
    return _fit_similarity(first[inliers], last[inliers]), kept


def _transport_planes(planes: LipPlanes, matrix: np.ndarray) -> LipPlanes:
    """Transport both soft planes with one ROI resampling and a zero boundary."""
    outer, inner = planes
    bounds = mask_support_slices((outer > 0) | (inner > 0), pad=1)
    if bounds is None:
        return planes
    rows, cols = bounds
    corners = np.array(
        [(x, y) for y in (rows.start, rows.stop - 1) for x in (cols.start, cols.stop - 1)]
    )
    extent = _apply(matrix, corners)
    x0, y0 = np.maximum(0, np.floor(extent.min(axis=0)).astype(int) - 2)
    h, w = outer.shape
    x1, y1 = np.minimum((w, h), np.ceil(extent.max(axis=0)).astype(int) + 3)
    result = np.zeros((2, h, w), np.float32)
    if x1 > x0 and y1 > y0:
        warp = matrix.copy()
        warp[:, 2] = _apply(matrix, np.array([cols.start, rows.start])) - (x0, y0)
        local = cv2.warpAffine(
            np.stack((outer[bounds], inner[bounds]), axis=-1),
            warp,
            (int(x1 - x0), int(y1 - y0)),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )
        result[:, y0:y1, x0:x1] = local.transpose(2, 0, 1)
    result.setflags(write=False)
    return result[0], result[1]


def _mouth_changed(
    face: FaceGeometry, matrix: np.ndarray, old: np.ndarray, current: np.ndarray
) -> bool:
    contour = face.contours["outer_lips"]
    x0, y0 = contour.min(axis=0)
    x1, y1 = contour.max(axis=0)
    x, y = np.meshgrid(np.linspace(x0, x1, 22), np.linspace(y0, y1, 14))
    original = np.stack((x, y), axis=-1)
    mapped = _apply(matrix, original)
    original = original.astype(np.float32)
    mapped = mapped.astype(np.float32)
    before = cv2.remap(old, original, None, cv2.INTER_LINEAR).astype(np.float32)
    after = cv2.remap(current, mapped, None, cv2.INTER_LINEAR).astype(np.float32)
    return bool(np.mean(np.abs(before - after)) > 24)


def _rejected(reason: str, count: int = 0) -> ProjectedAnalysis:
    return ProjectedAnalysis(None, None, None, None, reason=reason, tracked_features=count)


def _rivals_still_smaller(
    keyframe: KeyframeAnalysis, thumb_delta: np.ndarray, scale: float
) -> bool:
    face = keyframe.geometry
    assert face is not None
    h, w = face.image_shape
    th, tw = thumb_delta.shape
    _, _, fw, fh = face.bbox
    for box in face.all_bboxes:
        if box == face.bbox:
            continue
        x, y, bw, bh = box
        if fw * fh * scale**2 < 1.15 * bw * bh:
            return False
        tile = thumb_delta[
            int(y * th / h) : math.ceil((y + bh) * th / h),
            int(x * tw / w) : math.ceil((x + bw) * tw / w),
        ]
        if not tile.size or tile.mean() > 0.045:
            return False
    return True


def project_analysis(
    keyframe: KeyframeAnalysis, frame: LiveFrame, policy: TemporalPolicy
) -> ProjectedAnalysis:
    """Validate motion against the original analysis frame, without accumulating drift."""
    if (
        frame.generation != keyframe.generation
        or frame.sequence < keyframe.sequence
        or frame.captured_ns < keyframe.captured_ns
        or frame.source_shape != keyframe.source_shape
        or frame.rgb.shape[:2] != keyframe.gray.shape
    ):
        return _rejected("Analysis belongs to a different frame stream or size.")
    if frame.captured_ns - keyframe.captured_ns > policy.max_age_seconds * 1e9:
        return _rejected("Analysis expired.")
    face = keyframe.geometry
    if face is None:
        return _rejected("Face not detected.")
    eyes = EyeAnchors.from_geometry(face)
    mouth = face.landmarks.get("mouth_center")
    ident = np.eye(2, 3)
    if frame.sequence == keyframe.sequence:
        return ProjectedAnalysis(
            eyes,
            mouth,
            keyframe.lips,
            ident,
            lip_warning=keyframe.lip_warning,
            glasses_pose=keyframe.glasses_pose,
            pose_warning=keyframe.pose_warning,
        )
    thumb = _thumbnail(frame.rgb)
    scene_delta = np.max(np.abs(thumb - keyframe.thumbnail), axis=2)
    if (
        scene_delta.mean() > 0.075
        or cv2.resize(scene_delta, (8, 6), interpolation=cv2.INTER_AREA).max() > 0.19
    ):
        return _rejected("Scene or illumination changed.")
    current = _gray(frame.rgb)
    matrix, count = _track(keyframe, current, policy)
    if matrix is None:
        return _rejected("Insufficient consistent face tracks.", count)
    x, y, w, h = face.bbox
    cx, cy = x + w / 2, y + h / 2
    center = np.array([cx, cy])
    scale = math.hypot(*matrix[:, 0])
    roll = math.degrees(math.atan2(matrix[1, 0], matrix[0, 0]))
    if (
        abs(scale - 1) > policy.max_scale_delta
        or abs(roll) > policy.max_roll_deg
        or np.linalg.norm(_apply(matrix, center) - center)
        > policy.max_translation_face_fraction * max(w, h)
    ):
        return _rejected(
            "Face translation, rotation or scale moved beyond the reuse limits.", count
        )
    if not _rivals_still_smaller(keyframe, scene_delta, scale):
        return _rejected("Face ranking or a secondary face changed.", count)
    if eyes is not None:
        left, right = _apply(matrix, np.asarray((eyes.left, eyes.right)))
        eyes = replace(eyes, left=tuple(left), right=tuple(right))
    lips, warning = keyframe.lips, keyframe.lip_warning
    if lips is not None:
        moved_contour = _apply(matrix, face.contours["outer_lips"])
        height, width = current.shape
        if (
            np.any(moved_contour < 2)
            or np.any(moved_contour > (width - 3, height - 3))
            or _mouth_changed(face, matrix, keyframe.gray, current)
        ):
            lips, warning = None, "Mouth appearance or visibility changed."
        else:
            lips = _transport_planes(lips, matrix)
    return ProjectedAnalysis(
        eyes,
        tuple(_apply(matrix, np.asarray(mouth))) if mouth is not None else None,
        lips,
        matrix,
        lip_warning=warning,
        tracked_features=count,
        glasses_pose=keyframe.glasses_pose,
        pose_warning=keyframe.pose_warning,
    )
