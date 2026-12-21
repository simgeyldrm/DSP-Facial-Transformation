"""Optional ML-based ONNX face detection (YuNet CNN) & 478-point Face Landmarker.

Classification & Licensing Note
-------------------------------
- YuNet (``face_detection_yunet_2023mar.onnx``) is a **trained CNN face detector**
  (MIT License, OpenCV Zoo), even when executed via ``cv2.FaceDetectorYN``.
- MediaPipe Face Landmarker ONNX (``face_landmarker_Nx3x256x256.onnx``) is an
  **ML-based 478-point facial landmark estimator** (Apache-2.0).
- Both are strictly optional and isolated from classical DSP transformations.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from dsp_facial_studio.core.image_io import validate_image
from dsp_facial_studio.vision.classical import select_primary_bbox
from dsp_facial_studio.vision.compute import DEFAULT_COMPUTE, ComputeConfig, ModelSession
from dsp_facial_studio.vision.contracts import (
    BoundingBoxOutsideImageError,
    FaceGeometry,
    GeometryProvider,
    clip_bbox_to_image,
)
from dsp_facial_studio.vision.model_registry import ensure_model_file


class OptionalProviderUnavailableError(ImportError):
    """Raised when an optional ML provider or its cached model is unavailable."""


def is_onnx_available() -> bool:
    """Return True if onnxruntime can be imported in the active environment."""
    try:
        import onnxruntime  # noqa: F401
    except Exception:
        return False
    return True


# Canonical MediaPipe 468/478-point contour rings (ordered loops/polylines).
# Note: MediaPipe names are subject-anatomical; viewer-left = MediaPipe right,
# viewer-right = MediaPipe left in unmirrored images.
_MP_FACE_OVAL_RING = (
    10,
    338,
    297,
    332,
    284,
    251,
    389,
    356,
    454,
    323,
    361,
    288,
    397,
    365,
    379,
    378,
    400,
    377,
    152,
    148,
    176,
    149,
    150,
    136,
    172,
    58,
    132,
    93,
    234,
    127,
    162,
    21,
    54,
    103,
    67,
    109,
)
_MP_JAWLINE_ARC = (
    234,
    93,
    132,
    58,
    172,
    136,
    150,
    149,
    176,
    148,
    152,
    377,
    400,
    378,
    379,
    365,
    397,
    288,
    361,
    323,
    454,
)
_MP_OUTER_LIPS_RING = (
    61,
    185,
    40,
    39,
    37,
    0,
    267,
    269,
    270,
    409,
    291,
    375,
    321,
    405,
    314,
    17,
    84,
    181,
    91,
    146,
)
_MP_INNER_LIPS_RING = (
    78,
    191,
    80,
    81,
    82,
    13,
    312,
    311,
    310,
    415,
    308,
    324,
    318,
    402,
    317,
    14,
    87,
    178,
    88,
    95,
)
# Viewer-left eye = MediaPipe anatomical right eye (33..133)
_MP_VIEWER_LEFT_EYE_RING = (
    33,
    246,
    161,
    160,
    159,
    158,
    157,
    173,
    133,
    155,
    154,
    153,
    145,
    144,
    163,
    7,
)
# Viewer-right eye = MediaPipe anatomical left eye (362..263)
_MP_VIEWER_RIGHT_EYE_RING = (
    362,
    398,
    384,
    385,
    386,
    387,
    388,
    466,
    263,
    249,
    390,
    373,
    374,
    380,
    381,
    382,
)
_MP_VIEWER_LEFT_BROW = (70, 63, 105, 66, 107, 55, 65, 52, 53, 46)
_MP_VIEWER_RIGHT_BROW = (300, 293, 334, 296, 336, 285, 295, 282, 283, 276)
_MP_NOSE_BRIDGE = (168, 6, 197, 195, 5, 4, 1)
_MP_VIEWER_LEFT_CHEEK = (116, 117, 118, 101, 205, 207, 187, 123)
_MP_VIEWER_RIGHT_CHEEK = (345, 346, 347, 330, 425, 427, 411, 352)


def _warp_square_roi(
    img_rgb_u8: np.ndarray,
    center_x: float,
    center_y: float,
    side: float,
    angle_deg: float,
    target_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample a roll-normalized square ROI at ``target_size x target_size`` in one warp."""
    half = 0.5 * side
    rad = math.radians(angle_deg)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)

    scale = side / float(target_size)
    # Inverse affine matrix mapping destination crop (u, v) -> source image (x, y)
    # Let (du, dv) = ((u - target/2)*scale, (v - target/2)*scale)
    # x = cx + du*cos - dv*sin, y = cy + du*sin + dv*cos
    a = scale * cos_a
    b = -scale * sin_a
    c = scale * sin_a
    d = scale * cos_a
    half_dst = 0.5 * float(target_size)
    tx = center_x - a * half_dst - b * half_dst
    ty = center_y - c * half_dst - d * half_dst
    inv_affine = np.array([[a, b, tx], [c, d, ty]], dtype=np.float64)

    _ = half
    crop = cv2.warpAffine(
        img_rgb_u8,
        inv_affine,
        (target_size, target_size),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return crop, inv_affine


class OnnxFaceLandmarkerProvider(GeometryProvider):
    """Persistent CNN YuNet detector + ONNX 478-point Face Landmarker."""

    name = "onnx_landmarker"
    is_ml = True

    def __init__(
        self,
        *,
        model_dir: Path | None = None,
        allow_download: bool = False,
        det_score_threshold: float = 0.6,
        presence_threshold: float = 0.5,
        det_max_dimension: int = 640,
        compute: ComputeConfig = DEFAULT_COMPUTE,
    ) -> None:
        try:
            import onnxruntime as ort
        except Exception as exc:
            raise OptionalProviderUnavailableError(
                f"ONNX Runtime could not be imported: {exc}"
            ) from exc

        try:
            yunet_path = ensure_model_file(
                "yunet", model_dir=model_dir, allow_download=allow_download
            )
            landmarker_path = ensure_model_file(
                "face_landmarker", model_dir=model_dir, allow_download=allow_download
            )
        except FileNotFoundError as exc:
            raise OptionalProviderUnavailableError(str(exc)) from exc

        self._det_max_dimension = det_max_dimension
        self._presence_threshold = presence_threshold
        self.live_retry = False
        self.retried = False
        self.last_rejection = None
        try:
            detector = cv2.FaceDetectorYN.create(
                str(yunet_path), "", (320, 320), float(det_score_threshold), 0.3, 5000
            )
            opts = ort.SessionOptions()
            opts.log_severity_level = 3
            session = ModelSession(landmarker_path, opts, compute)
            inputs = session.session.get_inputs()
            outputs = {output.name: output for output in session.session.get_outputs()}
            if (
                detector is None
                or len(inputs) != 1
                or inputs[0].type != "tensor(float)"
                or inputs[0].shape[1:] != [3, 256, 256]
                or any(
                    name not in outputs
                    or outputs[name].type != "tensor(float)"
                    or outputs[name].shape[1:] != shape
                    for name, shape in (("landmarks", [478, 3]), ("score", [1]))
                )
            ):
                raise ValueError("Unexpected YuNet detector or Face Landmarker tensor contract.")
        except Exception as exc:
            raise OptionalProviderUnavailableError(
                f"Cached ONNX models could not be initialized: {exc}"
            ) from exc

        self._detector: cv2.FaceDetectorYN | None = detector
        self._session: ModelSession | None = session
        self._input_name = inputs[0].name
        self._input_size = 256

    @property
    def execution(self):
        return self._session.execution if self._session is not None else None

    def close(self) -> None:
        self._session = None
        self._detector = None

    def _detect_with_yunet(
        self, img_bgr_u8: np.ndarray
    ) -> tuple[list[tuple[float, float, float, float]], dict[int, np.ndarray], list[float]]:
        height, width = img_bgr_u8.shape[:2]
        longest = max(height, width)
        if longest > self._det_max_dimension:
            scale = self._det_max_dimension / float(longest)
            det_w = max(32, int(round(width * scale)))
            det_h = max(32, int(round(height * scale)))
            det_img = cv2.resize(img_bgr_u8, (det_w, det_h), interpolation=cv2.INTER_AREA)
        else:
            scale = 1.0
            det_w, det_h = width, height
            det_img = img_bgr_u8

        detector = self._detector
        if detector is None:
            raise RuntimeError("YuNet detector is closed.")
        try:
            detector.setInputSize((det_w, det_h))
            _, faces = detector.detect(det_img)
        except cv2.error as exc:
            raise OptionalProviderUnavailableError(f"YuNet inference failed: {exc}") from exc
        if faces is None or len(faces) == 0:
            return [], {}, []

        inv_scale = 1.0 / scale
        boxes: list[tuple[float, float, float, float]] = []
        keypoints_map: dict[int, np.ndarray] = {}
        scores: list[float] = []
        for row in faces:
            bx, by, bw, bh = (float(v) * inv_scale for v in row[:4])
            try:
                box = clip_bbox_to_image((bx, by, bw, bh), height, width)
            except BoundingBoxOutsideImageError:
                continue
            # YuNet keypoints: [right_eye(viewer_left), left_eye(viewer_right),
            # nose, right_mouth, left_mouth]
            kps = np.array(
                [
                    [row[4] * inv_scale, row[5] * inv_scale],
                    [row[6] * inv_scale, row[7] * inv_scale],
                    [row[8] * inv_scale, row[9] * inv_scale],
                    [row[10] * inv_scale, row[11] * inv_scale],
                    [row[12] * inv_scale, row[13] * inv_scale],
                ],
                dtype=np.float32,
            )
            keypoints_map[len(boxes)] = kps
            boxes.append(box)
            scores.append(float(row[14]))
        return boxes, keypoints_map, scores

    def detect(
        self,
        img_rgb: np.ndarray,
        *,
        manual_box: tuple[float, float, float, float] | None = None,
    ) -> FaceGeometry | None:
        if self._session is None:
            raise RuntimeError("OnnxFaceLandmarkerProvider session is closed.")
        self.last_rejection = None
        self.retried = False
        validate_image(img_rgb, allow_gray=True, allow_rgb=True)
        height, width = img_rgb.shape[:2]

        if img_rgb.ndim == 2:
            rgb_u8 = np.repeat(
                np.clip(img_rgb[:, :, np.newaxis] * 255.0, 0.0, 255.0).astype(np.uint8), 3, axis=2
            )
        else:
            rgb_u8 = np.clip(img_rgb * 255.0, 0.0, 255.0).astype(np.uint8)

        if manual_box is not None:
            primary = clip_bbox_to_image(manual_box, height, width)
            all_boxes = (primary,)
            kps_eye_pair: np.ndarray | None = None
            det_score = 0.85
        else:
            bgr_u8 = rgb_u8[:, :, ::-1]
            raw_boxes, kps_map, scores = self._detect_with_yunet(bgr_u8)
            if not raw_boxes:
                self.last_rejection = "yunet_missing"
                return None
            primary, all_boxes = select_primary_bbox(raw_boxes, height, width)
            best_idx = min(
                range(len(raw_boxes)),
                key=lambda idx: sum(
                    abs(a - b) for a, b in zip(raw_boxes[idx], primary, strict=True)
                ),
            )
            kps_eye_pair = kps_map[best_idx][:2]
            det_score = scores[best_idx]
        result = self._estimate_landmarks(
            rgb_u8, primary, all_boxes, kps_eye_pair, det_score, manual_box is not None
        )
        if (
            result is None
            and self.live_retry
            and self.last_rejection == "landmark_presence"
            and kps_eye_pair is not None
            and det_score >= 0.8
        ):
            # One independent, tighter crop from THIS YuNet detection. Same
            # model, presence threshold, box provenance and downstream PnP.
            self.retried = True
            result = self._estimate_landmarks(
                rgb_u8, primary, all_boxes, kps_eye_pair, det_score, False, eye_crop=True
            )
            if result is not None:
                self.last_rejection = None
        return result

    def _estimate_landmarks(
        self,
        rgb_u8: np.ndarray,
        primary: tuple[float, float, float, float],
        all_boxes: tuple[tuple[float, float, float, float], ...],
        kps_eye_pair: np.ndarray | None,
        det_score: float,
        manual_box_given: bool,
        *,
        eye_crop: bool = False,
    ) -> FaceGeometry | None:
        session = self._session
        if session is None:
            raise RuntimeError("OnnxFaceLandmarkerProvider session is closed.")
        height, width = rgb_u8.shape[:2]
        px, py, pw, ph = primary
        cx = px + 0.5 * pw
        cy = py + 0.5 * ph
        side = 1.5 * max(pw, ph)
        angle_deg = 0.0
        if kps_eye_pair is not None:
            dx = float(kps_eye_pair[1, 0] - kps_eye_pair[0, 0])
            dy = float(kps_eye_pair[1, 1] - kps_eye_pair[0, 1])
            if math.hypot(dx, dy) > 1.0:
                angle_deg = math.degrees(math.atan2(dy, dx))
                if eye_crop:
                    # Eye line near 40% of crop height. Clamp the extent in yaw.
                    side = float(np.clip(3.35 * math.hypot(dx, dy), 1.12 * max(pw, ph), side))
                    cx, cy = kps_eye_pair.mean(axis=0) + np.array([-dy, dx]) * 0.32

        crop_rgb, inv_affine = _warp_square_roi(rgb_u8, cx, cy, side, angle_deg, self._input_size)
        blob = np.transpose(crop_rgb.astype(np.float32) / np.float32(255.0), (2, 0, 1))[
            np.newaxis, ...
        ]

        try:
            raw_landmarks, raw_logits = session.run(
                ["landmarks", "score"], {self._input_name: blob}
            )
        except Exception as exc:
            raise OptionalProviderUnavailableError(
                f"Face Landmarker inference failed: {exc}"
            ) from exc
        if (
            raw_landmarks.shape != (1, 478, 3)
            or raw_logits.shape != (1, 1)
            or not (np.isfinite(raw_landmarks).all() and np.isfinite(raw_logits).all())
        ):
            raise OptionalProviderUnavailableError("Invalid Face Landmarker inference output.")
        logit = float(np.ravel(raw_logits)[0])
        presence = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, logit))))
        if presence < self._presence_threshold:
            self.last_rejection = "landmark_presence"
            return None

        pts_3d = np.asarray(raw_landmarks[0], dtype=np.float64).copy()
        pts_3d[:, :2] = pts_3d[:, :2] @ inv_affine[:, :2].T + inv_affine[:, 2]
        pts_3d[:, 2] *= side / float(self._input_size)
        dense = pts_3d.astype(np.float32)

        left_eye_pts = dense[list(_MP_VIEWER_LEFT_EYE_RING), :2]
        right_eye_pts = dense[list(_MP_VIEWER_RIGHT_EYE_RING), :2]
        left_eye_center = (float(left_eye_pts[:, 0].mean()), float(left_eye_pts[:, 1].mean()))
        right_eye_center = (float(right_eye_pts[:, 0].mean()), float(right_eye_pts[:, 1].mean()))
        iod = math.hypot(
            right_eye_center[0] - left_eye_center[0], right_eye_center[1] - left_eye_center[1]
        )
        roll_deg = math.degrees(
            math.atan2(
                right_eye_center[1] - left_eye_center[1],
                right_eye_center[0] - left_eye_center[0],
            )
        )

        left_brow_pts = dense[list(_MP_VIEWER_LEFT_BROW), :2]
        right_brow_pts = dense[list(_MP_VIEWER_RIGHT_BROW), :2]
        outer_lips_pts = dense[list(_MP_OUTER_LIPS_RING), :2]
        inner_lips_pts = dense[list(_MP_INNER_LIPS_RING), :2]
        left_cheek_pts = dense[list(_MP_VIEWER_LEFT_CHEEK), :2]
        right_cheek_pts = dense[list(_MP_VIEWER_RIGHT_CHEEK), :2]

        landmarks = {
            "left_eye_center": left_eye_center,
            "right_eye_center": right_eye_center,
            "left_eyebrow_center": (
                float(left_brow_pts[:, 0].mean()),
                float(left_brow_pts[:, 1].mean()),
            ),
            "right_eyebrow_center": (
                float(right_brow_pts[:, 0].mean()),
                float(right_brow_pts[:, 1].mean()),
            ),
            "nose_tip": (float(dense[1, 0]), float(dense[1, 1])),
            "mouth_center": (
                float(outer_lips_pts[:, 0].mean()),
                float(outer_lips_pts[:, 1].mean()),
            ),
            "mouth_left": (float(dense[61, 0]), float(dense[61, 1])),
            "mouth_right": (float(dense[291, 0]), float(dense[291, 1])),
            "chin": (float(dense[152, 0]), float(dense[152, 1])),
            "forehead": (float(dense[10, 0]), float(dense[10, 1])),
            "left_cheek": (float(left_cheek_pts[:, 0].mean()), float(left_cheek_pts[:, 1].mean())),
            "right_cheek": (
                float(right_cheek_pts[:, 0].mean()),
                float(right_cheek_pts[:, 1].mean()),
            ),
        }
        landmark_sources = dict.fromkeys(landmarks, "detected")
        if manual_box_given:
            warnings = ("Face box was manually specified; dense 478 landmarks detected via ONNX.",)
        else:
            warnings = ()

        contours = {
            "face_oval": dense[list(_MP_FACE_OVAL_RING), :2],
            "jawline": dense[list(_MP_JAWLINE_ARC), :2],
            "left_eye": left_eye_pts,
            "right_eye": right_eye_pts,
            "left_eyebrow": left_brow_pts,
            "right_eyebrow": right_brow_pts,
            "nose_bridge": dense[list(_MP_NOSE_BRIDGE), :2],
            "outer_lips": outer_lips_pts,
            "inner_lips": inner_lips_pts,
            "left_cheek_region": left_cheek_pts,
            "right_cheek_region": right_cheek_pts,
        }

        return FaceGeometry(
            image_shape=(height, width),
            bbox=primary,
            all_bboxes=all_boxes,
            landmarks=landmarks,
            landmark_sources=landmark_sources,
            contours=contours,
            interocular_distance=float(iod),
            roll_angle_deg=float(roll_deg),
            provider_name=self.name,
            confidence=float(min(det_score, presence)),
            is_estimated=False,
            dense_landmarks=dense,
            warnings=warnings,
        )
