"""Classical Haar Cascade and manual facial geometry providers.

Limitations (Classical Haar & Proportional Fallback)
--------------------------------------------------
- Haar cascades are trained on frontal upright faces and degrade rapidly under
  large yaw/pitch (>25 deg), heavy occlusion (sunglasses, masks), or harsh
  backlighting.
- Only the face bounding box and (when visible) bilateral eye centers are
  directly detected; remaining contours and landmarks are anatomically
  constrained estimates and are explicitly flagged ``"estimated"``.
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from dsp_facial_studio.core.image_io import validate_image
from dsp_facial_studio.vision.contracts import (
    Box,
    FaceGeometry,
    GeometryProvider,
    LandmarkSource,
    PartLocation,
    clip_bbox_to_image,
)
from dsp_facial_studio.vision.facial_parts import localize_mouth, localize_nose


def select_primary_bbox(
    boxes: np.ndarray | list[tuple[float, float, float, float]],
    height: int,
    width: int,
) -> tuple[tuple[float, float, float, float], tuple[tuple[float, float, float, float], ...]]:
    """Select the primary face deterministically: largest area, then center proximity."""
    if len(boxes) == 0:
        raise ValueError("Cannot select primary bbox from empty list.")
    img_cx = width * 0.5
    img_cy = height * 0.5
    clipped = [clip_bbox_to_image(tuple(float(v) for v in b[:4]), height, width) for b in boxes]

    def _score(box: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        x, y, w, h = box
        area = w * h
        cx = x + 0.5 * w
        cy = y + 0.5 * h
        dist_sq = (cx - img_cx) ** 2 + (cy - img_cy) ** 2
        return (area, -dist_sq, -y, -x)

    best = max(clipped, key=_score)
    ordered = tuple(sorted(clipped, key=_score, reverse=True))
    return best, ordered


def _rotate_offset(
    origin: tuple[float, float],
    dx: float,
    dy: float,
    ux: tuple[float, float],
    uy: tuple[float, float],
) -> tuple[float, float]:
    return (origin[0] + dx * ux[0] + dy * uy[0], origin[1] + dx * ux[1] + dy * uy[1])


def _ellipse_points(
    center: tuple[float, float],
    rx: float,
    ry: float,
    ux: tuple[float, float],
    uy: tuple[float, float],
    num_pts: int = 24,
    start_angle: float = 0.0,
    end_angle: float = 2.0 * math.pi,
    endpoint: bool = False,
) -> np.ndarray:
    angles = np.linspace(start_angle, end_angle, num_pts, endpoint=endpoint, dtype=np.float32)
    pts = np.empty((num_pts, 2), dtype=np.float32)
    for idx, theta in enumerate(angles):
        lx = rx * math.cos(float(theta))
        ly = ry * math.sin(float(theta))
        pts[idx, 0] = center[0] + lx * ux[0] + ly * uy[0]
        pts[idx, 1] = center[1] + lx * ux[1] + ly * uy[1]
    return pts


def build_anatomical_geometry(
    *,
    image_shape: tuple[int, int],
    bbox: tuple[float, float, float, float],
    all_bboxes: tuple[tuple[float, float, float, float], ...],
    left_eye_center: tuple[float, float] | None,
    right_eye_center: tuple[float, float] | None,
    eyes_detected: bool,
    provider_name: str,
    confidence: float,
    manual_landmarks: dict[str, tuple[float, float]] | None = None,
    warnings: tuple[str, ...] = (),
    parts: tuple[PartLocation, ...] = (),
) -> FaceGeometry:
    """Build anatomically constrained landmarks & contours anchored on eye line + box."""
    height, width = image_shape
    x, y, w, h = clip_bbox_to_image(bbox, height, width)

    if left_eye_center is None or right_eye_center is None:
        left_eye = (x + 0.30 * w, y + 0.38 * h)
        right_eye = (x + 0.70 * w, y + 0.38 * h)
        eye_source: LandmarkSource = "estimated"
    else:
        left_eye = left_eye_center
        right_eye = right_eye_center
        eye_source = "detected" if eyes_detected else "estimated"

    dx = right_eye[0] - left_eye[0]
    dy = right_eye[1] - left_eye[1]
    iod = math.hypot(dx, dy)
    if iod < 4.0:
        iod = max(4.0, 0.40 * w)
        ux = (1.0, 0.0)
        uy = (0.0, 1.0)
        roll_deg = 0.0
    else:
        ux = (dx / iod, dy / iod)
        # Image-down perpendicular axis (90 deg clockwise in image coordinates)
        uy = (-ux[1], ux[0])
        roll_deg = math.degrees(math.atan2(dy, dx))

    eye_mid = (0.5 * (left_eye[0] + right_eye[0]), 0.5 * (left_eye[1] + right_eye[1]))

    # Facial proportions normalized by interocular distance (iod) and face height h.
    # Anchored on eye_mid so oversized lower boxes do not drag mouth onto the chin.
    nose_dist = min(0.64 * iod, 0.28 * h)
    mouth_dist = min(1.06 * iod, 0.43 * h)
    chin_dist = min(1.62 * iod, 0.62 * h)
    brow_dist = -min(0.28 * iod, 0.12 * h)

    nose_tip = _rotate_offset(eye_mid, 0.0, nose_dist, ux, uy)
    mouth_center = _rotate_offset(eye_mid, 0.0, mouth_dist, ux, uy)
    mouth_half_w = min(0.42 * iod, 0.21 * w)
    mouth_left = _rotate_offset(mouth_center, -mouth_half_w, 0.0, ux, uy)
    mouth_right = _rotate_offset(mouth_center, mouth_half_w, 0.0, ux, uy)
    chin = _rotate_offset(eye_mid, 0.0, chin_dist, ux, uy)
    forehead = _rotate_offset(eye_mid, 0.0, -min(0.75 * iod, 0.30 * h), ux, uy)
    left_cheek = _rotate_offset(eye_mid, -0.62 * iod, 0.58 * iod, ux, uy)
    right_cheek = _rotate_offset(eye_mid, 0.62 * iod, 0.58 * iod, ux, uy)
    left_brow_center = _rotate_offset(left_eye, 0.0, brow_dist, ux, uy)
    right_brow_center = _rotate_offset(right_eye, 0.0, brow_dist, ux, uy)

    landmarks: dict[str, tuple[float, float]] = {
        "left_eye_center": left_eye,
        "right_eye_center": right_eye,
        "left_eyebrow_center": left_brow_center,
        "right_eyebrow_center": right_brow_center,
        "nose_tip": nose_tip,
        "mouth_center": mouth_center,
        "mouth_left": mouth_left,
        "mouth_right": mouth_right,
        "chin": chin,
        "forehead": forehead,
        "left_cheek": left_cheek,
        "right_cheek": right_cheek,
    }
    landmark_sources: dict[str, LandmarkSource] = {
        k: (eye_source if k in ("left_eye_center", "right_eye_center") else "estimated")
        for k in landmarks
    }

    mouth_box: Box | None = None
    for part in parts:
        if part.source != "heuristic" or part.box is None:
            continue
        px, py, pw, ph = part.box
        if part.name == "nose":
            landmarks["nose_tip"] = (px + 0.5 * pw, py + 0.7 * ph)
            landmark_sources["nose_tip"] = "heuristic"
        elif part.name == "mouth":
            mouth_box = part.box
            mouth_half_w = 0.42 * pw
            for name, share in (("mouth_left", 0.08), ("mouth_center", 0.5), ("mouth_right", 0.92)):
                landmarks[name] = (px + share * pw, py + 0.5 * ph)
                landmark_sources[name] = "heuristic"

    if manual_landmarks:
        for name, pt in manual_landmarks.items():
            if name in landmarks:
                landmarks[name] = (float(pt[0]), float(pt[1]))
                landmark_sources[name] = "manual"
        # Recompute eye metrics if manual eye points provided
        if "left_eye_center" in manual_landmarks or "right_eye_center" in manual_landmarks:
            le = landmarks["left_eye_center"]
            re = landmarks["right_eye_center"]
            iod = math.hypot(re[0] - le[0], re[1] - le[1])
            roll_deg = math.degrees(math.atan2(re[1] - le[1], re[0] - le[0])) if iod > 1e-3 else 0.0

    oval_center = (
        0.5 * (forehead[0] + chin[0]),
        0.5 * (forehead[1] + chin[1]),
    )
    oval_rx = max(0.46 * w, 0.95 * iod)
    oval_ry = max(0.54 * h, 1.18 * iod)
    face_oval = _ellipse_points(oval_center, oval_rx, oval_ry, ux, uy, num_pts=36)

    jawline = _ellipse_points(
        oval_center,
        oval_rx,
        oval_ry,
        ux,
        uy,
        num_pts=17,
        start_angle=0.10 * math.pi,
        end_angle=0.90 * math.pi,
        endpoint=True,
    )

    eye_rx = max(4.0, 0.24 * iod)
    eye_ry = max(2.5, 0.11 * iod)
    left_eye_poly = _ellipse_points(landmarks["left_eye_center"], eye_rx, eye_ry, ux, uy, 16)
    right_eye_poly = _ellipse_points(landmarks["right_eye_center"], eye_rx, eye_ry, ux, uy, 16)

    brow_rx = max(5.0, 0.30 * iod)
    brow_ry = max(2.0, 0.06 * iod)
    left_brow_poly = _ellipse_points(
        landmarks["left_eyebrow_center"],
        brow_rx,
        brow_ry,
        ux,
        uy,
        num_pts=9,
        start_angle=math.pi * 1.1,
        end_angle=math.pi * 1.9,
        endpoint=True,
    )
    right_brow_poly = _ellipse_points(
        landmarks["right_eyebrow_center"],
        brow_rx,
        brow_ry,
        ux,
        uy,
        num_pts=9,
        start_angle=math.pi * 1.1,
        end_angle=math.pi * 1.9,
        endpoint=True,
    )

    lip_ry = max(1.5, 0.55 * mouth_box[3]) if mouth_box else max(3.5, 0.18 * iod)
    outer_lips = _ellipse_points(
        landmarks["mouth_center"], mouth_half_w, lip_ry, ux, uy, num_pts=20
    )
    inner_lips = _ellipse_points(
        landmarks["mouth_center"], 0.72 * mouth_half_w, 0.38 * lip_ry, ux, uy, num_pts=16
    )

    nose_bridge = np.array(
        [
            eye_mid,
            _rotate_offset(eye_mid, 0.0, 0.5 * nose_dist, ux, uy),
            landmarks["nose_tip"],
        ],
        dtype=np.float32,
    )

    cheek_rx = max(5.0, 0.28 * iod)
    cheek_ry = max(4.0, 0.20 * iod)
    left_cheek_poly = _ellipse_points(landmarks["left_cheek"], cheek_rx, cheek_ry, ux, uy, 14)
    right_cheek_poly = _ellipse_points(landmarks["right_cheek"], cheek_rx, cheek_ry, ux, uy, 14)

    contours = {
        "face_oval": face_oval,
        "jawline": jawline,
        "left_eye": left_eye_poly,
        "right_eye": right_eye_poly,
        "left_eyebrow": left_brow_poly,
        "right_eyebrow": right_brow_poly,
        "nose_bridge": nose_bridge,
        "outer_lips": outer_lips,
        "inner_lips": inner_lips,
        "left_cheek_region": left_cheek_poly,
        "right_cheek_region": right_cheek_poly,
    }

    return FaceGeometry(
        image_shape=image_shape,
        bbox=(x, y, w, h),
        all_bboxes=all_bboxes,
        landmarks=landmarks,
        landmark_sources=landmark_sources,
        contours=contours,
        interocular_distance=float(iod),
        roll_angle_deg=float(roll_deg),
        provider_name=provider_name,
        confidence=float(confidence),
        is_estimated=True,
        dense_landmarks=None,
        warnings=warnings,
        parts=parts,
    )


class ClassicalHaarGeometryProvider(GeometryProvider):
    """Persistent OpenCV Haar Cascade face & eye detector with anatomical fallback."""

    name = "classical_haar"
    is_ml = False

    def __init__(self, *, localize_parts: bool = False) -> None:
        self._localize_parts = localize_parts
        if localize_parts:
            self.name = "classical_parts"
        cascade_dir = Path(cv2.data.haarcascades)
        self._face_default = self._load_cascade(cascade_dir / "haarcascade_frontalface_default.xml")
        self._face_alt2 = self._load_cascade(cascade_dir / "haarcascade_frontalface_alt2.xml")
        self._eye_glasses = self._load_cascade(cascade_dir / "haarcascade_eye_tree_eyeglasses.xml")
        self._eye_default = self._load_cascade(cascade_dir / "haarcascade_eye.xml")

    @staticmethod
    def _load_cascade(path: Path) -> cv2.CascadeClassifier:
        if not path.is_file():
            raise FileNotFoundError(f"OpenCV Haar cascade XML not found: {path}")
        clf = cv2.CascadeClassifier(str(path))
        if clf.empty():
            raise RuntimeError(f"Failed to load OpenCV Haar cascade XML: {path}")
        return clf

    @staticmethod
    def _eye_center(box: Box | None) -> tuple[float, float] | None:
        if box is None:
            return None
        x, y, w, h = box
        return x + 0.5 * w, y + 0.5 * h

    def _detect_eye_in_roi(
        self, gray_u8: np.ndarray, roi_box: tuple[int, int, int, int]
    ) -> tuple[float, float] | None:
        return self._eye_center(self._detect_eye_box(gray_u8, roi_box))

    def _detect_eye_box(
        self, gray_u8: np.ndarray, roi_box: tuple[int, int, int, int]
    ) -> Box | None:
        rx, ry, rw, rh = roi_box
        if rw < 12 or rh < 12:
            return None
        patch = gray_u8[ry : ry + rh, rx : rx + rw]
        min_eye = max(10, int(round(0.18 * min(rw, rh))))
        for clf in (self._eye_default, self._eye_glasses):
            eyes = clf.detectMultiScale(
                patch,
                scaleFactor=1.1,
                minNeighbors=4,
                minSize=(min_eye, min_eye),
            )
            if len(eyes) > 0:
                # Choose largest eye detection within ROI
                areas = [int(ew) * int(eh) for (_, _, ew, eh) in eyes]
                ex, ey, ew, eh = eyes[int(np.argmax(areas))]
                return float(rx + ex), float(ry + ey), float(ew), float(eh)
        return None

    def _detect_face_boxes(self, gray_eq: np.ndarray) -> np.ndarray | tuple:
        height, width = gray_eq.shape
        min_face = max(24, int(round(0.08 * min(height, width))))
        boxes = self._face_default.detectMultiScale(
            gray_eq, scaleFactor=1.1, minNeighbors=5, minSize=(min_face, min_face)
        )
        if len(boxes) == 0:
            boxes = self._face_alt2.detectMultiScale(
                gray_eq, scaleFactor=1.1, minNeighbors=4, minSize=(min_face, min_face)
            )
        return boxes

    def detect(
        self,
        img_rgb: np.ndarray,
        *,
        manual_box: tuple[float, float, float, float] | None = None,
    ) -> FaceGeometry | None:
        validate_image(img_rgb, allow_gray=True, allow_rgb=True)
        height, width = img_rgb.shape[:2]

        if img_rgb.ndim == 3:
            gray = cv2.cvtColor(
                np.clip(img_rgb * 255.0, 0.0, 255.0).astype(np.uint8), cv2.COLOR_RGB2GRAY
            )
        else:
            gray = np.clip(img_rgb * 255.0, 0.0, 255.0).astype(np.uint8)
        gray_eq = cv2.equalizeHist(gray)

        warnings: list[str] = []
        if manual_box is not None:
            primary = clip_bbox_to_image(manual_box, height, width)
            all_boxes = (primary,)
            base_conf = 0.60
        else:
            boxes = self._detect_face_boxes(gray_eq)
            if len(boxes) == 0:
                return None
            primary, all_boxes = select_primary_bbox(boxes, height, width)
            base_conf = 0.72

        x, y, w, h = primary
        left_roi = (
            max(0, int(round(x))),
            max(0, int(round(y + 0.16 * h))),
            max(1, int(round(0.52 * w))),
            max(1, int(round(0.42 * h))),
        )
        right_roi = (
            max(0, int(round(x + 0.48 * w))),
            max(0, int(round(y + 0.16 * h))),
            max(1, int(round(0.52 * w))),
            max(1, int(round(0.42 * h))),
        )
        # Clamp ROI sizes to image bounds
        left_roi = (
            left_roi[0],
            left_roi[1],
            min(left_roi[2], width - left_roi[0]),
            min(left_roi[3], height - left_roi[1]),
        )
        right_roi = (
            right_roi[0],
            right_roi[1],
            min(right_roi[2], width - right_roi[0]),
            min(right_roi[3], height - right_roi[1]),
        )

        left_box = right_box = None
        if self._localize_parts:
            left_box = self._detect_eye_box(gray_eq, left_roi)
            right_box = self._detect_eye_box(gray_eq, right_roi)
            le, re = self._eye_center(left_box), self._eye_center(right_box)
        else:
            le = self._detect_eye_in_roi(gray_eq, left_roi)
            re = self._detect_eye_in_roi(gray_eq, right_roi)

        eyes_valid = False
        if le is not None and re is not None:
            iod = math.hypot(re[0] - le[0], re[1] - le[1])
            if re[0] > le[0] and (0.20 * w <= iod <= 0.70 * w) and abs(re[1] - le[1]) <= 0.28 * h:
                eyes_valid = True
            else:
                warnings.append("Detected eye candidates failed anatomical symmetry constraints.")
                le, re = None, None
        else:
            warnings.append("Eye cascade fell back to anatomical box estimates.")

        parts: tuple[PartLocation, ...] = ()
        if self._localize_parts:
            eye_pair = (le, re) if eyes_valid and le is not None and re is not None else None
            nose = localize_nose(img_rgb, primary, eye_pair)
            mouth = localize_mouth(img_rgb, primary, eye_pair)
            if nose.box and mouth.box and nose.box[1] + nose.box[3] >= mouth.box[1]:
                nose = replace(
                    nose, box=None, source="unavailable", reason="nose and mouth boxes overlap"
                )
                mouth = replace(
                    mouth, box=None, source="unavailable", reason="nose and mouth boxes overlap"
                )
            for part in (nose, mouth):
                if part.box is None:
                    warnings.append(
                        f"{part.name.title()} estimated ({part.reason}). "
                        "Use Manual geometry to adjust it."
                    )
            parts = (nose, mouth)
            if eyes_valid:
                parts = (
                    PartLocation("left_eye", left_box, "detected"),
                    PartLocation("right_eye", right_box, "detected"),
                    *parts,
                )
        confidence = min(1.0, base_conf + (0.15 if eyes_valid else -0.15))
        return build_anatomical_geometry(
            image_shape=(height, width),
            bbox=primary,
            all_bboxes=all_boxes,
            left_eye_center=le if eyes_valid else None,
            right_eye_center=re if eyes_valid else None,
            eyes_detected=eyes_valid,
            provider_name=self.name,
            confidence=confidence,
            warnings=tuple(warnings),
            parts=parts,
        )


class ManualGeometryProvider(GeometryProvider):
    """Explicit manual face-box and optional landmark override provider (zero ML)."""

    name = "manual"
    is_ml = False

    def __init__(
        self,
        default_box: tuple[float, float, float, float] | None = None,
        manual_landmarks: dict[str, tuple[float, float]] | None = None,
    ) -> None:
        self.default_box = default_box
        self.manual_landmarks = manual_landmarks

    def detect(
        self,
        img_rgb: np.ndarray,
        *,
        manual_box: tuple[float, float, float, float] | None = None,
    ) -> FaceGeometry | None:
        validate_image(img_rgb, allow_gray=True, allow_rgb=True)
        box = manual_box if manual_box is not None else self.default_box
        if box is None:
            return None
        height, width = img_rgb.shape[:2]
        clipped = clip_bbox_to_image(box, height, width)
        return build_anatomical_geometry(
            image_shape=(height, width),
            bbox=clipped,
            all_bboxes=(clipped,),
            left_eye_center=None,
            right_eye_center=None,
            eyes_detected=False,
            provider_name=self.name,
            confidence=0.65,
            manual_landmarks=self.manual_landmarks,
            warnings=("Manual face bounding box; contours are anatomically estimated.",),
        )
