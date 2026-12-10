"""Deterministic pinhole pose from a sparse, rigid subset of MediaPipe landmarks."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import cv2
import numpy as np

from dsp_facial_studio.vision.contracts import FaceGeometry

# Subset of Google's Apache-2.0 canonical face vertices (v0.10.21).
# Fixed reference coordinates only. The landmarker z output is not used as depth.
# First ten are the PnP observations. The remaining points form a depth proxy.
_VERTICES = {
    33: (-4.445859, 2.663991, 3.173422),
    133: (-1.856432, 2.585245, 3.757904),
    362: (1.856432, 2.585245, 3.757904),
    263: (4.445859, 2.663991, 3.173422),
    168: (0.0, 3.271027, 5.236015),
    6: (0.0, 2.473255, 5.788627),
    197: (0.0, 1.728369, 6.316750),
    1: (0.0, -1.126865, 7.475604),
    122: (-0.563221, 2.307693, 5.566789),
    351: (0.563221, 2.307693, 5.566789),
    10: (0.0, 8.261778, 4.481535),
    54: (-6.279331, 6.615427, 1.425850),
    284: (6.279331, 6.615427, 1.425850),
    127: (-7.743095, 2.364999, -2.005167),
    356: (7.743095, 2.364999, -2.005167),
    234: (-7.664182, 0.673132, -2.435867),
    454: (7.664182, 0.673132, -2.435867),
    93: (-7.542244, -1.049282, -2.431321),
    323: (7.542244, -1.049282, -2.431321),
    50: (-4.765501, -0.701554, 3.534632),
    280: (4.765501, -0.701554, 3.534632),
    98: (-1.405627, -1.714196, 5.241087),
    327: (1.405627, -1.714196, 5.241087),
}
_CENTER = np.array([0.0, 2.624618, 3.465663])
_CV_AXES = np.array([1.0, -1.0, -1.0])
POSE_IDS = tuple(_VERTICES)[:10]
POSE_POINTS = (np.array([_VERTICES[i] for i in POSE_IDS]) - _CENTER) * _CV_AXES
POSE_POINTS.setflags(write=False)
BRIDGE_ID = 168


def reference_point(index: int) -> np.ndarray:
    """Canonical point in x-right, y-down, z-away coordinates, centered on the eyes."""
    return (np.asarray(_VERTICES[index]) - _CENTER) * _CV_AXES


def camera_matrix(shape: tuple[int, int]) -> np.ndarray:
    """Approximate intrinsics in working pixels, with no lens distortion."""
    h, w = shape
    f = 1.15 * max(w, h)
    return np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1]])


@dataclass(frozen=True, eq=False)
class HeadPose:
    rotation: np.ndarray
    translation: np.ndarray
    camera: np.ndarray
    shape: tuple[int, int]
    rms_px: float
    max_error_px: float
    bridge_error_px: float
    yaw_deg: float
    pitch_deg: float
    roll_deg: float
    eyewear_fit: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)

    def project(
        self, points: np.ndarray, screen_transform: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return image positions and camera-space depth, optionally transported in 2D."""
        xyz = points @ self.rotation.T + self.translation
        xy = (xyz[..., :2] / xyz[..., 2, None]) * self.camera[0, 0] + self.camera[:2, 2]
        if screen_transform is not None:
            xy = xy @ screen_transform[:, :2].T + screen_transform[:, 2]
        return xy, xyz[..., 2]


def solve_head_pose(
    pixels: np.ndarray, shape: tuple[int, int], confidence: float
) -> tuple[HeadPose | None, str | None]:
    """Fit SQPnP then refine deterministically. Gate visibility, fit and orientation."""
    h, w = shape
    pixels = np.ascontiguousarray(pixels, dtype=np.float64)
    if (
        pixels.shape != (len(POSE_IDS), 2)
        or not np.isfinite(pixels).all()
        or not 0.55 <= confidence <= 1.0
        or np.any(pixels <= 1)
        or np.any(pixels >= (w - 2, h - 2))
    ):
        return None, "Glasses pose needs confident, visible eye and nose landmarks."
    eye_vector = pixels[2:4].mean(axis=0) - pixels[:2].mean(axis=0)
    iod = float(np.linalg.norm(eye_vector))
    if iod < 16 or eye_vector[0] <= 0:
        return None, "Glasses pose needs separated, correctly ordered eyes."

    camera = camera_matrix(shape)
    try:
        ok, rvec, tvec = cv2.solvePnP(POSE_POINTS, pixels, camera, None, flags=cv2.SOLVEPNP_SQPNP)
        if not ok:
            return None, "Glasses pose could not be fitted."
        rvec, tvec = cv2.solvePnPRefineLM(POSE_POINTS, pixels, camera, None, rvec, tvec)
        estimate, _ = cv2.projectPoints(POSE_POINTS, rvec, tvec, camera, None)
        rotation, _ = cv2.Rodrigues(rvec)
    except cv2.error:
        return None, "Glasses pose could not be fitted."
    translation = tvec.ravel()
    error = np.linalg.norm(estimate[:, 0] - pixels, axis=1)
    rms = float(np.sqrt(np.mean(np.square(error))))
    maximum = float(error.max())
    bridge = float(error[POSE_IDS.index(BRIDGE_ID)])
    if (
        not np.isfinite(error).all()
        or not np.isfinite(rotation).all()
        or not np.isfinite(translation).all()
        or translation[2] <= 12.0
        or rms > max(1.3, 0.045 * iod)
        or maximum > max(2.3, 0.085 * iod)
        or bridge > max(1.2, 0.04 * iod)
    ):
        return None, "Glasses pose failed the landmark reprojection check."

    # R = Rz(roll) Ry(yaw) Rx(pitch). The supported range avoids side-on poses.
    yaw = math.degrees(math.asin(float(np.clip(-rotation[2, 0], -1.0, 1.0))))
    pitch = math.degrees(math.atan2(rotation[2, 1], rotation[2, 2]))
    roll = math.degrees(math.atan2(rotation[1, 0], rotation[0, 0]))
    if abs(yaw) > 43 or abs(pitch) > 32 or abs(roll) > 45:
        return None, "Glasses pose is outside the supported viewing angles."
    for array in (rotation, translation, camera):
        array.setflags(write=False)
    return HeadPose(
        rotation, translation, camera, shape, rms, maximum, bridge, yaw, pitch, roll
    ), None


def fit_geometry_pose(
    geometry: FaceGeometry, points: np.ndarray | None = None
) -> tuple[HeadPose | None, str | None]:
    """Fit the known MediaPipe topology using either source or transported anchors."""
    dense = geometry.dense_landmarks
    if geometry.provider_name != "onnx_landmarker" or dense is None or len(dense) != 478:
        return None, "Glasses pose needs the 478-point ONNX facial geometry."
    observations = dense[list(POSE_IDS), :2] if points is None else points
    pose, warning = solve_head_pose(observations, geometry.image_shape, geometry.confidence)
    if pose is None:
        return None, warning
    width_ratio = 1.0
    if points is None:
        arches = (127, 356)
        observed = dense[list(arches), :2]
        predicted, _ = pose.project(np.array([reference_point(i) for i in arches]))
        if np.isfinite(observed).all():
            span = max(1.0, np.linalg.norm(predicted[1] - predicted[0]))
            width_ratio = float(
                np.clip(np.linalg.norm(observed[1] - observed[0]) / span, 0.80, 1.20)
            )
    anchor = reference_point(BRIDGE_ID)
    bridge, down = pose.project(np.array((anchor, anchor + (0, 1, 0))))[0]
    vertical = down - bridge
    residual = observations[POSE_IDS.index(BRIDGE_ID)] - bridge
    shift = float(
        np.clip(np.dot(residual, vertical) / max(1, np.dot(vertical, vertical)), -0.33, 0.33)
    )
    fit = (1 + 0.55 * (width_ratio - 1), 3.0 * (width_ratio - 1), shift, 0.0)
    return replace(pose, eyewear_fit=fit), warning
