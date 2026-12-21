"""Deterministic pinhole pose from a sparse, rigid subset of MediaPipe landmarks."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import cv2
import numpy as np

from dsp_facial_studio.vision.contracts import FaceGeometry

# Subset of Google's Apache-2.0 canonical face vertices (v0.10.21).
# PnP uses only image x,y. Relative landmark z is fitted separately for occlusion.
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
    195: (0.0, 1.059413, 6.774605),
    5: (0.0, 0.365669, 7.242870),
    196: (-0.516573, 1.583572, 6.148363),
    419: (0.516573, 1.583572, 6.148363),
    174: (-0.901447, 1.236992, 5.754256),
    399: (0.901447, 1.236992, 5.754256),
    236: (-0.884838, 0.65874, 6.233232),
    456: (0.884838, 0.65874, 6.233232),
    51: (-0.478306, 0.295766, 7.101013),
    281: (0.478306, 0.295766, 7.101013),
    3: (-0.463928, 0.955357, 6.633583),
    248: (0.463928, 0.955357, 6.633583),
    188: (-0.946709, 1.907628, 5.196779),
    412: (0.946709, 1.907628, 5.196779),
    193: (-0.766444, 3.182131, 4.861453),
    417: (0.766444, 3.182131, 4.861453),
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
    nasal_offset: float = 0.0
    # Viewer-left and viewer-right contour residuals (cm), not measured ears.
    temple_heights: tuple[float, float] = (0.0, 0.0)
    # Exact live-frame observations only. None for the pair means unknown
    # (use the conservative projected guard), None within it means closed.
    pupil_checks: tuple[tuple[float, float] | None, tuple[float, float] | None] | None = None

    # Affine head-local displacement followed by individual Z residuals.
    nasal_surface: np.ndarray | None = None
    nasal_relief: tuple[float, ...] | None = None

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


_DEPTH_IDS = [33, 133, 362, 263, 127, 356, 234, 454, 50, 280, 10, 54, 284]
_NOSE_IDS = [168, 6, 197, 195, 5, 122, 351, 196, 419, 174, 399, 236, 456, 51, 281]
_DEPTH_POINTS = np.array([reference_point(i) for i in _DEPTH_IDS])
_NOSE_POINTS = np.array([reference_point(i) for i in _NOSE_IDS])
_NOSE_BASIS = np.column_stack((np.ones(len(_NOSE_IDS)), _NOSE_POINTS[:, :2]))
_NOSE_SOLVE = np.linalg.pinv(_NOSE_BASIS)
# Also sample the vertices between the 15 fit anchors. Their observations
# never affect rigid pose, the affine registration or the frame placement.
NASAL_IDS = (*_NOSE_IDS, 3, 248, 188, 412, 193, 417)
_NASAL_VERTICES = np.array([reference_point(i) for i in NASAL_IDS])
_NASAL_XY = np.column_stack((np.ones(len(NASAL_IDS)), _NASAL_VERTICES[:, :2]))


def _nasal_surface(
    pose: HeadPose, dense: np.ndarray
) -> tuple[np.ndarray, tuple[float, ...]] | None:
    """Fit the existing affine surface and retain supported depth residuals.

    Regress Z scale against non-nasal rigid anchors in camera
    space. Lift the nasal rays at those depths and undo the rigid pose.
    Reject inconsistent geometry rather than extrapolate an unsafe surface.
    """
    if dense.shape != (478, 3):
        return None
    anchors = dense[_DEPTH_IDS, 2].astype(float)
    samples = dense[list(NASAL_IDS)].astype(float)
    valid = np.isfinite(samples).all(axis=1)
    if not np.isfinite(anchors).all() or not valid[: len(_NOSE_IDS)].all():
        return None
    samples[~valid] = 0.0
    expected = _DEPTH_POINTS @ pose.rotation[2] + pose.translation[2]
    centered = anchors - anchors.mean()
    variance = centered @ centered
    if variance < 1e-8:
        return None
    gain = centered @ (expected - expected.mean()) / variance
    # Relative depth has the same nominal units as horizontal working pixels.
    if not 0.5 <= gain * pose.camera[0, 0] / pose.translation[2] <= 2.0:
        return None
    if np.mean((expected - expected.mean() - centered * gain) ** 2) > 1.0:
        return None
    # Relative Z has an arbitrary origin. Register it at the two bridge
    # sidewalls supporting the frame, not at the centroid of the skull.
    # Otherwise a global depth bias can push both rims into the nose.
    seats = [_NOSE_IDS.index(i) for i in (122, 351)]
    origin = _NOSE_POINTS[seats].mean(0) @ pose.rotation[2] + pose.translation[2]
    depth = origin + (samples[:, 2] - samples[seats, 2].mean()) * gain
    valid &= depth > 1
    if not valid[: len(_NOSE_IDS)].all():
        return None
    xy = (samples[:, :2] - pose.camera[:2, 2]) * (depth / pose.camera[0, 0])[:, None]
    local = (np.column_stack((xy, depth)) - pose.translation) @ pose.rotation
    displacement = local[: len(_NOSE_IDS)] - _NOSE_POINTS
    coeff = _NOSE_SOLVE @ displacement
    # Limit the fit to coherent, sub-centimetre deviations. Reject steep
    # gradients that could fold the narrow sidewalls against the cheeks.
    if (
        np.linalg.norm(displacement, axis=1).max() > 1.0
        or np.linalg.norm(displacement - _NOSE_BASIS @ coeff, axis=1).max() > 0.45
        or np.linalg.norm(coeff[1:]) > 0.5
    ):
        return None
    # The affine fit can flatten the crest and overfill the sidewalls.
    # Restore signed relief along head Z only. Supplementary points that
    # fail the same consistency check retain their affine fallback.
    residual = local - _NASAL_VERTICES - _NASAL_XY @ coeff
    valid &= np.linalg.norm(residual, axis=1) <= 0.45
    relief = np.where(valid, residual[:, 2], 0.0)
    coeff.setflags(write=False)
    return coeff, tuple(map(float, relief))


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
    heights = (0.0, 0.0)
    if points is None:
        arches = (127, 356)
        observed = dense[list(arches), :2]
        predicted, _ = pose.project(np.array([reference_point(i) for i in arches]))
        if np.isfinite(observed).all():
            span = max(1.0, np.linalg.norm(predicted[1] - predicted[0]))
            width_ratio = float(
                np.clip(np.linalg.norm(observed[1] - observed[0]) / span, 0.80, 1.20)
            )
            # Use the lateral contour at temple and upper cheek. Project the
            # residual onto head-local down after removing width and roll.
            ids = [127, 356, 234, 454]
            sides = np.array([reference_point(i) for i in ids])
            sides[:, 0] *= width_ratio
            base = pose.project(sides)[0]
            down = pose.project(sides + (0, 1, 0))[0] - base
            residuals = dense[ids, :2] - base
            vertical = np.sum(residuals * down, axis=1) / np.maximum(1.0, np.sum(down**2, axis=1))
            plausible = np.linalg.norm(residuals, axis=1) < 0.22 * geometry.interocular_distance
            heights = tuple(
                np.clip(np.where(plausible, vertical, 0.0).reshape(2, 2).mean(0), -0.45, 0.45)
            )
    anchor = reference_point(BRIDGE_ID)
    bridge, down = pose.project(np.array((anchor, anchor + (0, 1, 0))))[0]
    vertical = down - bridge
    residual = observations[POSE_IDS.index(BRIDGE_ID)] - bridge
    shift = float(
        np.clip(np.dot(residual, vertical) / max(1, np.dot(vertical, vertical)), -0.33, 0.33)
    )
    # Front scale, lateral temple offset in canonical units, bridge y/z.
    arch_shift = reference_point(356)[0] * (width_ratio - 1)
    fit = (1 + 0.55 * (width_ratio - 1), arch_shift, shift, 0.0)
    # Observed nasal sidewall span minus its perspective projection, cm per side.
    nasal = pose.project(POSE_POINTS[8:10])[0]
    expected = np.linalg.norm(nasal[1] - nasal[0])
    measured = np.linalg.norm(observations[9] - observations[8])
    offset = float(
        np.clip((measured / max(1.0, expected) - 1) * reference_point(351)[0], -0.14, 0.14)
    )
    # A 2-D warped still has no corresponding transported dense depth field.
    surface = _nasal_surface(pose, dense) if points is None else None
    return replace(
        pose,
        eyewear_fit=fit,
        nasal_offset=offset,
        temple_heights=heights,
        nasal_surface=surface[0] if surface else None,
        nasal_relief=surface[1] if surface else None,
    ), warning
