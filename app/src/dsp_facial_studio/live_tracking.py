"""Face-validated one-hop transport and timestamped filtering for hybrid live mode."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from enum import StrEnum

import cv2
import numpy as np

from dsp_facial_studio.camera import LiveFrame
from dsp_facial_studio.effects.glasses import EyeAnchors
from dsp_facial_studio.live_analysis import (
    KeyframeAnalysis,
    ProjectedAnalysis,
    TemporalPolicy,
    _apply,
    _fit_similarity,
    _gray,
    _rejected,
    _rivals_still_smaller,
    _thumbnail,
    _track,
    _transport_planes,
    project_analysis,
)
from dsp_facial_studio.vision.contracts import FaceGeometry
from dsp_facial_studio.vision.head_pose import POSE_IDS, HeadPose, reference_point

MOTION_RETRY_SECONDS = 0.075
_MAX_SAMPLE_GAP = 0.25
_UNIT_ANGLE = 48.0


class OneEuroFilter:
    """One Euro on pixel-equivalent channels, using capture timestamps."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._ns: int | None = None
        self._raw: np.ndarray | None = None
        self._filtered: np.ndarray | None = None
        self._velocity: np.ndarray | None = None
        self.speed = 0.0

    def update(self, sample: np.ndarray, captured_ns: int) -> np.ndarray:
        dt = (captured_ns - self._ns) / 1e9 if self._ns is not None else 0.0
        if not 0 < dt <= _MAX_SAMPLE_GAP or self._raw is None:
            self._raw = sample.copy()
            self._filtered = sample.copy()
            self._velocity = np.zeros_like(sample)
            self.speed = 0.0
        else:
            assert self._velocity is not None and self._filtered is not None
            derivative = (sample - self._raw) / dt
            self.speed = float(np.linalg.norm(derivative))
            rate = 2 * np.pi * 1.2 * dt
            self._velocity += (rate / (1 + rate)) * (derivative - self._velocity)
            cutoff = 1.6 + 0.045 * np.abs(self._velocity)
            rate = 2 * np.pi * cutoff * dt
            self._filtered += (rate / (1 + rate)) * (sample - self._filtered)
            self._raw = sample.copy()
        self._ns = captured_ns
        return self._filtered.copy()


@dataclass(frozen=True)
class MotionDecision:
    projection: ProjectedAnalysis | None
    retire_keyframe: bool = False


def refresh_delay(
    key: KeyframeAnalysis | None,
    projection: ProjectedAnalysis | None,
    captured_ns: int,
    policy: TemporalPolicy,
    *,
    needs_lips: bool,
    adaptive: bool,
    needs_glasses: bool = False,
) -> float | None:
    """Return the request interval, or None when the current keyframe suffices."""
    if key is None:
        return policy.retry_seconds
    if (
        projection is None
        or not projection.valid
        or projection.refresh_requested
        or (adaptive and needs_glasses and projection.pose_warning is not None)
    ):
        return min(MOTION_RETRY_SECONDS, policy.retry_seconds) if adaptive else policy.retry_seconds
    if captured_ns - key.captured_ns >= policy.refresh_seconds * 1e9 or (
        needs_lips and key.lips is not None and projection.lips is None
    ):
        return policy.retry_seconds
    return None


def _scene_cut(previous: np.ndarray, current: np.ndarray) -> bool:
    """Detect abrupt, widespread structure replacement, independent of exposure."""
    a, b = (cv2.cvtColor(p, cv2.COLOR_RGB2GRAY) for p in (previous, current))
    if float(np.mean(np.abs(a - b))) < 0.10:
        return False
    a, b = a - float(a.mean()), b - float(b.mean())
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    correlation = float(np.sum(a * b) / denom) if denom > 1e-5 else 0.0
    # A local cutout or moving head can move a few tiles, while a cut affects most.
    tiles = cv2.resize(
        np.max(np.abs(previous - current), axis=2), (8, 6), interpolation=cv2.INTER_AREA
    )
    return correlation < 0.42 and float(np.mean(tiles > 0.12)) >= 0.62


def _exposure_match(key: KeyframeAnalysis, current: np.ndarray) -> np.ndarray:
    """Bound a central-face quantile gain and offset before forward/backward LK."""
    assert key.geometry is not None
    x, y, w, h = key.geometry.bbox
    box = (
        slice(round(y + 0.18 * h), round(y + 0.74 * h)),
        slice(round(x + 0.20 * w), round(x + 0.80 * w)),
    )
    a, b = key.gray[box][::2, ::2], current[box][::2, ::2]
    if not a.size or not b.size:
        return current
    low, high = np.percentile(a, (15, 85))
    now_low, now_high = np.percentile(b, (15, 85))
    gain = float(np.clip((high - low) / max(10.0, now_high - now_low), 0.55, 2.4))
    offset = float(np.clip(low - now_low * gain, -42.0, 42.0))
    if abs(gain - 1.0) < 0.12 and abs(offset) < 10.0:
        return current
    # Preserve dark blanks and avoid unsigned wrap in the adjusted exposure.
    return cv2.addWeighted(current, gain, current, 0.0, offset)


def _region(center, size, samples):
    x, y = center
    w, h = size
    grid = np.meshgrid(
        np.linspace(x - w / 2, x + w / 2, samples[0]), np.linspace(y - h / 2, y + h / 2, samples[1])
    )
    return np.stack(grid, axis=-1).astype(np.float32)


def _sample(gray, grid):
    return cv2.remap(gray, grid.astype(np.float32, copy=False), None, cv2.INTER_LINEAR).astype(
        np.float32
    )


def _registered_match(reference, current, grid, matrix, minimum):
    moved = _apply(matrix, grid)
    if np.any(moved < 1) or np.any(moved >= np.array(current.shape[::-1]) - 2):
        return False
    a, b = _sample(reference, grid), _sample(current, moved)
    a -= a.mean()
    b -= b.mean()
    std_a, std_b = float(a.std()), float(b.std())
    if min(std_a, std_b) < 6.0:
        return False
    correlation = float(np.mean(a * b) / (std_a * std_b))
    # Compare normalized edge energy so exposure changes do not excuse blur.
    energy_a = float(np.mean(np.abs(cv2.Laplacian(a / std_a, cv2.CV_32F))))
    energy_b = float(np.mean(np.abs(cv2.Laplacian(b / std_b, cv2.CV_32F))))
    return correlation >= minimum and energy_b >= 0.55 * energy_a


def _regions(face: FaceGeometry):
    x, y, w, h = face.bbox
    iod = face.interocular_distance
    # Pose evidence comes from the upper face. The mobile mouth has its own
    # check, so an expression cannot pull the whole rigid fit off the eyes.
    center = (x + 0.5 * w, y + 0.42 * h)
    body = _region(center, (0.64 * w, 0.51 * h), (35, 36))
    eyes = [
        _region(face.landmarks[name], (0.45 * iod, 0.28 * iod), (27, 18))
        for name in ("left_eye_center", "right_eye_center")
    ]
    mouth = _region(face.landmarks["mouth_center"], (0.86 * iod, 0.29 * iod), (36, 16))
    return body, eyes, mouth


def _fresh_detail(gray, region, threshold, *, normalize_contrast=False):
    if np.any(region < 1) or np.any(region >= np.array(gray.shape[::-1]) - 2):
        return False
    values = _sample(gray, region)
    contrast = float(values.std())
    if contrast < 7.0:
        return False
    detail = float(cv2.Laplacian(values, cv2.CV_32F).std())
    # A low-contrast but resolved eye has proportionally smaller derivatives.
    # Allow at most one stop of contrast normalization for a current PnP fit.
    # Never use this allowance to authorize optical-flow transport.
    if normalize_contrast:
        detail *= min(2.0, max(1.0, 20.0 / contrast))
    return detail >= threshold


def _allowable_motion(matrix, face, policy):
    x, y, w, h = face.bbox
    center = np.array((x + w / 2, y + h / 2))
    distance = float(np.linalg.norm(_apply(matrix, center) - center) / max(w, h))
    scale = math.hypot(*matrix[:, 0])
    roll = abs(math.degrees(math.atan2(matrix[1, 0], matrix[0, 0])))
    safe = (
        distance <= policy.max_translation_face_fraction
        and abs(scale - 1) <= policy.max_scale_delta
        and roll <= policy.max_roll_deg
    )
    moving = distance > 0.065 or abs(scale - 1) > 0.045 or roll > 4.0
    return safe, moving, scale


def _pose_parallax(key, gray, matrix, policy):
    """A coherent nose/eye residual signals rotation that a 2D similarity cannot carry."""
    assert key.geometry is not None
    dense = key.geometry.dense_landmarks
    if dense is None or len(dense) != 478:
        return False
    image_points = dense[list(POSE_IDS[:8]), :2].copy()
    first = image_points[:, None]
    # LK compares translated patches. Register roll and scale first, otherwise
    # a rotating patch alone can look like differential nose/eye motion.
    gray = cv2.warpAffine(
        gray,
        matrix,
        key.gray.shape[::-1],
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
    )
    # Match exposure on corresponding pixels, without the moving background
    # that can bias the initial unregistered gain estimate.
    gray = _exposure_match(key, gray)
    expected = image_points
    settings = {"winSize": (19, 19), "maxLevel": 1}
    tracked, forward, _ = cv2.calcOpticalFlowPyrLK(
        key.gray,
        gray,
        first,
        expected[:, None].copy(),
        flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
        **settings,
    )
    if tracked is None or forward is None:
        return False
    reverse, status, _ = cv2.calcOpticalFlowPyrLK(gray, key.gray, tracked, None, **settings)
    if reverse is None or status is None:
        return False
    valid = (
        forward.ravel().astype(bool)
        & status.ravel().astype(bool)
        & (np.linalg.norm((first - reverse)[:, 0], axis=1) <= policy.max_forward_backward_px)
        & np.isfinite(tracked[:, 0]).all(axis=1)
    )
    if not valid[:2].any() or not valid[2:4].any() or valid[4:].sum() < 3:
        return False
    offsets = (tracked[:, 0] - expected) @ matrix[:, :2].T
    orbital = np.median(offsets[:4][valid[:4]], axis=0)
    nasal = np.median(offsets[4:][valid[4:]], axis=0)
    return bool(
        np.linalg.norm(nasal - orbital) > max(1.0, 0.017 * key.geometry.interocular_distance)
    )


def _rotated_pose(pose, angles):
    y, x = angles / _UNIT_ANGLE
    z = math.radians(pose.roll_deg)
    cx, cy, cz = np.cos((x, y, z))
    sx, sy, sz = np.sin((x, y, z))
    r = np.array(
        [
            [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
            [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
            [-sy, cy * sx, cy * cx],
        ]
    )
    r.setflags(write=False)
    return replace(pose, rotation=r, yaw_deg=math.degrees(y), pitch_deg=math.degrees(x))


_RIGID_IDS = (168, 33, 263, 50, 280, 127, 356)
_RIGID_POINTS = np.array([reference_point(i) for i in _RIGID_IDS])


def _lid_guard(points, corners, upper, lower, iris):
    """Per-eye lid separation normal to the canthus line, independent of roll.

    Return a working-pixel target for obstruction testing. Only anatomically
    plausible, collapsed lid pairs exempt this eye. Unknown stays guarded.
    """
    left, right = points[list(corners)]
    center = (left + right) * 0.5
    axis = right - left
    span = float(axis @ axis)
    if span < 36:
        return tuple(center)
    basis = np.array([axis, (-axis[1], axis[0])]).T / span
    top = (points[list(upper)] - left) @ basis
    bottom = (points[list(lower)] - left) @ basis
    gap = bottom[:, 1] - top[:, 1]
    inside = np.vstack((top, bottom))
    if not (
        np.isfinite(inside).all()
        and np.all((inside[:, 0] > 0.08) & (inside[:, 0] < 0.92))
        and np.ptp(top[:, 0]) > 0.15
        and np.ptp(bottom[:, 0]) > 0.15
        and np.max(abs(inside[:, 1])) < 0.48
        and gap.min() > -0.045
    ):
        return tuple(center)
    if np.median(gap) < 0.105 and gap.max() < 0.15:
        return None
    # Never infer closure from a missing or implausible iris.
    u, v = (points[iris] - left) @ basis
    if 0.15 < u < 0.85 and top[1, 1] <= v <= bottom[1, 1]:
        return tuple(points[iris])
    return tuple(center)


def _eyewear_observation(key):
    """Confirm a current PnP fit independently of visible eye or mouth texture.

    Project rigid points into the same x-right, y-down working pixel grid.
    Require bilateral image evidence away from the mobile lids. No prior pose
    or 2D transport can satisfy this check.
    """
    face, pose = key.geometry, key.glasses_pose
    if pose is None or key.pose_warning or face.confidence < 0.8:
        return None
    dense = face.dense_landmarks
    if dense is None or len(dense) != 478:
        return None
    points = dense[:, :2]
    predicted, depth = pose.project(_RIGID_POINTS)
    observed = points[list(_RIGID_IDS)]
    iod = face.interocular_distance
    error = np.linalg.norm(observed - predicted, axis=1) / iod
    if (
        not np.isfinite(error).all()
        or depth.min() <= 1
        or error[:3].max() > 0.09
        or error[3:].max() > 0.28
        or np.median(error[3:]) > 0.16
    ):
        return None
    # Outer canthi, brows, and nose. Test spatial detail relative to contrast
    # across the face, with an absolute floor to reject blank or noisy patches.
    sites = [face.landmarks.get(side + "_eyebrow_center") for side in ("left", "right")]
    if any(site is None for site in sites):
        return None
    sites.extend(points[[33, 263, 1]])
    grid = _region((0.0, 0.0), (0.42 * iod, 0.24 * iod), (28, 16))
    samples = np.asarray(sites, dtype=np.float32)[:, None, None, :] + grid
    if (
        not np.isfinite(samples).all()
        or np.any(samples < 1)
        or np.any(samples >= np.array(key.gray.shape[::-1]) - 2)
    ):
        return None
    patches = _sample(key.gray, samples.reshape(-1, 28, 2)).reshape(5, 16, 28)
    inner = patches[:, 1:-1, 1:-1]
    lap = (
        patches[:, :-2, 1:-1]
        + patches[:, 2:, 1:-1]
        + patches[:, 1:-1, :-2]
        + patches[:, 1:-1, 2:]
        - 4 * inner
    )
    contrast = patches.std(axis=(1, 2))
    sharpness = lap.std(axis=(1, 2)) / np.maximum(contrast, 1.0)
    resolved = (contrast >= 5.0) & (sharpness >= 0.18)
    # A covered side must not borrow evidence from the other eye.
    if min(contrast[2:4]) < 4.0 or resolved.sum() < 4 or np.median(sharpness) < 0.24:
        return None
    return (
        _lid_guard(points, (33, 133), (160, 159, 158), (144, 145, 153), 468),
        _lid_guard(points, (362, 263), (385, 386, 387), (380, 374, 373), 473),
    )


class TrackingState(StrEnum):
    LOST = "lost"
    REACQUIRING = "reacquiring"
    TRACKING = "tracking"
    UNCERTAIN = "uncertain"


def _corroborated(previous, current, policy):
    """Predict orbital locations from rigid motion and test current image support.

    Only validates a *new* pose. No pixels, pose, or masks are copied forward.
    All samples are float32 in working pixels. Reject out-of-image support.
    """
    if (
        previous is None
        or not 0
        < current.captured_ns - previous.captured_ns
        <= min(policy.max_age_seconds, 0.16) * 1e9
    ):
        return False
    a, b = previous.geometry, current.geometry
    if min(a.confidence, b.confidence) < 0.8 or max(len(a.all_bboxes), len(b.all_bboxes)) > 1:
        return False
    ids = list(POSE_IDS)
    if any(g.dense_landmarks is None or len(g.dense_landmarks) != 478 for g in (a, b)):
        return False
    src, dst = (g.dense_landmarks[ids, :2].astype(float) for g in (a, b))
    motion = _fit_similarity(src, dst)
    if motion is None or not _allowable_motion(motion, a, policy)[0]:
        return False
    iod = b.interocular_distance
    if np.max(np.linalg.norm(_apply(motion, src) - dst, axis=1)) > max(2.0, 0.055 * iod):
        return False
    # Independent bidirectional flow must predict both orbits. No chaining.
    # Pre-register roll, scale and translation before LK. Large motions and
    # differing exposure otherwise cause spurious forward/backward disagreement.
    registered = cv2.warpAffine(
        current.gray,
        motion,
        previous.gray.shape[::-1],
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
    )
    gray = _exposure_match(previous, registered)
    residual, _ = _track(previous, gray, policy)
    if residual is None:
        return False
    flow = motion @ np.vstack((residual, (0.0, 0.0, 1.0)))
    if not _allowable_motion(flow, a, policy)[0]:
        return False
    if np.max(np.linalg.norm(_apply(flow, src[:4]) - dst[:4], axis=1)) > max(2.0, 0.052 * iod):
        return False
    for side, lids in (("left", (159, 145)), ("right", (386, 374))):
        center = np.array(a.landmarks[side + "_eye_center"])
        brow = a.landmarks.get(side + "_eyebrow_center")
        if brow is None:
            return False
        d = a.interocular_distance
        orbit = _region((center + brow) * 0.5, (0.52 * d, 0.44 * d), (28, 22))
        moved = _apply(motion, orbit)
        if np.any(moved < 1) or np.any(moved >= np.array(gray.shape[::-1]) - 2):
            return False
        values = _sample(current.gray, moved)
        # A flat occluder or defocused face cannot be rescued by landmarks.
        if values.std() < 7 or values[9:18, 6:22].std() < 5:
            return False
        ref = _sample(previous.gray, orbit)

        def aperture(face, lids=lids):
            pts = face.dense_landmarks[list(lids), :2]
            return np.linalg.norm(pts[0] - pts[1]) / face.interocular_distance

        blink = aperture(b) < 0.55 * aperture(a)
        if blink:
            ref, values = ref[:9], values[:9]
        if (
            min(ref.std(), values.std()) < 6
            or cv2.matchTemplate(values, ref, cv2.TM_CCOEFF_NORMED)[0, 0] < 0.80
        ):
            return False
        if cv2.Laplacian(values, cv2.CV_32F).std() / values.std() < 0.115:
            return False
    return True


class HybridMotionTracker:
    """Render-lane-only state. Never extends the lifetime of rejected geometry."""

    def __init__(self, *, smooth: bool = True) -> None:
        self.smooth = smooth
        self._reference = None
        self.state = TrackingState.LOST
        self.evidence = "empty"
        self._motion = OneEuroFilter()
        self._orientation = OneEuroFilter()
        self._thumb: np.ndarray | None = None
        self._previous_ns: int | None = None
        self._context = None
        self._floor = 0
        self._lip_floor = 0
        self._pose_floor = 0
        self._checked_key: KeyframeAnalysis | None = None
        self._checked_regions = None

    def _reset_filters(self):
        self._motion.reset()
        self._orientation.reset()

    def _lost(self, frame, reason, count=0):
        self._reset_filters()
        self._reference = None
        self.state = TrackingState.LOST
        self.evidence = "hard_loss"
        self._floor = frame.sequence
        return MotionDecision(_rejected(reason, count), retire_keyframe=True)

    def update(self, key, frame: LiveFrame, policy: TemporalPolicy, *, revision=0, eyewear=True):
        context = (frame.generation, frame.source_shape, frame.rgb.shape, revision)
        if context != self._context:
            self._context = context
            self._reference = None
            self.state = TrackingState.LOST
            self._thumb = None
            self._previous_ns = None
            self._floor = 0
            self._lip_floor = self._pose_floor = 0
            self._checked_key = None
            self._checked_regions = None
            self._reset_filters()
        thumb = _thumbnail(frame.rgb)
        previous = self._thumb
        previous_ns = self._previous_ns
        self._thumb, self._previous_ns = thumb, frame.captured_ns
        cut = previous is not None and _scene_cut(previous, thumb)
        if (
            cut
            or key is None
            or key.geometry is None
            or key.geometry.provider_name != "onnx_landmarker"
        ):
            self._reference = None
            self.state = TrackingState.LOST
            self._reset_filters()
        self.evidence = "unavailable"
        if cut and (key is None or key.geometry is None):
            return self._lost(frame, "Scene cut. Waiting for fresh facial analysis.")
        if key is None:
            return MotionDecision(None)
        if key.sequence < self._floor:
            self._reference = None
            self.state = TrackingState.LOST
            return MotionDecision(_rejected("Waiting for fresh facial analysis."))
        if key.geometry is None or key.geometry.provider_name != "onnx_landmarker":
            self._reset_filters()
            return MotionDecision(project_analysis(key, frame, policy))
        face = key.geometry
        if (
            key.generation != frame.generation
            or key.source_shape != frame.source_shape
            or key.gray.shape != frame.rgb.shape[:2]
            or frame.sequence < key.sequence
            or frame.captured_ns < key.captured_ns
            or (frame.sequence == key.sequence and frame.captured_ns != key.captured_ns)
        ):
            return self._lost(frame, "Facial analysis belongs to a different frame.")
        age = (frame.captured_ns - key.captured_ns) / 1e9
        if age > policy.max_age_seconds or (
            age > 0
            and previous_ns is not None
            and frame.captured_ns - previous_ns > _MAX_SAMPLE_GAP * 1e9
        ):
            return self._lost(frame, "Facial analysis expired.")
        if (
            face.confidence < 0.55
            or face.interocular_distance < 16
            or any(
                name not in face.landmarks
                for name in ("left_eye_center", "right_eye_center", "mouth_center")
            )
        ):
            return self._lost(frame, "Facial geometry confidence is insufficient.")

        if key is not self._checked_key:
            self._checked_key = key
            body, eyes_regions, mouth_region = _regions(face)
            fresh_eyes = all(_fresh_detail(key.gray, region, 10.0) for region in eyes_regions)
            fresh_lips = _fresh_detail(key.gray, mouth_region, 4.6)
            self._checked_regions = body, eyes_regions, mouth_region, fresh_eyes, fresh_lips
        assert self._checked_regions is not None
        body, eyes_regions, mouth_region, fresh_eyes, fresh_lips = self._checked_regions
        matrix = np.eye(2, 3)
        moving, count = False, 0
        parallax = False
        exact = frame.sequence == key.sequence
        checks = None
        if exact:
            checks = _eyewear_observation(key) if eyewear else None
            eye_ok, lip_ok = checks is not None or fresh_eyes, fresh_lips
            if not eye_ok and key.glasses_pose is not None and not key.pose_warning:
                eye_ok = all(
                    _fresh_detail(key.gray, r, 10.0, normalize_contrast=True) for r in eyes_regions
                )
            if key.glasses_pose is None or key.pose_warning:
                self._reference = None
                self.state = TrackingState.REACQUIRING
                self.evidence = "no_pose"
            elif eye_ok:
                self.state = TrackingState.TRACKING
                self._reference = key
                self.evidence = "direct"
                if checks is not None:
                    self.evidence = "closed_lids" if None in checks else "rigid_anchors"
            elif self.state in (TrackingState.TRACKING, TrackingState.UNCERTAIN) and _corroborated(
                self._reference, key, policy
            ):
                eye_ok = True
                self.state = TrackingState.UNCERTAIN
                self.evidence = "motion_confirmed"
            else:
                self.state = TrackingState.REACQUIRING
                self._reference = None
                self.evidence = "unconfirmed"
        else:
            raw = _gray(frame.rgb)
            gray = _exposure_match(key, raw)
            matrix, count = _track(key, gray, policy)
            if matrix is None:
                reason = (
                    "Scene cut. Waiting for fresh facial analysis."
                    if cut
                    else ("Insufficient consistent face tracks.")
                )
                return self._lost(frame, reason, count)
            safe, moving, scale = _allowable_motion(matrix, face, policy)
            if not safe or not _registered_match(key.gray, gray, body, matrix, 0.83):
                reason = (
                    "Scene cut. Waiting for fresh facial analysis."
                    if cut
                    else ("Face moved, blurred or deformed beyond reliable reuse.")
                )
                return self._lost(frame, reason, count)
            if not _rivals_still_smaller(key, np.max(np.abs(thumb - key.thumbnail), axis=2), scale):
                return self._lost(frame, "Face ranking or a secondary face changed.", count)
            eye_ok = fresh_eyes and all(
                _registered_match(key.gray, gray, region, matrix, 0.86) for region in eyes_regions
            )
            lip_ok = fresh_lips and _registered_match(key.gray, gray, mouth_region, matrix, 0.88)
            parallax = (
                eye_ok and key.glasses_pose is not None and _pose_parallax(key, raw, matrix, policy)
            )
        if not eye_ok and not lip_ok:
            reason = (
                "Scene cut. Waiting for fresh facial analysis."
                if cut
                else ("Face is blurred or occluded.")
            )
            return self._lost(frame, reason, count)

        # A local effect that lost support must see a post-loss inference even
        # when an intervening frame resembles the older keyframe again.
        if not lip_ok and key.sequence >= self._lip_floor:
            self._lip_floor = frame.sequence + int(exact)
        awaiting_eye_key = key.sequence < self._pose_floor
        if (not eye_ok or parallax) and not awaiting_eye_key:
            self._pose_floor = frame.sequence + int(exact)
        lip_ok = lip_ok and key.sequence >= self._lip_floor
        eye_ok = eye_ok and not parallax and key.sequence >= self._pose_floor
        eyes = EyeAnchors.from_geometry(face)
        assert eyes is not None
        if self.smooth:
            matrix = self._smooth_motion(matrix, eyes, frame.captured_ns)
        left, right = _apply(matrix, np.array((eyes.left, eyes.right)))
        eyes = replace(eyes, left=tuple(left), right=tuple(right))
        lips = _transport_planes(key.lips, matrix) if key.lips is not None and lip_ok else None
        warning = key.lip_warning if lip_ok else "Mouth changed or is partially occluded."
        pose = self._smooth_pose(key.glasses_pose if eye_ok else None, frame.captured_ns)
        if pose is not None and checks is not None:
            pose = replace(pose, pupil_checks=checks)
        pose_warning = key.pose_warning
        if parallax:
            pose_warning = "Head turned outside the current pose. Refreshing landmarks."
        elif exact and eyewear and key.pose_warning:
            # Keep the upstream PnP rejection visible even with closed lids.
            pose_warning = key.pose_warning
        elif not fresh_eyes and not eye_ok:
            pose_warning = "Eye detail insufficient on the analysis frame."
        elif awaiting_eye_key:
            pose_warning = "Waiting for post-loss eye landmarks."
        elif not eye_ok:
            pose_warning = "Eye alignment needs a fresh landmark estimate."
        return MotionDecision(
            ProjectedAnalysis(
                eyes,
                tuple(_apply(matrix, np.array(face.landmarks["mouth_center"]))),
                lips,
                matrix,
                lip_warning=warning,
                tracked_features=count,
                glasses_pose=pose,
                pose_warning=pose_warning,
                refresh_requested=moving
                or not eye_ok
                or not lip_ok
                or (not exact and count < 0.78 * len(key.features)),
            )
        )

    def _smooth_motion(self, matrix, eyes, stamp):
        left, right = _apply(matrix, np.array((eyes.left, eyes.right)))
        midpoint = 0.5 * (left + right)
        dx, dy = right - left
        iod = math.hypot(dx, dy)
        sample = np.array(
            (*midpoint, _UNIT_ANGLE * math.log(iod), _UNIT_ANGLE * math.atan2(dy, dx))
        )
        filtered = self._motion.update(sample, stamp)
        delta = filtered - sample
        # Relax smoothing immediately on deliberate motion, without waiting
        # for the low-pass derivative to catch up at motion onset.
        moving = float(np.clip((self._motion.speed - 10.0) / 14.0, 0.0, 1.0))
        limits = np.array((1.35, 1.35, 0.72, 0.72)) * (1.0 - 0.96 * moving)
        delta = np.clip(delta, -limits, limits)
        gain = np.exp(complex(delta[2], delta[3]) / _UNIT_ANGLE)
        correction = np.array(((gain.real, -gain.imag), (gain.imag, gain.real)))
        shift = midpoint + delta[:2] - correction @ midpoint
        return np.column_stack((correction @ matrix[:, :2], correction @ matrix[:, 2] + shift))

    def _smooth_pose(self, pose: HeadPose | None, stamp: int):
        if pose is None:
            self._orientation.reset()
            return None
        if not self.smooth:
            return pose
        raw = np.radians((pose.yaw_deg, pose.pitch_deg)) * _UNIT_ANGLE
        filtered = self._orientation.update(raw, stamp)
        if np.array_equal(raw, filtered):
            return pose
        moving = float(np.clip((self._orientation.speed - 14.0) / 25.0, 0.0, 1.0))
        limit = 1.0 - 0.82 * moving
        return _rotated_pose(pose, raw + np.clip(filtered - raw, -limit, limit))
