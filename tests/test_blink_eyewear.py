"""Controlled projected landmarks, not a physiological eyelid or ear model."""

import os
from dataclasses import replace

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from dsp_facial_studio.camera import LiveFrame
from dsp_facial_studio.effects.acetate import FrameDimensions
from dsp_facial_studio.effects.gl_eyewear import _seat_offsets
from dsp_facial_studio.effects.pose_glasses import _pupils_visible
from dsp_facial_studio.live_analysis import KeyframeAnalysis, TemporalPolicy, _thumbnail
from dsp_facial_studio.live_tracking import HybridMotionTracker, TrackingState
from dsp_facial_studio.vision.contracts import FaceGeometry
from dsp_facial_studio.vision.head_pose import (
    POSE_IDS,
    HeadPose,
    camera_matrix,
    fit_geometry_pose,
    reference_point,
)

SHAPE = (480, 640)
POLICY = TemporalPolicy()


def observed(sequence, closed=(True, True), yaw=0, roll=0):
    """Project rigid anchors and independently animate both sets of lid pairs."""
    rot = Rotation.from_euler("xyz", [5, yaw, roll], degrees=True).as_matrix()
    actual = HeadPose(
        rot, np.array([0.0, 0.0, 45.0]), camera_matrix(SHAPE), SHAPE, 0, 0, 0, yaw, 5, roll
    )
    dense = np.zeros((478, 3), np.float32)
    ids = [*POSE_IDS, 50, 280, 127, 356, 234, 454]
    dense[ids, :2] = actual.project(np.array([reference_point(i) for i in ids]))[0]
    names = {}
    gray = np.full(SHAPE, 165, np.uint8)
    # High-frequency structure on nose and brows, smooth low-contrast lids.
    for side, (a, b, upper, lower, iris) in enumerate(
        [
            (33, 133, [160, 159, 158], [144, 145, 153], 468),
            (362, 263, [385, 386, 387], [380, 374, 373], 473),
        ]
    ):
        name = ("left", "right")[side]
        start, end = dense[[a, b], :2]
        center = (start + end) / 2
        tangent = end - start
        normal = np.array([-tangent[1], tangent[0]])
        mid = start + np.array([0.29, 0.50, 0.71])[:, None] * tangent
        half = 0.018 if closed[side] else 0.155
        dense[upper, :2] = mid - normal * half
        dense[lower, :2] = mid + normal * half
        dense[iris, :2] = center
        names[name + "_eye_center"] = tuple(center)
        brow = center - 0.61 * normal
        names[name + "_eyebrow_center"] = tuple(brow)
        cv2.line(
            gray,
            tuple(np.int32(brow - 0.45 * tangent)),
            tuple(np.int32(brow + 0.45 * tangent)),
            62,
            4,
        )
        if closed[side]:
            cv2.line(gray, tuple(np.int32(start)), tuple(np.int32(end)), 151, 1)
        else:
            cv2.circle(gray, tuple(np.int32(center)), 6, 33, -1)
        outer = start if side == 0 else end
        cv2.line(
            gray,
            tuple(np.int32(outer)),
            tuple(np.int32(outer + (-1 if side == 0 else 1) * 0.3 * tangent)),
            113,
            2,
        )
    tip = dense[1, :2]
    cv2.circle(gray, tuple(np.int32(tip)), 6, 94, 2)
    names["mouth_center"] = tuple(tip + [0, 47])
    cv2.line(gray, tuple(np.int32(tip + [-32, 47])), tuple(np.int32(tip + [32, 47])), 96, 3)
    gray = cv2.GaussianBlur(gray, (3, 3), 0.7)
    image = np.repeat(gray[..., None], 3, axis=2).astype(np.float32) / 255
    frame = LiveFrame(1, sequence, sequence * 50_000_000, SHAPE, image)
    box = (175, 126, 290, 305)
    iod = np.linalg.norm(dense[468, :2] - dense[473, :2])
    face = FaceGeometry(
        SHAPE,
        box,
        (box,),
        names,
        dict.fromkeys(names, "detected"),
        {},
        iod,
        roll,
        "onnx_landmarker",
        0.96,
        False,
        dense,
    )
    pose, warning = fit_geometry_pose(face)
    assert pose is not None, warning
    key = KeyframeAnalysis(
        1,
        sequence,
        frame.captured_ns,
        SHAPE,
        face,
        gray,
        _thumbnail(image),
        np.empty((0, 1, 2), np.float32),
        None,
        0,
        0,
        0,
        glasses_pose=pose,
    )
    return frame, key


@pytest.mark.parametrize("mode", ["blink", "prolonged", "turn"])
def test_closed_lid_current_pose_outlives_temporal_window(mode):
    tracker = HybridMotionTracker()
    for i in range(24):
        closed = mode != "blink" or i % 8 in (3, 4, 5)
        yaw = 32 * np.sin(i * 0.28) if mode == "turn" else 0.0
        f, k = observed(i + 1, (closed, closed), yaw, roll=0.33 * yaw)
        result = tracker.update(k, f, POLICY).projection
        assert result.glasses_pose is not None
        assert tracker.state == TrackingState.TRACKING
        assert abs(result.glasses_pose.yaw_deg - yaw) < 1.3
        assert tuple(p is None for p in result.glasses_pose.pupil_checks) == (closed, closed)


def test_wink_only_exempts_closed_side_and_ambiguous_lids_stay_guarded():
    f, k = observed(1, (True, False))
    pose = HybridMotionTracker().update(k, f, POLICY).projection.glasses_pose
    checks = pose.pupil_checks
    corners = k.geometry.dense_landmarks[list(POSE_IDS[:4]), :2]
    mask = np.zeros(SHAPE, np.float32)
    roi = (slice(0, 480), slice(0, 640))
    cv2.circle(mask, tuple(np.int32(k.geometry.landmarks["left_eye_center"])), 5, 1.0, -1)
    assert _pupils_visible(mask, roi, corners, checks=checks)
    assert not _pupils_visible(mask, roi, corners)
    cv2.circle(mask, tuple(np.int32(checks[1])), 5, 1.0, -1)
    assert not _pupils_visible(mask, roi, corners, checks=checks)
    points = k.geometry.dense_landmarks.copy()
    points[[159, 158, 160], :2] = 0
    k = replace(k, geometry=replace(k.geometry, dense_landmarks=points))
    assert (
        HybridMotionTracker().update(k, f, POLICY).projection.glasses_pose.pupil_checks[0]
        is not None
    )


@pytest.mark.parametrize(
    "fault", ["blank", "low_confidence", "no_face", "timing", "missing_pose", "covered"]
)
def test_closed_eyes_do_not_rescue_lost_face(fault):
    tracker = HybridMotionTracker()
    f, k = observed(1)
    assert tracker.update(k, f, POLICY).projection.glasses_pose is not None
    f, k = observed(2)
    if fault in ("blank", "covered"):
        gray = k.gray.copy()
        gray[:, : 320 if fault == "covered" else 640] = 165
        f = replace(f, rgb=np.repeat(gray[..., None], 3, axis=2).astype(np.float32) / 255)
        k = replace(k, gray=gray, thumbnail=_thumbnail(f.rgb))
    elif fault == "no_face":
        k = replace(k, geometry=None, glasses_pose=None)
    elif fault == "low_confidence":
        k = replace(k, geometry=replace(k.geometry, confidence=0.4))
    elif fault == "timing":
        k = replace(k, captured_ns=k.captured_ns - 1)
    else:
        k = replace(
            k,
            glasses_pose=None,
            pose_warning="Glasses pose failed the landmark reprojection check.",
        )
    assert tracker.update(k, f, POLICY).projection.glasses_pose is None


@pytest.mark.parametrize("style", ["metal", "acetate"])
def test_temples_follow_independent_seats_and_scale(style):
    _, k = observed(1, yaw=30)
    p = replace(k.glasses_pose, temple_heights=(-0.2, 0.25))
    dimensions = FrameDimensions(ear_depth_offsets_mm=(-4.0, 7.0))
    for scale in (0.8, 1.0, 1.2):
        offsets = _seat_offsets(style, p, scale, dimensions)
        bend = np.array([-0.76, 7.0] if style == "acetate" else [-1.07, 7.2])
        seats = bend * scale + offsets[:, 1:]
        np.testing.assert_allclose(seats, [[-0.92, 7.85], [-0.47, 8.95]], atol=0.001)
    with pytest.raises(ValueError):
        FrameDimensions(ear_depth_offsets_mm=(0.0, np.nan))


@pytest.mark.skipif(os.getenv("DSP_TEST_NATIVE_GL") != "1", reason="native GPU lane is opt-in")
def test_oblique_seating_and_closed_lids_reach_native_gl():
    from PySide6.QtWidgets import QApplication

    from dsp_facial_studio.effects.gl_eyewear import OpenGLEyewear, make_surface
    from dsp_facial_studio.effects.glasses import GlassesSettings

    app = QApplication.instance() or QApplication([])
    surface = make_surface()
    assert surface is not None
    gl = OpenGLEyewear(surface)
    try:
        for style in ("black", "gold"):
            settings = GlassesSettings(f"glasses.{style}-frame")
            for sign in (-1, 1):
                f, k = observed(1, yaw=sign * 28)
                pose = HybridMotionTracker().update(k, f, POLICY).projection.glasses_pose
                assert pose.pupil_checks == (None, None)
                # A dark side with lit cheeks should not erase the arm.
                img = np.full_like(f.rgb, 0.72)
                img[:, (np.arange(640) - 320) * sign > 108] = 0.19
                point = pose.project(np.array([[sign * 7.90, -0.72, 8.25]]))[0][0]
                y, x = np.ogrid[:480, :640]
                spot = (x - point[0]) ** 2 + (y - point[1]) ** 2 < 25
                visible = gl.render(img, pose, settings)
                assert np.count_nonzero(visible.alpha[spot] > 0.25) > 20
                hidden = gl.render(img, pose, settings, hair_alpha=spot.astype(np.float32))
                assert hidden.alpha[spot].mean() < visible.alpha[spot].mean()
                # Gold would obstruct an open pupil at this angle.
                f, k = observed(2, yaw=sign * 36)
                result = HybridMotionTracker().update(k, f, POLICY).projection
                assert gl.render(f.rgb, result.glasses_pose, settings).fit is not None
    finally:
        gl.close()
        surface.destroy()
        app.processEvents()
