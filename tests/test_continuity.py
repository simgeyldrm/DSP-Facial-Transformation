"""Camera-free checks for live motion evidence, calibration and uncertainty."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from dsp_facial_studio import live_tracking as track
from dsp_facial_studio.effects.acetate import FrameDimensions
from dsp_facial_studio.effects.gl_eyewear import (
    EyewearPlacementError,
    EyewearRenderer,
    _arm_fit,
    load_assets,
)
from dsp_facial_studio.effects.glasses import GlassesSettings
from dsp_facial_studio.live_session import LiveRenderer
from dsp_facial_studio.vision.head_pose import POSE_IDS
from dsp_facial_studio.vision.onnx_provider import OnnxFaceLandmarkerProvider
from dsp_facial_studio.vision.selfie_segmentation import _strand_alpha
from test_gpu_eyewear import pose
from test_live_tracking import POLICY, frame, keyframe


def _observation():
    image = np.random.default_rng(32).uniform(0.1, 0.9, (225, 233, 3)).astype(np.float32)
    k = keyframe(image)
    points = np.zeros((478, 3), np.float32)
    points[list(POSE_IDS), :2] = [
        [73, 83],
        [97, 83],
        [127, 83],
        [151, 83],
        [112, 79],
        [112, 87],
        [112, 94],
        [112, 111],
        [108, 92],
        [116, 92],
    ]
    g = replace(
        k.geometry,
        dense_landmarks=points,
        landmarks=dict(
            k.geometry.landmarks, left_eyebrow_center=(85, 69), right_eyebrow_center=(139, 69)
        ),
    )
    return image, replace(k, geometry=g, glasses_pose=pose(image.shape[:2]))


def test_uncertainty_needs_current_pose_and_expires_without_chaining(monkeypatch):
    image, k = _observation()
    tracker = track.HybridMotionTracker(smooth=False)
    tracker.update(k, frame(image, 1, 0), POLICY)
    assert tracker.state == track.TrackingState.TRACKING
    monkeypatch.setattr(track, "_fresh_detail", lambda gray, r, threshold, **kw: threshold < 5)
    for i, ms in [(2, 36), (3, 115), (4, 177)]:
        current = frame(image, i, ms)
        fresh = replace(
            k,
            sequence=i,
            captured_ns=current.captured_ns,
            glasses_pose=replace(k.glasses_pose, roll_deg=0.1),
        )
        result = tracker.update(fresh, current, POLICY).projection
        if ms < 160:
            assert result.glasses_pose is fresh.glasses_pose
            assert tracker.state == track.TrackingState.UNCERTAIN
        else:
            assert result.glasses_pose is None
            assert tracker.state == track.TrackingState.REACQUIRING
    assert tracker.update(None, frame(image, 5, 200), POLICY).projection is None
    assert tracker.state == track.TrackingState.LOST


def test_occlusion_confidence_and_revision_veto():
    image, k = _observation()
    gray = k.gray.copy()
    gray[55:96, 60:110] = 90
    weak = replace(k, sequence=2, captured_ns=k.captured_ns + 33_000_000)
    assert not track._corroborated(k, replace(weak, gray=gray), POLICY)
    assert not track._corroborated(
        k, replace(weak, geometry=replace(k.geometry, confidence=0.64)), POLICY
    )
    tracker = track.HybridMotionTracker()
    tracker.update(k, frame(image, 1, 0), POLICY)
    r = tracker.update(weak, frame(image, 2, 39), POLICY)
    assert r.retire_keyframe and not r.projection.valid
    assert tracker.state == track.TrackingState.LOST


@pytest.mark.parametrize("score,retries", [(0.95, 1), (0.65, 0)])
def test_live_only_presence_retry_once_on_independent_current_crop(score, retries):
    p = object.__new__(OnnxFaceLandmarkerProvider)
    p._session = object()
    p.live_retry = True
    p._detect_with_yunet = lambda x: (
        [(10, 10, 78, 86)],
        {0: np.array([[30, 35], [60, 35]])},
        [score],
    )
    calls = []

    def estimate(*args, eye_crop=False):
        calls.append(eye_crop)
        p.last_rejection = "landmark_presence"
        return None

    p._estimate_landmarks = estimate
    assert p.detect(np.zeros((108, 108, 3), np.float32)) is None
    assert calls == [False] + [True] * retries
    assert p.last_rejection == "landmark_presence"


def test_live_placement_veto_never_switches_to_a_different_frame():
    r = EyewearRenderer(object(), requested="opengl")
    LiveRenderer(eyewear_factory=lambda: r)
    margins = []

    def veto(*args, pupil_margin, **kwargs):
        margins.append(pupil_margin)
        raise EyewearPlacementError("Asset eyewear obstructs the eye region.")

    r.gpu = SimpleNamespace(render=veto)
    img = np.full((240, 320, 3), 0.5, np.float32)
    for _ in range(2):
        result = r.render(img, pose(img.shape[:2]), GlassesSettings("glasses.black-frame"))
        assert result.image is img and not result.alpha.any() and result.fit is None
        assert r.failure is None
    assert margins == [0.0, 1.0]


def test_calibration_keeps_arm_and_lens_adjustments_independent():
    default = FrameDimensions()
    frame0, lens0 = load_assets(default)["acetate"]
    assert frame0[:, 2].max() > 10 and np.min(frame0[frame0[:, 2] > 10, 1]) > 0
    for option in ("temple_length_mm", "frame_width_mm"):
        frame1, lens1 = load_assets(replace(default, **{option: getattr(default, option) + 5}))[
            "acetate"
        ]
        np.testing.assert_array_equal(lens0, lens1)
        assert not np.array_equal(frame0, frame1)
    for option in ("lens_width_mm", "lens_height_mm", "bridge_mm", "tilt_deg", "vertex_mm"):
        d = replace(default, **{option: getattr(default, option) + 1})
        assert not np.array_equal(load_assets(d)["acetate"][1], lens0)
    fit = (1, 0, 0, 0)
    assert _arm_fit("acetate", fit, 1, replace(default, temple_spread_mm=6))[1] == pytest.approx(
        _arm_fit("acetate", fit, 1)[1] + 0.3
    )
    with pytest.raises(ValueError):
        replace(default, vertex_mm=np.nan)


def test_matting_recovers_supported_dark_strand_without_moving_skin_or_part():
    p = np.full((36, 42), 0.02, np.float32)
    p[:, :20] = 0.92
    p[:, 20:22] = 0.39
    guide = np.full_like(p, 0.90)
    guide[:, :21] = 0.18
    skin = np.zeros_like(p)
    skin[:10] = 1
    part = np.zeros_like(p)
    part[-10:] = 1
    a = _strand_alpha(guide, p, p, p, skin, part)
    assert a[18, 20] > a[18, 21]
    np.testing.assert_array_equal(a[:10, 20], a[:10, 21])
    np.testing.assert_array_equal(a[-10:, 20], a[-10:, 21])
    assert not a[:, 22:].any()
