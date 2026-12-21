"""Offline checks for hybrid motion transport, quality gates and loss recovery."""

from dataclasses import replace
from pathlib import Path
from threading import Event

import cv2
import numpy as np
import pytest

from dsp_facial_studio.camera import LiveFrame
from dsp_facial_studio.core.image_io import load_image
from dsp_facial_studio.effects.glasses import EyeAnchors, GlassesSettings
from dsp_facial_studio.live_analysis import LiveAnalyzer, TemporalPolicy, project_analysis
from dsp_facial_studio.live_session import LiveRecipe, LiveRenderer, LiveSession
from dsp_facial_studio.live_tracking import HybridMotionTracker, OneEuroFilter, refresh_delay
from dsp_facial_studio.vision import ManualGeometryProvider
from dsp_facial_studio.vision.head_pose import POSE_IDS
from test_live_session import ControlledSource, ready

POLICY = TemporalPolicy()
GLASSES = LiveRecipe(glasses=GlassesSettings("glasses.black-frame", allow_estimated=True))


class FixtureGeometry(ManualGeometryProvider):
    def __init__(self):
        super().__init__(
            (49, 32, 129, 150), {"left_eye_center": (85, 83), "right_eye_center": (139, 83)}
        )

    def detect(self, image, *, manual_box=None):
        if float(image.std()) < 0.06:
            return None
        result = super().detect(image, manual_box=manual_box)
        return replace(result, provider_name="onnx_landmarker", confidence=0.98)


@pytest.fixture
def texture():
    rgb = np.random.default_rng(8).random((225, 233, 3), dtype=np.float32) * 0.78 + 0.10
    return cv2.GaussianBlur(rgb, (3, 3), 0.48)


def frame(rgb, sequence, ms):
    return LiveFrame(1, sequence, 1_000_000_000 + round(ms * 1e6), rgb.shape[:2], rgb)


def keyframe(image, sequence=1, ms=0):
    analyzer = LiveAnalyzer(FixtureGeometry)
    key = analyzer.analyze(frame(image, sequence, ms), False)
    analyzer.close()
    assert key.geometry is not None
    return key


def test_one_euro_reduces_stationary_noise_and_resets_after_gaps():
    raw = np.array([120.0 + (-1) ** i * 0.70 for i in range(28)])
    filt = OneEuroFilter()
    filtered = np.array([filt.update(np.array([x]), i * 33_333_333)[0] for i, x in enumerate(raw)])
    assert np.percentile(abs(filtered[6:] - 120), 95) < 0.30
    np.testing.assert_array_equal(filt.update(np.array([60.0]), 2_000_000_000), [60.0])


def test_fast_motion_bypasses_most_of_the_smoothing_lag():
    tracker = HybridMotionTracker()
    eyes = EyeAnchors((75.0, 80.0), (130.0, 80.0), ("detected", "detected"), 0.95)
    tracker._smooth_motion(np.eye(2, 3), eyes, 1_000_000_000)
    raw = np.array([[1.0, 0.0, 18.0], [0.0, 1.0, -2.0]])
    smooth = tracker._smooth_motion(raw, eyes, 1_033_333_333)
    np.testing.assert_allclose(smooth, raw, atol=0.055)


def test_face_relative_gate_keeps_consistent_lighting_and_motion():
    image = load_image(Path(__file__).resolve().parents[1] / "sample.png", max_dimension=480)

    class PortraitGeometry(ManualGeometryProvider):
        def detect(self, rgb, *, manual_box=None):
            face = super().detect(rgb, manual_box=manual_box)
            return replace(face, provider_name="onnx_landmarker", confidence=0.98)

    analyzer = LiveAnalyzer(
        lambda: PortraitGeometry(
            (147, 97, 164, 224), {"left_eye_center": (192, 185), "right_eye_center": (270, 184)}
        )
    )
    try:
        key = analyzer.analyze(frame(image, 1, 0), False)
    finally:
        analyzer.close()
    tracker = HybridMotionTracker(smooth=False)
    tracker.update(key, frame(image, 1, 0), POLICY)
    shift = np.array([[1, 0, 16], [0, 1, -5]], dtype=float)
    adjusted = 0.56 * cv2.warpAffine(
        image, shift, image.shape[1::-1], borderMode=cv2.BORDER_REFLECT_101
    )
    second = frame(adjusted, 2, 33)
    old = project_analysis(key, second, POLICY)
    new = tracker.update(key, second, POLICY).projection
    assert not old.valid and new.valid and new.refresh_requested
    assert (
        refresh_delay(key, new, second.captured_ns, POLICY, needs_lips=False, adaptive=True)
        == 0.075
    )
    np.testing.assert_allclose(new.transform, shift, atol=0.9)


def test_scene_cut_withholds_old_key_and_recovers_only_after_new_inference(texture):
    tracker = HybridMotionTracker()
    key = keyframe(texture)
    tracker.update(key, frame(texture, 1, 0), POLICY)
    blank = frame(np.full_like(texture, 0.95), 2, 33)
    cut = tracker.update(key, blank, POLICY)
    assert cut.retire_keyframe and "Scene cut" in cut.projection.reason
    rgb, support, _, applied = LiveRenderer().render(blank, GLASSES, cut.projection)
    assert not applied and not support.any()
    np.testing.assert_array_equal(rgb, blank.rgb)
    returned = frame(texture, 3, 66)
    assert not tracker.update(key, returned, POLICY).projection.valid
    assert not tracker.update(key, frame(texture, 4, 99), POLICY).projection.valid
    fresh = keyframe(texture, 3, 66)
    assert tracker.update(fresh, frame(texture, 5, 132), POLICY).projection.valid


def test_blur_and_large_motion_fail_closed(texture):
    for image in (
        cv2.GaussianBlur(texture, (0, 0), 6),
        cv2.warpAffine(
            texture,
            np.array([[1, 0, 46], [0, 1, 0]], np.float32),
            texture.shape[1::-1],
            borderMode=cv2.BORDER_REFLECT_101,
        ),
    ):
        tracker = HybridMotionTracker()
        key = keyframe(texture)
        tracker.update(key, frame(texture, 1, 0), POLICY)
        changed = frame(image, 2, 33)
        rejected = tracker.update(key, changed, POLICY)
        assert rejected.retire_keyframe and not rejected.projection.valid
        rgb, support, _, effects = LiveRenderer().render(changed, GLASSES, rejected.projection)
        assert not effects and not support.any() and rgb is changed.rgb


def test_blurred_inference_is_rejected_even_if_neighboring_blurred_frame_matches(texture):
    clear = keyframe(texture)
    blurred = cv2.GaussianBlur(texture, (0, 0), 5.0)
    blurred_key = replace(
        clear, gray=cv2.cvtColor(np.rint(blurred * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    )
    lost = HybridMotionTracker().update(blurred_key, frame(blurred, 2, 33), POLICY)
    assert lost.retire_keyframe and not lost.projection.valid


def test_pose_parallax_requires_bidirectional_nose_and_eye_evidence(texture, monkeypatch):
    from dsp_facial_studio import live_tracking

    ref = keyframe(texture)
    points = np.array(
        [[73, 84], [96, 86], [127, 86], [150, 84], [112, 90], [112, 94], [112, 98], [112, 105]],
        np.float32,
    )
    dense = np.zeros((478, 3), np.float32)
    dense[list(POSE_IDS[:8]), :2] = points
    ref = replace(ref, geometry=replace(ref.geometry, dense_landmarks=dense))
    hit = np.ones((8, 1), np.uint8)
    moved = points.copy()
    moved[4:, 0] += 2.1
    valid_reverse = points[:, None].copy()
    invalid_reverse = valid_reverse.copy()
    invalid_reverse[4:, 0, 0] += 3
    for reversal, expected in ((valid_reverse, True), (invalid_reverse, False)):
        replies = iter([(moved[:, None], hit, None), (reversal, hit, None)])
        monkeypatch.setattr(
            cv2, "calcOpticalFlowPyrLK", lambda *args, replay=replies, **kw: next(replay)
        )
        assert live_tracking._pose_parallax(ref, ref.gray, np.eye(2, 3), POLICY) is expected


def test_pose_parallax_registers_roll_scale_and_gain_but_not_a_moving_nose(texture):
    from dsp_facial_studio.live_tracking import _pose_parallax

    key = keyframe(texture)
    dense = np.zeros((478, 3), np.float32)
    dense[list(POSE_IDS[:8]), :2] = [
        (70, 78),
        (94, 78),
        (130, 78),
        (154, 78),
        (111, 104),
        (112, 109),
        (112, 114),
        (112, 119),
    ]
    key = replace(key, geometry=replace(key.geometry, dense_landmarks=dense))
    m = cv2.getRotationMatrix2D((112, 98), 8.0, 1.05)

    def transform(gray):
        return cv2.warpAffine((gray * 0.61).astype(np.uint8), m, gray.shape[::-1])

    assert not _pose_parallax(key, transform(key.gray), m, POLICY)
    moved = key.gray.copy()
    moved[91:136, 93:138] = key.gray[91:136, 90:135]
    assert _pose_parallax(key, transform(moved), m, POLICY)


def test_partial_occlusion_blocks_lip_transport_until_post_loss_key(texture, monkeypatch):
    from dsp_facial_studio import live_tracking

    # Isolate the regional support gate with an already validated rigid fit.
    monkeypatch.setattr(live_tracking, "_track", lambda *_: (np.eye(2, 3), 76))
    tracker = HybridMotionTracker(smooth=False)
    initial = keyframe(texture)
    x, y = map(round, initial.geometry.landmarks["mouth_center"])
    outer = np.zeros(texture.shape[:2], np.float32)
    outer[y - 5 : y + 5, x - 12 : x + 12] = 1
    key = replace(initial, lips=(outer, outer * 0))
    tracker.update(key, frame(texture, 1, 0), POLICY)
    masked = texture.copy()
    masked[y - 9 : y + 9, x - 25 : x + 25] = 0.24
    hidden = tracker.update(key, frame(masked, 2, 33), POLICY).projection
    assert hidden.valid and hidden.lips is None and hidden.refresh_requested
    recovered_image = tracker.update(key, frame(texture, 3, 66), POLICY).projection
    assert recovered_image.lips is None
    fresh = replace(keyframe(texture, 3, 66), lips=key.lips)
    current = tracker.update(fresh, frame(texture, 4, 99), POLICY).projection
    np.testing.assert_allclose(current.lips[0], outer, atol=0.07)


def test_current_pose_can_resolve_low_contrast_but_not_flat_or_blurred_eyes():
    from dsp_facial_studio.live_tracking import _fresh_detail, _region

    grid = _region((40, 40), (26, 17), (27, 18))
    x = np.indices((80, 80))[1]
    low = np.rint(64 + 12 * np.cos(2 * np.pi * x / 6.5)).astype(np.uint8)
    assert not _fresh_detail(low, grid, 10.0)
    assert _fresh_detail(low, grid, 10.0, normalize_contrast=True)
    for v in (
        np.full_like(low, 80),
        np.rint(64 + 20 * np.cos(2 * np.pi * x / 35)).astype(np.uint8),
    ):
        assert not _fresh_detail(v, grid, 10.0, normalize_contrast=True)


def test_current_frame_mode_does_not_flow_or_reuse_a_timed_out_key(texture, monkeypatch):
    from dsp_facial_studio import live_tracking
    from dsp_facial_studio.live_session import LiveState

    def forbidden(*args):
        pytest.fail("current landmarks must not pass through optical flow")

    monkeypatch.setattr(live_tracking, "_track", forbidden)
    source = ControlledSource()
    release = Event()

    class BlockSecond(LiveAnalyzer):
        def __init__(self):
            super().__init__(FixtureGeometry)

        def analyze(self, frame, needs_lips):
            if frame.sequence == 2:
                assert release.wait(3)
            return super().analyze(frame, needs_lips)

    bgr = np.rint(texture[..., ::-1] * 255).astype(np.uint8)
    with LiveSession(
        lambda: source,
        recipe=GLASSES,
        motion_robust=True,
        current_glasses=True,
        analyzer_factory=BlockSecond,
        preview_longest_side=233,
    ) as session:
        session.start()
        try:
            source.frames.put(bgr)
            first = session.wait_result(timeout=3)
            assert first.state == LiveState.CURRENT and first.applied == ("glasses",)
            source.frames.put(bgr)
            lost = session.wait_result(after=1, timeout=3)
            assert not lost.applied and lost.rgb is lost.original_rgb
        finally:
            release.set()
        ready(session, lambda s: s.analysis_completed == 2)
        source.frames.put(np.full_like(bgr, 230))
        blank = session.wait_result(after=2, timeout=3)
        assert blank.rgb is blank.original_rgb and not blank.applied
        source.frames.put(bgr)
        restored = session.wait_result(after=3, timeout=3)
        assert restored.sequence == restored.analysis_sequence == 4 and restored.applied


def test_live_loss_fence_discards_an_inflight_old_inference(texture):
    source = ControlledSource()
    entered, release = Event(), Event()

    class DelayedAnalysis(LiveAnalyzer):
        def __init__(self):
            super().__init__(FixtureGeometry)
            self.calls = 0

        def analyze(self, frame, needs_lips):
            self.calls += 1
            if self.calls == 2:
                entered.set()
                assert release.wait(4)
            return super().analyze(frame, needs_lips)

    bgr = np.rint(texture[..., ::-1] * 255).astype(np.uint8)
    policy = TemporalPolicy(refresh_seconds=0.0001, retry_seconds=0.0001)
    with LiveSession(
        lambda: source,
        recipe=GLASSES,
        motion_robust=True,
        analyzer_factory=DelayedAnalysis,
        temporal_policy=policy,
        preview_longest_side=233,
    ) as session:
        session.start()
        try:
            source.frames.put(bgr)
            first = session.wait_result(timeout=3)
            ready(session, lambda s: s.analysis_completed >= 1)
            source.frames.put(bgr)
            second = session.wait_result(after=first.sequence, timeout=3)
            assert entered.wait(3) and second.applied == ("glasses",)
            source.frames.put(np.full_like(bgr, 243))
            lost = session.wait_result(after=second.sequence, timeout=3)
            assert not lost.applied and not lost.support.any()
            np.testing.assert_array_equal(lost.rgb, lost.original_rgb)
            release.set()
            ready(session, lambda s: s.stale_analyses >= 1)
            source.frames.put(bgr)
            returned = session.wait_result(after=lost.sequence, timeout=3)
            assert not returned.applied
            ready(session, lambda s: s.analysis_completed >= 3)
            source.frames.put(bgr)
            restored = session.wait_result(after=returned.sequence, timeout=3)
            assert restored.applied == ("glasses",)
            assert restored.analysis_sequence >= returned.sequence
        finally:
            release.set()
