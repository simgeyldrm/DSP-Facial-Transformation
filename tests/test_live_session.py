from queue import Empty, Queue
from threading import Event

import cv2
import numpy as np
import pytest

from dsp_facial_studio.camera import (
    CameraError,
    CameraSettings,
    OpenCVCameraSource,
    SourceProperties,
)
from dsp_facial_studio.effects.glasses import GlassesSettings
from dsp_facial_studio.live_analysis import LiveAnalyzer, TemporalPolicy
from dsp_facial_studio.live_session import LiveRecipe, LiveRenderer, LiveSession, LiveState
from dsp_facial_studio.vision import ManualGeometryProvider

BOX = (21, 16, 115, 120)
EYES = {"left_eye_center": (54, 62), "right_eye_center": (101, 62)}
GLASSES = LiveRecipe(glasses=GlassesSettings("glasses.black-frame"))


def bgr(shape=(161, 163), offset=0):
    base = cv2.GaussianBlur(
        np.random.default_rng(51).integers(20, 130, shape, dtype=np.uint8), (3, 3), 0.5
    )
    return np.stack((base, base + offset, base + 25), axis=2)


class ControlledSource:
    def __init__(self):
        self.frames = Queue()
        self.opened, self.closed = Event(), Event()

    def open(self):
        self.opened.set()
        return SourceProperties(163, 161, 30, "fixture")

    def read(self, cancelled):
        while not cancelled.is_set():
            try:
                frame = self.frames.get(timeout=0.05)
            except Empty:
                continue
            if isinstance(frame, Exception):
                raise frame
            return frame
        return None

    def close(self):
        self.closed.set()


def ready(session, predicate):
    with session._changed:
        assert session._changed.wait_for(lambda: predicate(session.stats()), timeout=4)


def manual_analyzer():
    return LiveAnalyzer(lambda: ManualGeometryProvider(BOX, EYES))


def test_construction_inert_start_restart_and_owned_preview(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("An offline lifecycle must never open a camera.")

    monkeypatch.setattr(cv2, "VideoCapture", forbidden)
    hardware = OpenCVCameraSource(CameraSettings())
    with pytest.raises(CameraError, match="authorization"):
        hardware.open()
    sources = []

    def factory():
        src = ControlledSource()
        sources.append(src)
        return src

    original = bgr()
    with LiveSession(factory, preview_longest_side=130) as session:
        assert not sources
        first_gen = session.start()
        ready(session, lambda s: s.source_properties is not None)
        assert session.start() == first_gen and len(sources) == 1
        sources[0].frames.put(original)
        first = session.wait_result(timeout=3)
        assert first.rgb.shape == (128, 130, 3) and first.rgb.dtype == np.float32
        assert first.state == LiveState.BYPASS and not first.support.any()
        assert np.all(first.rgb[:, :, 0] > first.rgb[:, :, 2])
        copied = first.rgb.copy()
        original.fill(0)
        assert np.array_equal(first.rgb, copied)
        with pytest.raises(ValueError):
            first.rgb.setflags(write=True)
        assert session.stop() and sources[0].closed.is_set()
        assert session.stop() and session.wait_result(timeout=0) is None
        assert session.start() == first_gen + 1
        ready(session, lambda s: s.source_properties is not None)
        sources[1].frames.put(bgr())
        new = session.wait_result(timeout=3)
        assert new.generation > first.generation and new.sequence > first.sequence
        assert new.captured_ns > first.captured_ns
    assert sources[1].closed.is_set()


def test_camera_adapter_reports_negotiated_settings_with_fake_capture(monkeypatch):
    class FakeCapture:
        def __init__(self):
            self.requested = {}
            self.closed = False
            self.delivered = False

        def open(self, device, backend):
            self.device, self.backend = device, backend
            return True

        def set(self, prop, value):
            self.requested[prop] = value

        def get(self, prop):
            return {
                cv2.CAP_PROP_FRAME_WIDTH: 800,
                cv2.CAP_PROP_FRAME_HEIGHT: 600,
                cv2.CAP_PROP_FPS: 29.97,
            }[prop]

        def getBackendName(self):
            return "fake"

        def read(self):
            if self.delivered:
                return False, None
            self.delivered = True
            return True, bgr()

        def release(self):
            self.closed = True

    stub = FakeCapture()
    monkeypatch.setattr(cv2, "VideoCapture", lambda: stub)
    adapter = OpenCVCameraSource(CameraSettings(device=3), authorize_hardware=True)
    assert adapter.open() == SourceProperties(800, 600, 29.97, "fake")
    assert stub.device == 3 and stub.requested[cv2.CAP_PROP_FPS] == 30
    assert adapter.read(Event()).shape == (161, 163, 3)
    with pytest.raises(CameraError, match="stopped delivering"):
        adapter.read(Event())
    adapter.close()
    adapter.close()
    assert stub.closed


def test_blocked_read_keeps_single_owner_until_backend_returns():
    reading, release, closed = Event(), Event(), Event()

    class BlockSource(ControlledSource):
        def read(self, cancel):
            reading.set()
            assert release.wait(4)
            return None

        def close(self):
            closed.set()

    with LiveSession(BlockSource) as session:
        session.start()
        assert reading.wait(4)
        assert not session.stop(timeout=0)
        assert not closed.is_set()
        with pytest.raises(RuntimeError, match="still stopping"):
            session.start()
        release.set()
        assert session.stop() and closed.is_set()


def test_latest_slot_overwrites_while_renderer_is_blocked():
    source = ControlledSource()
    entered, release = Event(), Event()
    visible = []

    class BlockRendering(LiveRenderer):
        def render(self, frame, recipe, projection):
            visible.append(frame.sequence)
            if len(visible) == 1:
                entered.set()
                assert release.wait(4)
            return super().render(frame, recipe, projection)

    with LiveSession(lambda: source, renderer_factory=BlockRendering) as session:
        session.start()
        source.frames.put(bgr())
        assert entered.wait(4)
        for _ in range(5):
            source.frames.put(bgr())
        ready(session, lambda s: s.frames_captured == 6)
        assert session.stats().frame_overwrites == 4
        assert session.stats().capture_pending
        release.set()
        ready(session, lambda s: s.frames_published == 2)
        assert visible == [1, 6] and session.wait_result().sequence == 6


@pytest.mark.parametrize("failure", ["open", "read", "render", "analysis"])
def test_failures_publish_status_and_release(failure):
    class ErrorSource(ControlledSource):
        def open(self):
            if failure == "open":
                raise CameraError("fixture open")
            return super().open()

    class ErrorRender(LiveRenderer):
        def render(self, frame, recipe, projection):
            if failure == "render":
                raise RuntimeError("fixture render")
            return super().render(frame, recipe, projection)

    class ErrorAnalysis(LiveAnalyzer):
        def analyze(self, frame, needs_lips):
            raise RuntimeError("fixture analysis")

    source = ErrorSource()
    session = LiveSession(
        lambda: source,
        renderer_factory=ErrorRender,
        recipe=GLASSES,
        analyzer_factory=ErrorAnalysis if failure == "analysis" else manual_analyzer,
    )
    with session:
        session.start()
        source.frames.put(CameraError("fixture read") if failure == "read" else bgr())
        ready(session, lambda s: s.error is not None)
        expected = (
            LiveState.CAMERA_FAILURE if failure in ("open", "read") else LiveState.WORKER_FAILURE
        )
        assert session.stats().state == expected and "fixture" in session.stats().error
        assert session.wait_result(timeout=0) is None
    assert source.closed.is_set()


@pytest.mark.parametrize("invalidate", ["recipe", "resolution", "stop"])
def test_pending_analysis_is_discarded_after_invalidation(invalidate):
    source = ControlledSource()
    started, proceed = Event(), Event()

    class DelayedAnalyzer(LiveAnalyzer):
        def analyze(self, frame, needs_lips):
            started.set()
            assert proceed.wait(4)
            return super().analyze(frame, needs_lips)

    def factory():
        return DelayedAnalyzer(lambda: ManualGeometryProvider(BOX, EYES))

    with LiveSession(lambda: source, recipe=GLASSES, analyzer_factory=factory) as session:
        session.start()
        source.frames.put(bgr())
        assert started.wait(4)
        first = session.wait_result(timeout=3)
        assert first.state == LiveState.PENDING and not first.applied
        if invalidate == "recipe":
            session.set_recipe(LiveRecipe())
            assert session.wait_result(timeout=0) is None
        elif invalidate == "resolution":
            source.frames.put(bgr((165, 170)))
            ready(session, lambda s: s.source_shape == (165, 170))
        else:
            assert not session.stop(timeout=0)
            with pytest.raises(RuntimeError, match="still stopping"):
                session.start()
        proceed.set()
        ready(session, lambda s: s.stale_analyses == 1)
        if invalidate != "stop":
            source.frames.put(bgr((165, 170)) if invalidate == "resolution" else bgr())
            result = session.wait_result(after=first.sequence, timeout=3)
            assert result is not None and result.analysis_sequence != first.sequence
            if invalidate == "recipe":
                assert result.state == LiveState.BYPASS
        else:
            assert session.stop() and session.wait_result(timeout=0) is None


def test_recipe_change_discards_a_render_already_in_progress():
    source = ControlledSource()
    started, proceed = Event(), Event()

    class DelayedRenderer(LiveRenderer):
        def render(self, frame, recipe, projection):
            if not started.is_set():
                started.set()
                assert proceed.wait(4)
            return super().render(frame, recipe, projection)

    with LiveSession(
        lambda: source, renderer_factory=DelayedRenderer, analyzer_factory=manual_analyzer
    ) as session:
        session.start()
        source.frames.put(bgr())
        assert started.wait(4)
        session.set_recipe(GLASSES)
        proceed.set()
        ready(session, lambda s: s.stale_renders == 1)
        assert session.wait_result(timeout=0) is None


def test_live_trace_distinguishes_failures_without_recording_payloads(tmp_path):
    from types import SimpleNamespace

    from dsp_facial_studio.live_diagnostics import LiveTrace

    trace = LiveTrace()
    for i in range(4200):
        trace.mark("capture", i, "ready")
    result = SimpleNamespace(
        sequence=4200,
        state=LiveState.REUSED,
        gl_device="Test GPU",
        render_ms=1.0,
        applied=("lipstick",),
        renderers=("Lipstick DSP",),
        warnings=(
            "Glasses pose failed the landmark reprojection check.",
            "Asset eyewear obstructs the eye region. Using procedural CPU glasses. "
            "Glasses would obscure an eye.",
            "Live ONNX geometry unavailable. Using Haar. private details",
            "unknown private details",
        ),
    )
    trace.published(result, True)
    import json

    trace.mark("paint", 4200, "both")
    trace.mark("paint", 4201, "original")
    saved = trace.save(tmp_path).read_text()
    assert "private" not in saved
    report = json.loads(saved)
    assert len(report["tail"]) == 4096 and report["counts"]["capture"] == 4200
    assert report["counts"]["paint.transition.both.original"] == 1
    for code in ("gl_failure", "cpu_pupil", "gl_pupil", "pose_reprojection", "haar_fallback"):
        assert report["counts"]["published." + code] == 1
    assert report["opengl_device"] == "Test GPU"


def test_healthy_reuse_and_uncertain_frame_then_recovery():
    source = ControlledSource()
    image = bgr()
    with LiveSession(
        lambda: source,
        recipe=GLASSES,
        analyzer_factory=manual_analyzer,
        temporal_policy=TemporalPolicy(retry_seconds=0.001),
    ) as session:
        session.start()
        source.frames.put(image)
        ready(session, lambda s: s.analysis_completed >= 1)
        source.frames.put(image)
        ready(session, lambda s: s.accepted_reuse == 1)
        styled = session.wait_result()
        assert styled.state == LiveState.REUSED and styled.applied == ("glasses",)
        source.frames.put(np.full_like(image, 235))
        latest = session.wait_result(after=styled.sequence, timeout=3)
        assert latest.state == LiveState.INVALID and not latest.applied
        assert np.allclose(latest.rgb, 235 / 255)
        ready(session, lambda s: s.analysis_completed >= 2)
        source.frames.put(image)
        candidate = session.wait_result(after=latest.sequence, timeout=3)
        assert candidate and not candidate.applied
        ready(session, lambda s: s.analysis_completed >= 3)
        source.frames.put(image)
        recovered = session.wait_result(after=candidate.sequence, timeout=3)
        assert recovered.state == LiveState.REUSED and recovered.applied == ("glasses",)
