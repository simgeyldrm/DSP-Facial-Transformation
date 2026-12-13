"""Offline Qt Live Try-On tests with controlled, exclusively owned sources."""

from __future__ import annotations

import json
from threading import Event, get_ident
from time import perf_counter

import cv2
import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from dsp_facial_studio.app import create_main_window
from dsp_facial_studio.camera import CameraError, SourceProperties, preview_rgb
from dsp_facial_studio.live_analysis import LiveAnalyzer, TemporalPolicy
from dsp_facial_studio.live_session import LiveRenderer, LiveSession, LiveState
from dsp_facial_studio.live_workspace import CameraLifecycle
from dsp_facial_studio.still_session import StillImageSession
from test_live_session import ControlledSource, bgr, manual_analyzer, ready
from test_studio_workspace import SAMPLE, load, pixels, wait_for


@pytest.fixture
def windows(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")

    def forbidden(*args, **kwargs):
        pytest.fail("Physical camera acquisition is forbidden.", pytrace=False)

    monkeypatch.setattr(cv2, "VideoCapture", forbidden)
    app = QApplication.instance() or QApplication([])
    opened = []

    def create(factory=None, session_factory=None):
        window = create_main_window(
            live_source_factory=factory,
            live_session_factory=session_factory,
            still_session_factory=lambda: StillImageSession(max_dimension=480),
        )
        opened.append(window)
        window.show()
        return window

    yield create
    for window in opened:
        window.close()
        wait_for(lambda window=window: not window.isVisible())
        window.deleteLater()
    app.processEvents()


def fixture_factory():
    made = []

    def build(settings):
        source = ControlledSource()
        made.append((settings, source))
        return source

    return build, made


def start(window, made):
    window.tabs.setCurrentWidget(window.live)
    window.live.start_button.click()
    wait_for(lambda: bool(made) and made[-1][1].opened.is_set())
    return made[-1][1]


def publish(live, source, frame):
    prior = live.accepted_count
    source.frames.put(frame)
    wait_for(lambda: live.accepted_count > prior and live.latest is not None)
    return live.latest


def test_inactive_tab_switching_and_device_selection_never_open(windows):
    default = windows()
    default.tabs.setCurrentWidget(default.live)
    default.live.device.setValue(17)
    assert default.live.state is CameraLifecycle.INACTIVE
    factory, made = fixture_factory()
    window = windows(factory)
    assert not made and not window.live.start()
    window.tabs.setCurrentWidget(window.live)
    window.live.resolution.setCurrentIndex(1)
    window.live.device.setValue(3)
    assert not made
    window.tabs.setCurrentWidget(window.still)
    assert not made


def test_start_stop_restart_and_device_selection(windows):
    factory, made = fixture_factory()
    window = windows(factory)
    live = window.live
    live.device.setValue(7)
    first = start(window, made)
    assert made[0][0].device == 7
    result = publish(live, first, bgr())
    old = live.snapshot_context()
    assert live.state is CameraLifecycle.RUNNING and not live.device.isEnabled()
    np.testing.assert_array_equal(result.original_rgb, result.rgb)
    live.restart_button.click()
    assert live.latest is None and live.take_snapshot(old) is None
    wait_for(lambda: len(made) == 2 and made[1][1].opened.is_set())
    assert first.closed.is_set() and made[1][0].device == 7
    publish(live, made[1][1], bgr(offset=1))
    assert live.snapshot_context() != old
    live.stop_button.click()
    wait_for(lambda: live.state is CameraLifecycle.INACTIVE)
    assert made[1][1].closed.is_set() and live.latest is None
    live.device.setValue(8)
    third = start(window, made)
    assert made[2][0].device == 8
    window.tabs.setCurrentWidget(window.still)
    wait_for(third.closed.is_set)
    assert live.latest is None and not live.start()


@pytest.mark.parametrize("fault", ["open", "permission", "read", "eof", "worker"])
def test_failure_clears_preview_releases_source_and_allows_manual_retry(windows, fault):
    made = []

    class FailureSource(ControlledSource):
        def open(self):
            if fault in ("open", "permission"):
                kind = PermissionError if fault == "permission" else CameraError
                raise kind(f"Fixture {fault}")
            return super().open()

    def factory(settings):
        source = (FailureSource if not made else ControlledSource)()
        made.append(source)
        return source

    class FailureRenderer(LiveRenderer):
        def render(self, frame, recipe, projection):
            if len(made) == 1:
                raise RuntimeError("Fixture worker failure")
            return super().render(frame, recipe, projection)

    def session_factory(*args, **kwargs):
        return LiveSession(
            *args, **kwargs, renderer_factory=FailureRenderer if fault == "worker" else LiveRenderer
        )

    window = windows(factory, session_factory)
    live = window.live
    window.tabs.setCurrentWidget(live)
    live.start_button.click()
    wait_for(lambda: len(made) == 1)
    if fault in ("read", "eof"):
        publish(live, made[0], bgr())
    if fault == "worker":
        made[0].frames.put(bgr())
    elif fault == "read":
        made[0].frames.put(CameraError("Fixture read"))
    elif fault == "eof":
        made[0].frames.put(None)
    wait_for(lambda: live.state is CameraLifecycle.FAILED and live.start_button.isEnabled())
    assert made[0].closed.is_set() and live.latest is None
    expected = "ended unexpectedly" if fault == "eof" else f"Fixture {fault}"
    assert expected in live.frame_status.text()
    assert not live.snapshot_button.isEnabled() and len(made) == 1
    live.start_button.click()
    wait_for(lambda: len(made) == 2)
    publish(live, made[1], bgr(offset=1))
    assert live.state is CameraLifecycle.RUNNING


@pytest.mark.parametrize("operation", ["stop", "switch", "close"])
def test_blocked_read_keeps_exclusive_ownership_until_retired(windows, operation):
    reading, release, closed = Event(), Event(), Event()
    thread_ids = []
    made = []

    class Blocked:
        def open(self):
            thread_ids.append(get_ident())
            return SourceProperties(1920, 1080, 30, "native-read fixture")

        def read(self, cancelled):
            thread_ids.append(get_ident())
            reading.set()
            assert release.wait(8)
            return bgr()

        def close(self):
            thread_ids.append(get_ident())
            closed.set()

    def factory(settings):
        made.append(settings)
        return Blocked()

    window = windows(factory)
    live = window.live
    window.tabs.setCurrentWidget(live)
    live.start_button.click()
    try:
        wait_for(reading.is_set)
        before = perf_counter()
        if operation == "close":
            window.close()
            assert window.isVisible()
        elif operation == "switch":
            window.tabs.setCurrentWidget(window.still)
        else:
            live.stop()
        assert perf_counter() - before < 0.5
        assert live.state is CameraLifecycle.STOPPING
        assert not closed.is_set() and not live.start()
        live.restart()
        assert len(made) == 1 and live.latest is None
    finally:
        release.set()
    wait_for(closed.is_set)
    assert len(set(thread_ids)) == 1 and thread_ids[0] != get_ident()
    if operation == "close":
        wait_for(lambda: not window.isVisible())
    else:
        wait_for(lambda: live.state is CameraLifecycle.INACTIVE)


def test_closing_running_preview_retires_source(windows):
    factory, made = fixture_factory()
    window = windows(factory)
    source = start(window, made)
    publish(window.live, source, bgr())
    window.close()
    wait_for(lambda: source.closed.is_set() and not window.isVisible())


def test_bounded_poll_and_snapshot_orientation_ownership_and_resolution(windows):
    factory, made = fixture_factory()
    window = windows(factory)
    window.live.resolution.setCurrentIndex(1)
    live = window.live
    source = start(window, made)
    frame = np.zeros((333, 800, 3), np.uint8)
    frame[:, :211] = (10, 30, 240)
    frame[:, 211:] = (220, 80, 15)
    # Hold the Qt event loop while the backend publishes 12 different frames.
    for i in range(12):
        frame[-1, -1, 0] = i
        source.frames.put(frame.copy())
        ready(live._session, lambda stats, goal=i + 1: stats.frames_published >= goal)
    assert live.accepted_count == 0
    wait_for(lambda: live.accepted_count == 1)
    result = live.latest
    assert result.sequence == 12 and result.source_shape == (333, 800)
    assert result.rgb.shape[:2] == (266, 640)
    assert result.rgb is result.original_rgb
    expected = preview_rgb(frame, 640)
    np.testing.assert_array_equal(result.original_rgb, expected)
    snapshot = live.take_snapshot(live.snapshot_context())
    np.testing.assert_array_equal(snapshot.rgb, expected)
    assert snapshot.sequence == 12
    assert not np.shares_memory(snapshot.rgb, result.original_rgb)
    with pytest.raises(ValueError):
        snapshot.rgb.setflags(write=True)
    frame.fill(0)
    np.testing.assert_array_equal(snapshot.rgb, expected)


def test_recipe_change_discards_blocked_render_and_synchronizes_pair(windows):
    factory, made = fixture_factory()
    entered, release = Event(), Event()
    finish_analysis = Event()

    class Gated(LiveRenderer):
        def render(self, frame, recipe, projection):
            if not entered.is_set() and frame.sequence == 2:
                entered.set()
                assert release.wait(8)
            return super().render(frame, recipe, projection)

    class GatedManual:
        def __init__(self):
            self.inner = manual_analyzer()

        def analyze(self, frame, needs_lips):
            assert finish_analysis.wait(8)
            return self.inner.analyze(frame, needs_lips)

        def close(self):
            self.inner.close()

    def session_factory(*args, **kwargs):
        return LiveSession(*args, **kwargs, renderer_factory=Gated, analyzer_factory=GatedManual)

    window = windows(factory, session_factory)
    live = window.live
    source = start(window, made)
    try:
        publish(live, source, bgr())
        prior = live.snapshot_context()
        source.frames.put(bgr(offset=2))
        wait_for(entered.is_set)
        live.glasses.enabled.setChecked(True)
        assert live.latest is None and live.take_snapshot(prior) is None
        next_frame = bgr(offset=3)
        source.frames.put(next_frame)
        release.set()
        wait_for(lambda: live.latest is not None)
        assert live.latest.sequence == 3 and live.stats.stale_renders == 1 and len(made) == 1
        np.testing.assert_array_equal(live.latest.original_rgb, preview_rgb(next_frame, 480))
    finally:
        release.set()
        finish_analysis.set()
    wait_for(lambda: live._session.stats().analysis_completed == 1)
    result = publish(live, source, next_frame)
    assert result.applied == ("glasses",)
    assert result.support.any()
    np.testing.assert_array_equal(result.original_rgb[~result.support], result.rgb[~result.support])
    assert live.snapshot_context() != prior
    live.glasses.reset()
    cleared = publish(live, source, next_frame)
    assert cleared.state is LiveState.BYPASS and cleared.rgb is cleared.original_rgb


def test_trace_and_source_only_revision_gap(windows, monkeypatch, tmp_path):
    from dataclasses import replace

    factory, made = fixture_factory()
    window = windows(factory)
    live = window.live
    live._live_diagnostics = True
    monkeypatch.chdir(tmp_path)
    source = start(window, made)
    first = publish(live, source, bgr())
    current = live.snapshot_context()
    edited = replace(
        first,
        rgb=1 - first.rgb,
        applied=("glasses",),
        state=LiveState.REUSED,
        geometry_provider="onnx_landmarker",
        renderers=("Asset OpenGL glasses",),
        gl_device="Fixture GPU",
        warnings=("rejection " * 45,),
    )
    initial = live.compare.size()
    live._accept_pair(edited)
    QApplication.processEvents()
    assert live.compare.size() == initial
    assert "Fixture GPU" in live.execution_label.toolTip()
    assert live.compare._edited != live.compare._original
    stats = replace(live.stats, face_revision=first.face_revision + 1)
    with monkeypatch.context() as m:
        m.setattr(live._session, "poll", lambda **kw: (stats, None))
        live._poll()
        assert live.latest is None and live.take_snapshot(current) is None
        assert (
            live.compare._edited == live.compare._original and not live.compare._original.isNull()
        )
        live.compare.repaint()
        m.setattr(live._session, "poll", lambda **kw: (stats, edited))
        live._poll()
        assert live.rejected_pairs == 1
    live.stop()
    wait_for(lambda: live.state is CameraLifecycle.INACTIVE)
    assert live.compare._original.isNull()
    log = json.loads(next((tmp_path / "results/live").glob("*.json")).read_text())
    assert log["counts"]["start.synthetic"] == 1
    assert log["counts"]["start.preview_480"] == 1
    assert log["counts"]["recipe.glasses_off"] == 1
    assert log["counts"]["paint.source_only"] >= 1
    assert log["counts"]["rejected.pair_mismatch"] == 1
    assert "rejection " not in str(log)


def test_no_face_and_tracking_loss_offer_current_fallback_and_refresh(windows):
    factory, made = fixture_factory()
    first, second = Event(), Event()

    class GatedAnalysis(LiveAnalyzer):
        calls = 0

        def analyze(self, frame, needs_lips):
            self.calls += 1
            if self.calls <= 2:
                assert (first if self.calls == 1 else second).wait(8)
            return super().analyze(frame, needs_lips)

    def session_factory(*args, **kwargs):
        return LiveSession(
            *args,
            **kwargs,
            analyzer_factory=GatedAnalysis,
            temporal_policy=TemporalPolicy(
                refresh_seconds=3, max_age_seconds=4, retry_seconds=0.001
            ),
        )

    window = windows(factory, session_factory)
    live = window.live
    live.lipstick.enabled.setChecked(True)
    source = start(window, made)
    portrait = cv2.imread(str(SAMPLE))
    try:
        publish(live, source, portrait)
        first.set()
        wait_for(lambda: live._session.stats().analysis_completed >= 1)
        result = publish(live, source, portrait)
        assert "lipstick" in result.applied
        blank = np.full_like(portrait, 219)
        lost = publish(live, source, blank)
        assert lost.state is LiveState.INVALID
        assert lost.rgb is lost.original_rgb
    finally:
        first.set()
        second.set()
    wait_for(lambda: live._session.stats().analysis_completed >= 2)
    no_face = publish(live, source, blank)
    assert no_face.state is LiveState.NO_FACE and no_face.rgb is no_face.original_rgb
    assert live.stats.fallback_frames >= 2 and live.stats.analysis_started >= 2


def test_snapshot_confirmation_duplicate_rejection_export_and_metric_revision(
    windows, tmp_path, monkeypatch
):
    factory, made = fixture_factory()
    window = windows(factory)
    studio, live = window.still, window.live
    load(studio)
    studio.controls.lipstick.enabled.setChecked(True)
    wait_for(lambda: studio.export_ready)
    assert studio.calculate_metrics()
    wait_for(lambda: studio.metrics_ready)
    old = studio.metrics_result.request
    live.lipstick.enabled.setChecked(True)
    live.lipstick.selection.setCurrentIndex(1)
    live.lipstick.amount.slider.setValue(55)
    live.glasses.enabled.setChecked(True)
    live.glasses.selection.setCurrentIndex(1)
    source = start(window, made)
    frame = bgr()
    publish(live, source, frame)
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.No)
    live.snapshot_button.click()
    assert window.tabs.currentWidget() is live and studio.metrics_ready

    def change_while_confirming(*args):
        window._capture_live_snapshot()  # The duplicate request cannot enter a second prompt.
        live.lipstick.amount.slider.setValue(59)
        return QMessageBox.StandardButton.Yes

    monkeypatch.setattr(QMessageBox, "question", change_while_confirming)
    live.snapshot_button.click()
    assert window.tabs.currentWidget() is live and studio.source_revision[0] == old.source_id
    publish(live, source, frame)
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Yes)
    live.snapshot_button.click()
    assert window.tabs.currentWidget() is studio and not studio.metrics_ready
    wait_for(lambda: studio.export_ready and source.closed.is_set())
    current = studio.latest
    assert current.request.path is None and current.request.source_id == old.source_id + 1
    assert studio.source_label.text() == "Camera snapshot"
    assert studio.controls.lipstick.amount.slider.value() == 59
    assert studio.recipe.lipstick == live.lipstick.value()
    assert studio.recipe.glasses == live.glasses.value()
    expected = np.rint(preview_rgb(frame, 480) * 255).astype(np.uint8)
    np.testing.assert_array_equal(pixels(current.original), expected)
    assert live.latest is None

    studio.reset_all()
    wait_for(lambda: studio.export_ready)
    outcome = []
    studio.exported.connect(outcome.append)
    image_path = tmp_path / "snapshot.png"
    assert studio.export_current(image_path)
    wait_for(lambda: bool(outcome))
    assert outcome[-1].error is None
    np.testing.assert_array_equal(cv2.imread(str(image_path))[..., ::-1], expected)
    assert studio.calculate_metrics()
    wait_for(lambda: studio.metrics_ready)
    report_path = tmp_path / "current-metrics.json"
    assert studio.export_current_metrics(report_path)
    wait_for(lambda: len(outcome) == 2)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["source_id"] == current.request.source_id
    assert report["render_revision"] == studio.latest.request.revision
    assert report["measurements"]["psnr"]["status"] == "positive_infinity"
