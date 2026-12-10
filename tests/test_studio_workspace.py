"""Offline Qt acceptance tests for the application shell and Still Studio."""

from __future__ import annotations

import json
from threading import Event, get_ident
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QEventLoop, QPointF, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from dsp_facial_studio.app import VerticalSliceEngine, create_main_window, default_sample_path
from dsp_facial_studio.effects.age import SkinEffect
from dsp_facial_studio.effects.composition import EffectRecipe
from dsp_facial_studio.effects.expressions import GeometricEffect
from dsp_facial_studio.still_session import StillImageSession
from dsp_facial_studio.vision.classical import ClassicalHaarGeometryProvider
from dsp_facial_studio.vision.inspector import GeometryInspectorEngine

SAMPLE = default_sample_path()


def wait_for(predicate, timeout=8):
    if predicate():
        return
    loop = QEventLoop()
    poll = QTimer(interval=5)
    timer = QTimer(singleShot=True, interval=timeout * 1000)

    def check():
        if predicate():
            loop.quit()

    poll.timeout.connect(check)
    timer.timeout.connect(loop.quit)
    poll.start()
    timer.start()
    loop.exec()
    assert predicate(), "Timed out waiting for Qt work"


@pytest.fixture
def make_window(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    windows = []

    def make(session=None, *, enable_onnx=False, initial=None, lazy=False):
        window = create_main_window(
            None if lazy else VerticalSliceEngine(SAMPLE, max_dimension=240),
            None
            if lazy
            else GeometryInspectorEngine(SAMPLE, max_dimension=240, enable_onnx=enable_onnx),
            enable_onnx=enable_onnx,
            initial_still_path=initial,
            still_session_factory=session or (lambda: StillImageSession(max_dimension=480)),
        )
        windows.append(window)
        window.resize(1280, 720)
        window.show()
        wait_for(lambda: not window._inspection_running)
        return window

    yield make
    for window in windows:
        window.close()
        wait_for(lambda w=window: not w.isVisible())
        window.deleteLater()
    app.processEvents()


def load(studio, path=SAMPLE):
    studio.load_path(path)
    wait_for(lambda: studio.export_ready)
    return studio.latest


def test_backend_indicator_distinguishes_request_and_applied_renderer(make_window):
    studio = make_window().still
    load(studio)
    studio.controls.glasses.enabled.setChecked(True)
    wait_for(lambda: studio.export_ready and studio.latest.execution.renderers)
    assert studio.latest.execution.geometry == "classical_haar"
    assert "Requested Classical Haar / CPU" in studio.execution_label.text()
    assert "Actual Classical Haar / CPU DSP" in studio.execution_label.text()
    assert "Planar glasses" in studio.execution_label.text()


def pixels(frame):
    return np.frombuffer(frame.pixels, dtype=np.uint8).reshape((*frame.hw, 3))


def test_scientific_metrics_exact_display_and_current_report_export(make_window, tmp_path):
    studio = make_window().still
    initial = load(studio)
    assert not studio.metrics_ready
    assert studio.quality.values["PSNR"].text() == "—"
    assert studio.calculate_metrics()
    wait_for(lambda: studio.metrics_ready)
    result = studio.metrics_result
    first = result.measurements
    assert studio.latest is initial
    assert result.calls.geometry == 1 and result.calls.segmentation == 0
    assert "0.00%" in studio.quality.values["Changed pixels"].text()
    assert "∞ dB" in studio.quality.values["PSNR"].text()
    assert first.face_ssim.value == pytest.approx(1)
    assert "Classical Haar" in studio.quality.region.text()
    target = tmp_path / "measurements.json"
    assert studio.export_current_metrics(target)
    wait_for(lambda: studio.export_ready and target.exists())

    def reject_nonstandard(literal):
        raise ValueError(literal)

    record = json.loads(target.read_text(encoding="utf-8"), parse_constant=reject_nonstandard)
    assert record["schema_version"] == 1
    assert record["render_revision"] == initial.request.revision
    assert record["measurements"]["psnr"]["value"] is None
    assert record["measurements"]["psnr"]["status"] == "positive_infinity"
    assert record["native_shape_hw"] == list(initial.native_hw)
    assert record["measurements"]["working_shape_hw"] == list(initial.original.hw)
    assert str(SAMPLE) not in target.read_text(encoding="utf-8")
    studio.controls.lipstick.enabled.setChecked(True)
    assert not studio.export_current_metrics(tmp_path / "stale.json")
    wait_for(lambda: studio.export_ready)
    assert studio.calculate_metrics()
    wait_for(lambda: studio.metrics_ready)
    assert studio.metrics_result.measurements.psnr.value < float("inf")
    assert studio.metrics_result.calls.geometry == 1
    assert studio.metrics_result.calls.segmentation == 1
    edited = tmp_path / "edited.json"
    assert studio.export_current_metrics(edited)
    wait_for(lambda: studio.export_ready and edited.exists())
    record = json.loads(edited.read_text(encoding="utf-8"))
    assert record["recipe"]["lipstick"]["intensity"] > 0
    assert record["render_revision"] == studio.latest.request.revision


def test_metrics_missing_geometry_and_manual_flat_face(make_window, tmp_path, monkeypatch):
    monkeypatch.setattr(ClassicalHaarGeometryProvider, "detect", lambda *_: None)
    flat = tmp_path / "flat.png"
    assert cv2.imwrite(str(flat), np.full((64, 80, 3), 91, np.uint8))
    studio = make_window().still
    load(studio, flat)
    assert studio.calculate_metrics()
    wait_for(lambda: studio.metrics_ready)
    assert "no source face" in studio.quality.values["Face SSIM"].text()
    assert "Unavailable" in studio.quality.values["Face correlation"].text()
    studio.geometry.provider.setCurrentIndex(studio.geometry.provider.findData("manual"))
    studio.geometry.box.setText("1, 2, 40, 43")
    studio.apply_geometry()
    wait_for(lambda: studio.export_ready)
    assert not studio.metrics_ready
    assert studio.calculate_metrics()
    wait_for(lambda: studio.metrics_ready)
    report = studio.metrics_result.measurements
    assert report.face_region.bounds_xyxy == (1, 2, 42, 46)
    assert report.face_correlation.status == "zero_variance"
    assert "Undefined" in studio.quality.values["Face correlation"].text()
    assert "Manual geometry" in studio.quality.region.text()


@pytest.mark.parametrize("change", ["recipe", "image", "geometry", "reset", "close"])
def test_stale_or_closing_metrics_are_ignored(make_window, monkeypatch, change):
    started, release = Event(), Event()
    original_measure = StillImageSession.measure_render
    measure_threads = []

    def slow_measure(session, rendered_image):
        measure_threads.append(get_ident())
        started.set()
        assert release.wait(8)
        return original_measure(session, rendered_image)

    monkeypatch.setattr(StillImageSession, "measure_render", slow_measure)
    window = make_window()
    studio = window.still
    load(studio)
    old = studio.latest.request
    emitted = []
    studio.metrics_finished.connect(emitted.append)
    try:
        assert studio.calculate_metrics()
        wait_for(started.is_set)
        assert measure_threads[0] != get_ident()
        assert not studio.calculate_metrics()
        if change == "recipe":
            studio.controls.lipstick.enabled.setChecked(True)
            studio.controls.lipstick.amount.slider.setValue(60)
        elif change == "image":
            studio.load_path(SAMPLE)
        elif change == "geometry":
            studio.apply_geometry()
        elif change == "reset":
            studio.reset_all()
        else:
            window.close()
        assert studio.dispatcher.pending_count <= 1
        assert not studio.metrics_ready
    finally:
        release.set()
    if change == "close":
        wait_for(lambda: not window.isVisible())
    else:
        wait_for(lambda: studio.export_ready and studio.latest.request.revision > old.revision)
        assert studio.stale_results >= 1
        assert studio.quality.values["PSNR"].text() == "—"
        if change == "reset":
            assert studio.latest.processed.pixels == studio.latest.original.pixels
    assert not emitted


def test_metrics_worker_failure_preserves_render_and_allows_retry(make_window, monkeypatch):
    window = make_window()
    studio = window.still
    prior = load(studio)
    real = StillImageSession.measure_render
    with monkeypatch.context() as scope:
        scope.setattr(StillImageSession, "measure_render", Mock(side_effect=ValueError("fixture")))
        assert studio.calculate_metrics()
        wait_for(lambda: "failed" in studio.quality.message.text().lower())
    assert studio.latest is prior and studio.export_ready and not studio.metrics_ready
    assert StillImageSession.measure_render is real
    assert studio.calculate_metrics()
    wait_for(lambda: studio.metrics_ready)


def test_shell_navigation_retains_scientific_workspaces_and_uses_classical_defaults(
    make_window, monkeypatch
):
    forbidden = Mock(side_effect=AssertionError("No physical camera in Phase 4A"))
    optional = Mock(side_effect=AssertionError("ONNX is not enabled"))
    monkeypatch.setattr(cv2, "VideoCapture", forbidden)
    monkeypatch.setattr("dsp_facial_studio.still_session.OnnxFaceLandmarkerProvider", optional)
    window = make_window()
    assert window.windowTitle() == "DSP Facial Studio"
    assert [window.tabs.tabText(i) for i in range(window.tabs.count())] == [
        "Still Studio",
        "Live Try-On",
        "DSP Laboratory",
        "Geometry and Segmentation Inspector",
    ]
    assert window.tabs.currentWidget() is window.still
    assert window.still.status_label.text() == "No image loaded"
    assert window.still.geometry.provider.findData("onnx_landmarker") == -1
    window.tabs.setCurrentIndex(2)
    window.sigma_slider.setValue(11)
    wait_for(lambda: "Mode: gaussian | Sigma=2.75" in window.metrics_label.text())
    window.tabs.setCurrentIndex(3)
    wait_for(lambda: window._last_inspection is not None)
    assert not window._last_inspection.missing_face
    for index, rasters in (
        (2, ((window.orig_img_item, window.orig_vb), (window.proc_img_item, window.proc_vb))),
        (
            3,
            (
                (window.insp_orig_item, window.insp_orig_vb),
                (window.insp_out_item, window.insp_out_vb),
            ),
        ),
    ):
        window.tabs.setCurrentIndex(index)
        QTest.qWait(20)
        for raster, view in rasters:
            h, w = raster.image.shape[:2]
            (x0, x1), (y0, y1) = view.viewRange()
            assert x0 <= 0 and x1 >= w and y0 <= 0 and y1 >= h
    window.tabs.setCurrentIndex(1)
    window.tabs.setCurrentIndex(0)
    studio = window.still
    studio.sample_button.click()
    wait_for(lambda: studio.export_ready)
    studio.controls.lipstick.enabled.setChecked(True)
    wait_for(lambda: studio.export_ready)
    assert studio.latest.provider == "classical_haar"
    optional.assert_not_called()
    forbidden.assert_not_called()


def test_opt_in_offers_onnx_without_opening_it(make_window, monkeypatch):
    optional = Mock(side_effect=AssertionError("Opt-in does not select a provider"))
    monkeypatch.setattr("dsp_facial_studio.still_session.OnnxFaceLandmarkerProvider", optional)
    studio = make_window(enable_onnx=True).still
    assert studio.geometry.provider.findData("onnx_landmarker") >= 0
    assert studio.geometry.provider.currentData() == "classical_haar"
    optional.assert_not_called()


def test_load_dimensions_identity_errors_and_recovery(make_window, tmp_path):
    studio = make_window().still
    result = load(studio)
    assert result.original is result.processed
    assert max(result.original.hw) == 480 and max(result.native_hw) > 480
    assert "Source " in studio.size_label.text() and "Working " in studio.size_label.text()
    assert result.cache.retained_array_bytes <= result.cache.byte_limit
    bad = tmp_path / "corrupt.png"
    bad.write_text("not an image", encoding="utf-8")
    studio.load_path(bad)
    assert studio.latest is None and not studio.export_ready
    wait_for(lambda: studio.status_label.text() == "Loading failed")
    assert studio.detail_label.text() == "Could not open corrupt.png. Choose a readable image."
    assert "decode" in studio.detail_label.toolTip()
    assert studio.compare._original.isNull()
    assert load(studio).original.pixels == result.original.pixels


def test_tint_preset_disable_and_selective_reset_preserve_other_effects(make_window):
    studio = make_window().still
    original = load(studio).original
    lipstick, hair = studio.controls.lipstick, studio.controls.hair
    lipstick.selection.setCurrentIndex(lipstick.selection.findData("lipstick.coral"))
    lipstick.enabled.setChecked(True)
    lipstick.amount.slider.setValue(62)
    hair.enabled.setChecked(True)
    wait_for(lambda: studio.export_ready)
    assert studio.recipe.lipstick.identifier == "lipstick.coral"
    assert studio.recipe.lipstick.intensity == 0.62
    assert studio.latest.processed.pixels != original.pixels
    assert studio.latest.original is original
    lipstick.enabled.setChecked(False)
    assert studio.recipe.lipstick is None and studio.recipe.hair_tint
    lipstick.enabled.setChecked(True)
    assert studio.recipe.lipstick.intensity == 0.62
    lipstick.reset()
    assert studio.recipe.lipstick is None and studio.recipe.hair_tint
    studio.reset_button.click()
    wait_for(lambda: studio.export_ready)
    assert studio.recipe == EffectRecipe()
    assert studio.latest.processed is original


@pytest.mark.parametrize("mode", ["smile", "sad", "angry", "surprise", "neutral"])
def test_geometry_controls_map_to_backend_recipe(make_window, mode):
    studio = make_window().still
    load(studio)
    controls = studio.controls
    controls.expression.mode.setCurrentIndex(controls.expression.mode.findData(mode))
    controls.expression.brow.slider.setValue(35)
    controls.shape.eyes.slider.setValue(-40)
    controls.shape.slim.slider.setValue(25)
    wait_for(lambda: studio.export_ready)
    expected = ["brow_raise", "eye_reduce", "face_slim"]
    if mode != "neutral":
        expected.insert(0, mode)
    assert [cue.effect.value for cue in studio.recipe.geometry] == expected
    controls.shape.eyes.slider.setValue(25)
    assert any(cue.effect == GeometricEffect.EYE_ENLARGE for cue in studio.recipe.geometry)
    assert all(cue.effect != GeometricEffect.EYE_REDUCE for cue in studio.recipe.geometry)


def test_skin_and_glasses_parameters_follow_accepted_ranges(make_window):
    studio = make_window().still
    load(studio)
    skin, glasses = studio.controls.skin, studio.controls.glasses
    skin.mode.setCurrentIndex(skin.mode.findData("aging"))
    skin.fine.slider.setValue(160)
    assert studio.recipe.skin.fine_gain == 1.6
    assert not skin.tone.slider.isEnabled()
    skin.mode.setCurrentIndex(skin.mode.findData("rejuvenation"))
    skin.tone.slider.setValue(20)
    assert studio.recipe.skin.fine_gain == 0.55 and studio.recipe.skin.tone_lift == 0.020
    glasses.selection.setCurrentIndex(1)
    glasses.enabled.setChecked(True)
    glasses.scale.slider.setValue(114)
    glasses.amount.slider.setValue(70)
    wait_for(lambda: studio.export_ready)
    assert studio.recipe.glasses.preset_id == glasses.selection.currentData()
    assert (studio.recipe.glasses.scale, studio.recipe.glasses.opacity) == (1.14, 0.7)
    glasses.reset()
    assert studio.recipe.glasses is None and studio.recipe.skin


def test_linked_zoom_pan_pixel_centers_and_resize(make_window):
    window = make_window()
    studio = window.still
    load(studio)
    view = studio.compare
    location = QPointF(201, 168)
    before = view.image_to_widget(0, location)
    assert (view.widget_to_image(0, before) - location).manhattanLength() < 1e-8
    view.zoom_at(0, before, 2)
    assert (view.image_to_widget(0, location) - before).manhattanLength() < 1e-8
    view.pan_by(QPointF(25, -17))
    for i in (0, 1):
        assert (
            view.widget_to_image(i, view.image_to_widget(i, location)) - location
        ).manhattanLength() < 1e-8
    assert view.image_to_widget(0, location) - view.pane(0).center() == (
        view.image_to_widget(1, location) - view.pane(1).center()
    )
    studio.actual_button.click()
    assert view.scale * view.devicePixelRatioF() == pytest.approx(1.0)
    studio.fit_button.click()
    window.resize(1050, 590)
    QTest.qWait(15)
    assert view.pane(0).width() > 125
    assert view.scale * studio.latest.original.hw[0] <= view.height()


def test_missing_face_manual_box_pick_and_provenance(make_window, tmp_path):
    studio = make_window().still
    blank = tmp_path / "blank.png"
    assert cv2.imwrite(str(blank), np.full((260, 240, 3), 120, np.uint8))
    load(studio, blank)
    studio.controls.glasses.enabled.setChecked(True)
    wait_for(lambda: studio.export_ready)
    assert studio.status_label.text() == "Manual geometry required"
    studio.categories.setCurrentRow(studio.pages.count() - 1)
    geom = studio.geometry
    geom.provider.setCurrentIndex(geom.provider.findData("manual"))
    geom.box.setText("900, 900, 10, 10")
    studio.apply_geometry()
    assert studio.status_label.text() == "Invalid manual geometry"
    geom.pick_box.setChecked(True)
    corner = studio.compare.image_to_widget(0, QPointF(30, 30)).toPoint()
    QTest.mouseClick(studio.compare, Qt.MouseButton.LeftButton, pos=corner)
    assert studio.compare.first_box_corner == pytest.approx((30, 30), abs=1.3)
    assert "Pick the opposite corner" in geom.pick_feedback.text()
    opposite = studio.compare.image_to_widget(0, QPointF(210, 205)).toPoint()
    QTest.mouseClick(studio.compare, Qt.MouseButton.LeftButton, pos=opposite)
    assert not geom.pick_box.isChecked() and geom.box.text()
    assert studio.compare.first_box_corner is None
    geom.pick.setChecked(True)
    pane_point = studio.compare.image_to_widget(0, QPointF(80, 95))
    QTest.mouseClick(studio.compare, Qt.MouseButton.LeftButton, pos=pane_point.toPoint())
    assert geom.point.text() and not geom.pick.isChecked()
    geom.anchor.setCurrentIndex(geom.anchor.findData("right_eye_center"))
    geom.point.setText("157, 95")
    studio.apply_geometry()
    wait_for(lambda: studio.export_ready)
    assert studio.latest.box == pytest.approx((30, 30, 180, 175), abs=1.3)
    assert studio.latest.provider == "manual"
    tags = {name: source for name, _, source in studio.latest.landmarks}
    assert tags["left_eye_center"] == tags["right_eye_center"] == "manual"
    assert "estimated" in tags.values()
    assert "2 manual" in studio.geometry.provenance.text()
    assert studio.latest.processed is not studio.latest.original


class GatedSession(StillImageSession):
    def __init__(self, entered, release, calls):
        super().__init__(max_dimension=360)
        self.entered, self.release, self.thread_calls = entered, release, calls

    def render(self, recipe, **kwargs):
        self.thread_calls.append(("render", get_ident()))
        if recipe.lipstick and not self.entered.is_set():
            self.entered.set()
            if not self.release.wait(8):
                raise RuntimeError("Test did not release its render gate")
        return super().render(recipe, **kwargs)

    def close(self):
        self.thread_calls.append(("close", get_ident()))
        super().close()


@pytest.mark.parametrize("replace_source", [False, True])
def test_rapid_slider_updates_and_source_replacement_reject_stale_result(
    make_window, tmp_path, replace_source
):
    entered, release, calls = Event(), Event(), []
    window = make_window(lambda: GatedSession(entered, release, calls))
    studio = window.still
    first = load(studio)
    accepted = []
    studio.accepted.connect(accepted.append)
    second = tmp_path / "north.png"
    assert cv2.imwrite(str(second), np.full((171, 217, 3), 94, np.uint8))
    heartbeat = Event()
    try:
        studio.controls.lipstick.enabled.setChecked(True)
        wait_for(entered.is_set)
        for i in range(20, 80):
            studio.controls.lipstick.amount.slider.setValue(i)
        assert studio.dispatcher.pending_count == studio.dispatcher.peak_pending == 1
        assert studio.dispatcher.replaced >= 50
        assert not studio.export_current(tmp_path / "stale.png")
        assert not studio.export_button.isEnabled()
        if replace_source:
            studio.load_path(second)
            assert studio.latest is None
        QTimer.singleShot(0, heartbeat.set)
        wait_for(heartbeat.is_set)
    finally:
        release.set()
    wait_for(lambda: studio.export_ready)
    assert studio.stale_results == 1
    assert len(accepted) == 1
    if replace_source:
        assert accepted[0].request.source_id != first.request.source_id
        assert studio.latest.original.hw == (171, 217)
        assert studio.latest.processed is studio.latest.original
    else:
        assert accepted[0].request.source_id == first.request.source_id
        assert studio.latest.original is first.original
        assert studio.latest.request.recipe.lipstick.intensity == 0.79
    assert not (tmp_path / "stale.png").exists()
    assert {thread for _, thread in calls}.isdisjoint({get_ident()})


def test_render_failure_is_reported_and_can_recover(make_window):
    class BrokenRender(StillImageSession):
        def render(self, recipe, **kwargs):
            if recipe.lipstick:
                raise RuntimeError("controlled render failure")
            return super().render(recipe, **kwargs)

    studio = make_window(lambda: BrokenRender(max_dimension=400)).still
    load(studio)
    studio.controls.lipstick.enabled.setChecked(True)
    wait_for(lambda: studio.status_label.text() == "Rendering failed")
    assert "controlled render failure" in studio.detail_label.text()
    assert not studio.export_ready
    studio.reset_all()
    wait_for(lambda: studio.export_ready)
    assert studio.latest.original is studio.latest.processed


def test_export_current_pixels_resolution_jpeg_and_no_source_overwrite(make_window, tmp_path):
    src = tmp_path / "portrait.jpg"
    src.write_bytes(SAMPLE.read_bytes())
    studio = make_window().still
    load(studio, src)
    studio.controls.lipstick.enabled.setChecked(True)
    wait_for(lambda: studio.export_ready)
    before = src.read_bytes()
    completed = []
    studio.exported.connect(completed.append)
    rejected = tmp_path / "unconfirmed.png"
    assert studio.export_current(rejected)
    wait_for(lambda: len(completed) == 1)
    assert "reduced working resolution" in completed[-1].error and not rejected.exists()
    png = tmp_path / "current.png"
    assert studio.export_current(png, allow_working_resolution=True)
    wait_for(lambda: len(completed) == 2)
    assert completed[-1].error is None
    loaded = cv2.imread(str(png))
    np.testing.assert_array_equal(loaded[:, :, ::-1], pixels(studio.latest.processed))
    jpg = tmp_path / "current.jpg"
    assert studio.export_current(jpg, allow_working_resolution=True)
    wait_for(lambda: len(completed) == 3)
    assert completed[-1].error is None
    assert cv2.imread(str(jpg)).shape == loaded.shape
    for path, expected in ((src, "differ"), (png, "FileExistsError")):
        count = len(completed)
        assert studio.export_current(path, allow_working_resolution=True)
        wait_for(lambda count=count: len(completed) == count + 1)
        assert expected in completed[-1].error
    assert src.read_bytes() == before


def test_close_while_rendering_drops_pending_and_waits_asynchronously(make_window):
    entered, release, calls = Event(), Event(), []
    window = make_window(lambda: GatedSession(entered, release, calls))
    studio = window.still
    load(studio)
    try:
        studio.controls.lipstick.enabled.setChecked(True)
        wait_for(entered.is_set)
        studio.controls.lipstick.amount.slider.setValue(40)
        assert studio.dispatcher.pending_count == 1
        assert not window.close() and window.isVisible()
        heartbeat = Event()
        QTimer.singleShot(0, heartbeat.set)
        wait_for(heartbeat.is_set)
        assert studio.dispatcher.pending_count == 0
    finally:
        release.set()
    wait_for(lambda: not window.isVisible())
    assert [operation for operation, _ in calls] == ["render", "render", "close"]
    assert len({thread for _, thread in calls}) == 1


@pytest.mark.parametrize("size", [(1280, 720), (1920, 1080), (1000, 620)])
def test_responsive_layout_and_keyboard_focus(make_window, size):
    window = make_window()
    studio = window.still
    load(studio)
    window.resize(*size)
    QTest.qWait(20)
    studio.categories.setCurrentRow(0)
    page = studio.pages.currentWidget()
    assert (window.width(), window.height()) == size
    assert studio.compare.width() > 350
    assert page.viewport().width() > 235
    assert all(
        button.geometry().right() <= studio.width()
        for button in (studio.open_button, studio.export_button)
    )
    studio.open_button.setFocus()
    QTest.keyClick(studio.open_button, Qt.Key.Key_Tab)
    assert studio.sample_button.hasFocus()


def test_explicit_initial_path_and_save_dialog_choose_current_resolution_and_format(
    make_window, monkeypatch, tmp_path
):
    window = make_window(initial=SAMPLE)
    studio = window.still
    wait_for(lambda: studio.export_ready)
    assert studio.latest.request.path == SAMPLE
    attempts = []
    sent = []
    studio.exported.connect(sent.append)
    target = tmp_path / "dialog-png.png"

    def confirm(parent, title, prompt):
        attempts.append((title, prompt))
        return QMessageBox.StandardButton.Yes

    monkeypatch.setattr(QMessageBox, "question", confirm)
    save = Mock(return_value=(str(target), "PNG image (*.png)"))
    monkeypatch.setattr(QFileDialog, "getSaveFileName", save)
    studio.export_button.click()
    wait_for(lambda: bool(sent))
    assert sent[0].error is None and target.exists()
    assert "450 × 480" in attempts[0][1]
    assert "JPEG image" in save.call_args.args[3]


def test_compact_category_selector_keeps_controls_and_both_panes_visible(make_window):
    window = make_window()
    studio = window.still
    load(studio)
    window.resize(560, 550)
    QTest.qWait(20)
    assert studio.compact_categories.isVisible() and not studio.categories.isVisible()
    assert window.tabs.tabText(3) == "Inspector"
    assert window.tabs.tabToolTip(3) == "Geometry and Segmentation Inspector"
    assert window.tabs.tabBar().accessibleTabName(3) == window.tabs.tabToolTip(3)
    studio.compact_categories.setCurrentIndex(4)
    assert studio.categories.currentRow() == studio.pages.currentIndex() == 4
    assert studio.compare.pane(1).right() <= studio.compare.width()
    assert studio.pages.mapTo(studio, studio.pages.rect().topRight()).x() <= studio.width()
    window.resize(1280, 720)
    QTest.qWait(20)
    assert studio.categories.isVisible() and not studio.compact_categories.isVisible()
    assert studio.categories.currentRow() == 4


def test_science_engines_are_lazy_and_reused_off_gui_thread(make_window, monkeypatch):
    created, calls = [], []

    class CheckedDsp(VerticalSliceEngine):
        def __init__(self, path):
            created.append(("dsp", get_ident()))
            super().__init__(path, max_dimension=240)

        def process(self, **kwargs):
            calls.append(("dsp", get_ident()))
            return super().process(**kwargs)

    class CheckedInspector(GeometryInspectorEngine):
        def __init__(self, image_path, *, enable_onnx):
            created.append(("inspect", get_ident()))
            super().__init__(image_path, max_dimension=240, enable_onnx=enable_onnx)

        def inspect(self, **kwargs):
            calls.append(("inspect", get_ident()))
            return super().inspect(**kwargs)

        def close(self):
            calls.append(("close", get_ident()))
            super().close()

    monkeypatch.setattr("dsp_facial_studio.app.VerticalSliceEngine", CheckedDsp)
    monkeypatch.setattr("dsp_facial_studio.app.GeometryInspectorEngine", CheckedInspector)
    window = make_window(lazy=True)
    load(window.still)
    assert not created and not calls
    window.tabs.setCurrentIndex(2)
    assert "filtering" in window.metrics_label.text()
    wait_for(lambda: window.metrics_label.text().startswith("Mode: "))
    assert [tag for tag, _ in created] == ["dsp"]
    window.tabs.setCurrentIndex(3)
    assert "analyzing" in window.insp_status_label.text()
    wait_for(lambda: window._last_inspection is not None)
    for index in (0, 3, 2, 0):
        window.tabs.setCurrentIndex(index)
    assert [tag for tag, _ in created] == ["dsp", "inspect"]
    assert [tag for tag, _ in calls] == ["dsp", "inspect"]
    window.close()
    wait_for(lambda: not window.isVisible())
    assert [tag for tag, _ in calls] == ["dsp", "inspect", "close"]
    assert all(tid != get_ident() for _, tid in created + calls)


def test_failed_first_science_source_can_be_replaced(make_window, monkeypatch, tmp_path):
    from PySide6.QtWidgets import QFileDialog

    unreadable = tmp_path / "unreadable.png"
    unreadable.write_text("invalid", encoding="utf-8")
    window = make_window(initial=unreadable, lazy=True)
    wait_for(lambda: window.still.status_label.text() == "Loading failed")
    window.tabs.setCurrentIndex(2)
    wait_for(lambda: "Could not process unreadable.png" in window.metrics_label.text())
    assert window.orig_img_item.image is None
    assert "decode" in window.metrics_label.toolTip()
    window.tabs.setCurrentIndex(3)
    wait_for(lambda: "Could not analyze unreadable.png" in window.insp_status_label.text())
    assert window.insp_out_item.image is None

    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(SAMPLE), ""))
    window.insp_load_btn.click()
    wait_for(lambda: window._last_inspection is not None)
    window.tabs.setCurrentIndex(2)
    window.load_btn.click()
    wait_for(lambda: window.metrics_label.text().startswith("Mode: "))
    assert window.orig_img_item.image.shape[:2] == (800, 750)


def test_dsp_drops_obsolete_requests_while_first_filter_runs(make_window, monkeypatch, tmp_path):
    entered, release = Event(), Event()
    processed = []
    image = tmp_path / "new.png"
    assert cv2.imwrite(str(image), np.full((90, 100, 3), 175, dtype=np.uint8))

    class GatedDsp(VerticalSliceEngine):
        def process(self, **kwargs):
            if not entered.is_set():
                entered.set()
                assert release.wait(8), "Test did not release the first filter"
            processed.append((self.image_path, kwargs["sigma"]))
            return super().process(**kwargs)

    monkeypatch.setattr("dsp_facial_studio.app.VerticalSliceEngine", GatedDsp)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(image), ""))
    window = make_window(lazy=True)
    presented = []
    initial_set_image = window.orig_img_item.setImage

    def record(data, **kwargs):
        presented.append(data.shape)
        initial_set_image(data, **kwargs)

    monkeypatch.setattr(window.orig_img_item, "setImage", record)
    heartbeat = Event()
    try:
        window.tabs.setCurrentIndex(2)
        wait_for(entered.is_set)
        window.sigma_slider.setValue(9)
        window.sigma_slider.setValue(10)
        window.load_btn.click()
        window.sigma_slider.setValue(13)
        QTimer.singleShot(0, heartbeat.set)
        wait_for(heartbeat.is_set)
    finally:
        release.set()
    wait_for(lambda: "Sigma=3.25" in window.metrics_label.text())
    assert processed == [(SAMPLE, 2.0), (image, 3.25)]
    assert presented == [(90, 100, 3)]


def test_inspector_source_replacement_clears_overlay_with_invalid_manual_input(
    make_window, monkeypatch, tmp_path
):
    window = make_window(lazy=True)
    window.tabs.setCurrentIndex(3)
    wait_for(lambda: window._last_inspection is not None)
    assert window.insp_out_item.image is not None
    replacement = tmp_path / "replacement.png"
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(replacement), ""))
    window.manual_box_edit.setText("invalid box")
    window.insp_load_btn.click()
    assert window._last_inspection is None
    assert window.insp_orig_item.image is None
    assert window.insp_out_item.image is None


def test_glasses_opacity_reuses_analysis_and_geometric_rgb(make_window, monkeypatch):
    remap = Mock(wraps=cv2.remap)
    monkeypatch.setattr(cv2, "remap", remap)
    studio = make_window().still
    load(studio)
    studio.controls.shape.eyes.slider.setValue(25)
    wait_for(lambda: studio.export_ready)
    studio.controls.glasses.enabled.setChecked(True)
    wait_for(lambda: studio.export_ready)
    assert remap.call_count == 1
    assert studio.latest is not None
    calls = studio.latest.calls

    for opacity in (70, 45, 85):
        studio.controls.glasses.amount.slider.setValue(opacity)
        wait_for(lambda: studio.export_ready)
        assert studio.latest.calls == calls
        assert {"warped_rgb", "output_anchors"} <= set(studio.latest.cache_hits)
        assert remap.call_count == 1


def test_classical_parts_runs_on_still_worker_and_manual_revision_supersedes_it(
    make_window, monkeypatch
):
    entered, release = Event(), Event()
    thread_ids = []
    detect = ClassicalHaarGeometryProvider.detect

    def guarded(provider, image, **kwargs):
        if provider.name == "classical_parts":
            thread_ids.append(get_ident())
            entered.set()
            assert release.wait(8), "Test did not release classical part detection"
        return detect(provider, image, **kwargs)

    monkeypatch.setattr(ClassicalHaarGeometryProvider, "detect", guarded)
    studio = make_window(lazy=True).still
    load(studio)
    studio.categories.setCurrentRow(studio.pages.count() - 1)
    geometry = studio.geometry
    try:
        geometry.provider.setCurrentIndex(geometry.provider.findData("classical_parts"))
        studio.apply_geometry()
        wait_for(entered.is_set)
        geometry.provider.setCurrentIndex(geometry.provider.findData("manual"))
        geometry.box.setText("120,105,220,220")
        geometry.anchor.setCurrentIndex(geometry.anchor.findData("nose_tip"))
        geometry.point.setText("220,235")
        studio.apply_geometry()
        assert studio.dispatcher.pending_count == 1
    finally:
        release.set()
    wait_for(lambda: studio.export_ready)
    assert thread_ids and all(tid != get_ident() for tid in thread_ids)
    assert studio.latest.provider == "manual"
    assert studio.latest.legacy.points[2].source == "manual"
    assert studio.latest.legacy.points[2].xy == (220.0, 235.0)
    assert "Nose: manual" in geometry.provenance.text()
    assert studio.latest.calls.geometry == 2
    assert studio.stale_results >= 1


def test_inspector_legacy_overlay_uses_cached_geometry(make_window, monkeypatch):
    window = make_window(lazy=True)
    window.tabs.setCurrentIndex(3)
    wait_for(lambda: window._last_inspection is not None)
    combo = window.provider_combo
    combo.setCurrentIndex(combo.findData("classical_parts"))
    wait_for(
        lambda: (
            window._last_inspection is not None
            and window._last_inspection.provider_name == "classical_parts"
        )
    )
    accepted = window._last_inspection
    initial = window.insp_out_item.image.copy()
    callback = Mock(side_effect=AssertionError("Overlay should reuse analysis"))
    monkeypatch.setattr(ClassicalHaarGeometryProvider, "detect", callback)
    window.legacy_cb.setChecked(True)
    assert window.legacy_points.isVisible()
    text = window.legacy_points.toPlainText()
    assert "leftEye" in text and "rightCheek" in text and "noseTip" in text
    assert not np.array_equal(initial, window.insp_out_item.image)
    window.legacy_cb.setChecked(False)
    np.testing.assert_array_equal(initial, window.insp_out_item.image)
    assert window._last_inspection is accepted
    callback.assert_not_called()


def test_advanced_age_controls_preserve_mode_defaults_export_and_reset(make_window, tmp_path):
    studio = make_window(lazy=True).still
    load(studio)
    studio.categories.setCurrentRow(1)
    skin, age = studio.controls.skin, studio.controls.age
    assert not age.shape[0].isEnabled()
    skin.mode.setCurrentIndex(1)
    assert studio.recipe.age is None
    skin.strength.slider.setValue(0)
    age.wrinkles[0].setChecked(True)
    age.hair_gray[0].setChecked(True)
    age.shape[0].setChecked(True)
    age.wrinkles[1].slider.setValue(38)
    wait_for(lambda: studio.export_ready)
    assert studio.latest.request.recipe.age.wrinkles == 0.38
    assert studio.latest.request.recipe.skin.intensity == 0
    assert studio.latest.processed is not studio.latest.original
    calls = studio.latest.calls
    age.wrinkles[2].click()
    wait_for(lambda: studio.export_ready)
    assert studio.latest.request.recipe.age.wrinkles == 0
    assert studio.latest.request.recipe.age.hair_gray == 0.55
    assert studio.latest.calls == calls
    path = tmp_path / "fr5-current.png"
    completed = []
    studio.exported.connect(completed.append)
    assert studio.export_current(path, allow_working_resolution=True)
    wait_for(lambda: bool(completed))
    assert completed[0].error is None and path.is_file()
    np.testing.assert_array_equal(
        cv2.imread(str(path))[:, :, ::-1], pixels(studio.latest.processed)
    )
    skin.mode.setCurrentIndex(2)
    assert not age.wrinkles[0].isEnabled() and not age.hair_gray[0].isEnabled()
    assert not age.shape[0].isChecked() and studio.recipe.age is None
    age.shape[0].setChecked(True)
    wait_for(lambda: studio.export_ready)
    assert studio.latest.request.recipe.active_geometry[-1].effect == SkinEffect.REJUVENATION
    studio.reset_all()
    wait_for(lambda: studio.export_ready)
    assert studio.latest.request.recipe == EffectRecipe()
    assert studio.latest.processed is studio.latest.original


def test_pending_age_edit_and_reset_reject_stale_render(make_window, monkeypatch):
    entered, release = Event(), Event()
    renders = []
    render = StillImageSession.render

    def gated(owner, recipe, **kwargs):
        if recipe.age:
            renders.append((recipe.age.wrinkles, get_ident()))
            entered.set()
            assert release.wait(8), "Did not release active aging recipe."
        return render(owner, recipe, **kwargs)

    monkeypatch.setattr(StillImageSession, "render", gated)
    studio = make_window(lazy=True).still
    load(studio)
    age = studio.controls.age
    try:
        studio.controls.skin.mode.setCurrentIndex(1)
        age.wrinkles[0].setChecked(True)
        wait_for(entered.is_set)
        age.wrinkles[1].slider.setValue(80)
        studio.reset_all()
        assert studio.dispatcher.pending_count == 1
        assert not studio.export_ready
    finally:
        release.set()
    wait_for(lambda: studio.export_ready)
    assert len(renders) == 1 and renders[0][1] != get_ident()
    assert studio.stale_results >= 1 and studio.latest.request.recipe.age is None
    assert studio.latest.original is studio.latest.processed


def test_manual_first_corner_clears_when_picking_is_cancelled(make_window):
    studio = make_window().still
    load(studio)
    studio.categories.setCurrentRow(studio.pages.count() - 1)
    studio.geometry.pick_box.setChecked(True)
    assert "first face-box corner" in studio.geometry.pick_feedback.text()
    first = studio.compare.image_to_widget(0, QPointF(80, 95)).toPoint()
    QTest.mouseClick(studio.compare, Qt.MouseButton.LeftButton, pos=first)
    assert studio.compare.first_box_corner is not None
    studio.categories.setCurrentRow(0)
    assert not studio.geometry.pick_box.isChecked()
    assert studio.compare.first_box_corner is None
