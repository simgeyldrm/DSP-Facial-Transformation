"""Exercise real scientific plots with deterministic, camera-free Qt retirement."""

from threading import Event

import cv2
import pytest
from PySide6 import QtMultimedia
from PySide6.QtWidgets import QApplication
from shiboken6 import isValid

from dsp_facial_studio.app import VerticalSliceEngine, create_main_window
from dsp_facial_studio.camera_devices import CameraDevice, CameraDeviceCatalogue
from dsp_facial_studio.vision.inspector import GeometryInspectorEngine
from test_studio_workspace import SAMPLE, wait_for


@pytest.fixture
def guarded_qt(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Physical camera access is prohibited", pytrace=False)

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setattr(QtMultimedia, "QMediaDevices", forbidden)
    monkeypatch.setattr(QtMultimedia, "QCamera", forbidden)
    monkeypatch.setattr(cv2, "VideoCapture", forbidden)
    app = QApplication.instance() or QApplication([])
    yield app, forbidden


class OfflineCatalogue(CameraDeviceCatalogue):
    def __init__(self):
        super().__init__()
        self.reads = 0

    def read(self):
        self.reads += 1
        return (CameraDevice(b"offline:fixture", "Synthetic camera"),)


def test_repeated_scientific_window_lifecycle(guarded_qt, own_studio_window, retire_studio_window):
    app, forbidden = guarded_qt
    for _ in range(20):
        catalogue = OfflineCatalogue()
        window = own_studio_window(
            create_main_window(
                VerticalSliceEngine(SAMPLE, max_dimension=240),
                GeometryInspectorEngine(SAMPLE, max_dimension=240),
                live_source_factory=forbidden,
                live_device_catalogue=catalogue,
            )
        )
        window.show()
        selector = window.live.camera_selector
        window.tabs.setCurrentWidget(window.live)
        selector.refresh_button.click()
        assert catalogue.reads == 2
        window.tabs.setCurrentWidget(window._inspector_tab)
        wait_for(lambda plot=window.insp_out_item: plot.image is not None)
        window.tabs.setCurrentWidget(window._dsp_tab)
        wait_for(lambda plot=window.orig_img_item: plot.image is not None)
        window.tabs.setCurrentWidget(window._inspector_tab)
        window.tabs.setCurrentWidget(window._dsp_tab)
        assert window.orig_img_item.scene() is not None
        assert window.insp_out_item.scene() is not None

        lab_plot, inspector_plot = window.orig_img_item, window.insp_out_item
        window.tabs.setCurrentWidget(window.live)
        timer = selector._refresh_timer
        catalogue.changed.emit()
        assert timer.isActive()
        retire_studio_window(window)

        assert not any(isValid(item) for item in (window, lab_plot, inspector_plot, timer))
        catalogue.changed.emit()
        app.processEvents()
        assert catalogue.reads == 2


def test_active_lab_work_retires_before_plot_destruction(
    guarded_qt, own_studio_window, retire_studio_window
):
    _, forbidden = guarded_qt
    entered, release, returned = Event(), Event(), Event()

    class GatedDsp(VerticalSliceEngine):
        def process(self, **kwargs):
            entered.set()
            assert release.wait(8), "Test did not release the active DSP computation"
            try:
                return super().process(**kwargs)
            finally:
                returned.set()

    window = own_studio_window(
        create_main_window(GatedDsp(SAMPLE, max_dimension=240), live_source_factory=forbidden)
    )
    window.show()
    plot = window.orig_img_item
    destroyed_after_compute = []
    plot.destroyed.connect(lambda: destroyed_after_compute.append(returned.is_set()))
    delivered = []
    window._dsp_lane.completed.connect(lambda *_: delivered.append(True))
    try:
        window.tabs.setCurrentWidget(window._dsp_tab)
        wait_for(entered.is_set)
        assert not window.close()
        assert window.isVisible() and isValid(plot)
        assert not returned.is_set()
    finally:
        release.set()
    retire_studio_window(window)
    assert destroyed_after_compute == [True]
    assert not delivered
    assert not isValid(plot)
