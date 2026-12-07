"""Offline discovery, routing, and capture ownership for the camera selector."""

from __future__ import annotations

from threading import Event

import cv2
import numpy as np
import pytest
from PySide6 import QtMultimedia
from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QApplication

from dsp_facial_studio.app import create_main_window
from dsp_facial_studio.camera import CameraError, CameraSettings
from dsp_facial_studio.camera_devices import MANUAL_MODE, CameraDevice, CameraDeviceCatalogue
from dsp_facial_studio.live_workspace import CameraLifecycle
from test_live_session import ControlledSource, bgr
from test_live_workspace import publish
from test_studio_workspace import wait_for

INTEGRATED = CameraDevice(b"qt:internal", "Integrated webcam")
USB = CameraDevice(b"qt:usb", "External USB webcam")
VIRTUAL = CameraDevice(b"17", "Virtual camera")


class Catalogue(CameraDeviceCatalogue):
    def __init__(self, devices=(INTEGRATED, USB, VIRTUAL), *, error=None):
        super().__init__()
        self.devices = devices
        self.error = error
        self.calls = 0

    def read(self):
        self.calls += 1
        if self.error:
            raise self.error
        return self.devices


@pytest.fixture
def scene(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")

    def forbidden(*_args, **_kwargs):
        pytest.fail("A real activation API must never run in this test", pytrace=False)

    monkeypatch.setattr(cv2, "VideoCapture", forbidden)
    monkeypatch.setattr(QtMultimedia, "QCamera", forbidden)
    app = QApplication.instance() or QApplication([])
    opened = []

    def make(catalogue, factory=None):
        made = []

        def create(settings):
            source = ControlledSource()
            made.append((settings, source))
            return source

        window = create_main_window(
            live_source_factory=factory or create, live_device_catalogue=catalogue
        )
        opened.append(window)
        window.show()
        return window, window.live, made

    yield make
    for window in opened:
        window.close()
        wait_for(lambda w=window: not w.isVisible())
        window.deleteLater()
    app.processEvents()


def select(live, identity):
    names = live.camera_selector.names
    assert names.findData(identity) != -1
    names.setCurrentIndex(names.findData(identity))


def test_qt_catalogue_uses_only_metadata_and_propagates_changes(scene, monkeypatch):
    class Descriptor:
        def __init__(self, item):
            self.item = item

        def id(self):
            return self.item.identity

        def description(self):
            return self.item.name

    class Metadata(QObject):
        videoInputsChanged = Signal()

        def __init__(self, parent):
            super().__init__(parent)
            monitors.append(self)

        def videoInputs(self):
            return [Descriptor(item) for item in (INTEGRATED, USB, CameraDevice(b"", "Invalid"))]

    monitors = []
    monkeypatch.setattr(QtMultimedia, "QMediaDevices", Metadata)
    window, live, made = scene(CameraDeviceCatalogue())
    assert not monitors and not live.start()
    window.tabs.setCurrentWidget(live)
    assert len(monitors) == 1
    assert live.camera_selector.names.findData(USB.identity) > 0
    monitors[0].videoInputsChanged.emit()
    wait_for(lambda: not live.camera_selector._dirty)
    assert live.camera_selector.names.count() == 3 and not made


@pytest.mark.parametrize("device", [INTEGRATED, USB, VIRTUAL], ids=["integrated", "usb", "virtual"])
def test_named_discovery_and_refresh_never_route_an_unverified_identity(scene, device):
    catalogue = Catalogue()
    window, live, made = scene(catalogue)
    assert catalogue.calls == 0 and live.state is CameraLifecycle.INACTIVE
    window.tabs.setCurrentWidget(live)
    select(live, device.identity)
    card = live.camera_selector
    assert card.names.currentText() == device.name
    assert "OpenCV binding unverified" in card.availability.text()
    assert not live.start_button.isEnabled() and not live.device.isEnabled()
    card.refresh_button.click()
    assert catalogue.calls == 2 and card.names.currentData() == device.identity
    assert not live.start() and not made


def test_duplicate_names_remain_distinct_and_keep_the_selected_identity_after_reorder(scene):
    a = CameraDevice(b"b", "USB webcam")
    b = CameraDevice(b"a", "USB webcam")
    catalogue = Catalogue((a, b))
    window, live, made = scene(catalogue)
    window.tabs.setCurrentWidget(live)
    card = live.camera_selector
    select(live, a.identity)
    assert card.names.itemText(card.names.findData(a.identity)) == "USB webcam (2)"
    assert card.names.itemText(card.names.findData(b.identity)) == "USB webcam (1)"
    catalogue.devices = (b, a)
    catalogue.changed.emit()
    wait_for(lambda: catalogue.calls == 2)
    assert card.names.currentData() == a.identity and card.names.currentText() == "USB webcam (2)"
    assert not made


def test_removed_selection_stays_unavailable_until_same_identity_returns(scene):
    catalogue = Catalogue()
    window, live, made = scene(catalogue)
    window.tabs.setCurrentWidget(live)
    card = live.camera_selector
    select(live, USB.identity)
    replacement = CameraDevice(b"different", USB.name)
    catalogue.devices = (INTEGRATED, replacement)
    catalogue.changed.emit()
    wait_for(lambda: "Selected camera is unavailable" in card.availability.text())
    assert card.names.currentData() == USB.identity and not live.start()
    catalogue.devices = (replacement, USB)
    card.refresh_button.click()
    assert card.names.currentData() == USB.identity
    assert "Available in Qt" in card.availability.text() and not made


@pytest.mark.parametrize(
    "error", [None, RuntimeError("catalogue failed"), ImportError("Qt missing")]
)
def test_manual_fallback_remains_routable_with_empty_or_unavailable_catalogue(scene, error):
    catalogue = Catalogue((), error=error)
    window, live, made = scene(catalogue)
    window.tabs.setCurrentWidget(live)
    card = live.camera_selector
    expected = "Camera list unavailable" if error else "No named cameras reported"
    assert expected in card.availability.text()
    assert card.names.currentText() == MANUAL_MODE and live.start_button.isEnabled()
    live.device.setValue(57)
    live.resolution.setCurrentIndex(1)
    assert not made
    live.start_button.click()
    wait_for(lambda: bool(made) and made[0][1].opened.is_set())
    assert made[0][0] == CameraSettings(device=57)
    result = publish(live, made[0][1], bgr((352, 800)))
    assert result.rgb.shape[:2] == (282, 640)


def test_catalogue_failure_never_substitutes_manual_for_a_named_selection(scene):
    catalogue = Catalogue()
    window, live, made = scene(catalogue)
    window.tabs.setCurrentWidget(live)
    select(live, USB.identity)
    catalogue.error = OSError("metadata unavailable")
    live.camera_selector.refresh_button.click()
    assert live.camera_selector.names.currentData() == USB.identity
    assert "Camera list unavailable" in live.camera_selector.availability.text()
    assert not live.start() and not made
    select(live, None)
    assert live.device.isEnabled() and live.start_button.isEnabled() and not made


def test_changed_source_during_retirement_requires_new_start_and_new_snapshot(scene):
    entered, release = Event(), Event()
    made = []

    class DelayedRead(ControlledSource):
        def read(self, cancelled):
            if self.frames.empty():
                entered.set()
                assert release.wait(8)
                return bgr(offset=9)
            return super().read(cancelled)

    def factory(settings):
        if made:
            assert made[0][1].closed.is_set()
            source = ControlledSource()
        else:
            source = DelayedRead()
            source.frames.put(bgr(offset=1))
        made.append((settings, source))
        return source

    catalogue = Catalogue()
    window, live, _ = scene(catalogue, factory)
    window.tabs.setCurrentWidget(live)
    live.device.setValue(2)
    try:
        assert live.start()
        wait_for(lambda: live.latest is not None and entered.is_set())
        before = live.snapshot_context()
        assert before is not None
        first = live.latest
        live.restart()
        assert live.state is CameraLifecycle.STOPPING
        assert not live.camera_selector.names.isEnabled()
        assert not live.camera_selector.refresh_button.isEnabled()
        assert not live.start_button.isEnabled() and not live.snapshot_button.isEnabled()
        assert not live.take_snapshot(before)
        catalogue.changed.emit()
        assert catalogue.calls == 1
        live.device.setValue(9)  # Even a programmatic change cancels the requested restart.
        assert not live.start() and len(made) == 1 and not made[0][1].closed.is_set()
    finally:
        release.set()
    wait_for(lambda: live.state is CameraLifecycle.INACTIVE)
    assert len(made) == 1 and live.latest is None and catalogue.calls == 2
    assert live.start()
    wait_for(lambda: len(made) == 2 and made[1][1].opened.is_set())
    assert made[1][0] == CameraSettings(device=9)
    assert live.latest is None and not live.take_snapshot(before)
    second = publish(live, made[1][1], bgr(offset=3))
    assert not np.array_equal(first.original_rgb, second.original_rgb)
    snapshot = live.take_snapshot(live.snapshot_context())
    np.testing.assert_array_equal(snapshot.rgb, second.original_rgb)
    assert not snapshot.rgb.flags.writeable
    window.close()
    wait_for(lambda: made[1][1].closed.is_set() and not window.isVisible())


def test_camera_connection_error_preserves_the_manual_choice_for_retry(scene):
    class Unavailable:
        def open(self):
            raise CameraError("Fixture device could not open")

        def close(self):
            pass

    window, live, _ = scene(Catalogue(), lambda settings: Unavailable())
    window.tabs.setCurrentWidget(live)
    live.device.setValue(19)
    assert live.start()
    wait_for(lambda: live.state is CameraLifecycle.FAILED and live.start_button.isEnabled())
    assert "Fixture device could not open" in live.frame_status.text()
    assert "manual OpenCV index" in live.frame_status.text() and live.device.value() == 19
