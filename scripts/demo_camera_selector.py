"""Capture offline selector states using fake metadata and a synthetic frame source."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import cv2
from demo_facial_parts import write_json
from demo_live_workspace import Fixture, wait_for

from dsp_facial_studio.app import create_main_window
from dsp_facial_studio.camera import CameraError
from dsp_facial_studio.camera_devices import CameraDevice, CameraDeviceCatalogue
from dsp_facial_studio.live_workspace import CameraLifecycle


class FakeCatalogue(CameraDeviceCatalogue):
    def __init__(self):
        super().__init__()
        self.integrated = CameraDevice(b"fixture:integrated", "Integrated webcam")
        self.usb_a = CameraDevice(b"fixture:usb-a", "USB webcam")
        self.usb_b = CameraDevice(b"fixture:usb-b", "USB webcam")
        self.virtual = CameraDevice(b"fixture:virtual", "Virtual camera")
        self.devices = (self.integrated, self.usb_a, self.usb_b, self.virtual)
        self.unavailable = False

    def read(self):
        if self.unavailable:
            raise RuntimeError("Synthetic metadata service unavailable")
        return self.devices


class UnavailableSource:
    def open(self):
        raise CameraError("Unable to open camera device 4 in the synthetic fixture.")

    def read(self, cancelled):
        return None

    def close(self):
        pass


def visual(app, output, scale):
    catalogue = FakeCatalogue()
    fixture = Fixture()
    received_settings = []

    def source(settings):
        received_settings.append(settings)
        if fixture.mode == "unavailable":
            return UnavailableSource()
        return fixture(settings)

    window = create_main_window(live_source_factory=source, live_device_catalogue=catalogue)
    window.resize(*((738, 690) if scale > 1 else (1280, 840)))
    live = window.live
    controls = live.camera_selector
    records = {}
    suffix = round(scale * 100)

    def capture(label, widget=None):
        app.processEvents()
        image = (widget or window).grab()
        name = f"{label}-{suffix}.png"
        if not image.save(str(output / name), "PNG"):
            raise OSError(f"Could not save {name}")
        records[label] = {
            "path": name,
            "pixels_wh": [image.width(), image.height()],
            "device_pixel_ratio": image.devicePixelRatio(),
            "selected": controls.names.currentText(),
            "availability": controls.availability.text(),
            "start_enabled": live.start_button.isEnabled(),
            "state": str(live.state),
        }

    window.show()
    try:
        window.tabs.setCurrentWidget(live)
        controls.names.showPopup()
        capture("01-named-options-menu", controls.names.view().window())
        controls.names.hidePopup()
        controls.names.setCurrentIndex(controls.names.findData(catalogue.usb_b.identity))
        assert not live.start() and not received_settings
        capture("02-named-unverified")

        catalogue.devices = (catalogue.integrated, catalogue.usb_a, catalogue.virtual)
        catalogue.changed.emit()
        wait_for(lambda: "Selected camera is unavailable" in controls.availability.text())
        assert controls.names.currentData() == catalogue.usb_b.identity
        capture("03-device-disconnected")
        catalogue.unavailable = True
        controls.refresh_button.click()
        capture("04-catalogue-error")
        catalogue.unavailable = False
        catalogue.devices = ()
        controls.names.setCurrentIndex(0)
        controls.refresh_button.click()
        assert not received_settings and "No named cameras" in controls.availability.text()
        live.device.setValue(4)
        capture("05-manual-fallback")

        assert live.start()
        wait_for(lambda: live.latest is not None)
        assert received_settings[-1].device == 4
        capture("06-running-synthetic")
        fixture.mode = "blocked"
        current = fixture.sources[-1]
        wait_for(current.reading.is_set)
        live.stop()
        assert live.state is CameraLifecycle.STOPPING and not controls.refresh_button.isEnabled()
        capture("07-retiring-ownership")
        current.release.set()
        wait_for(lambda: live.state is CameraLifecycle.INACTIVE and current.closed.is_set())

        fixture.mode = "unavailable"
        assert live.start()
        wait_for(lambda: live.state is CameraLifecycle.FAILED and live.start_button.isEnabled())
        capture("08-connection-error")
    finally:
        for item in fixture.sources:
            item.release.set()
        window.close()
        wait_for(lambda: not window.isVisible())
    write_json(
        output / f"selector-{suffix}.json",
        {"offscreen": True, "fake_metadata": True, "physical_capture": False, "screens": records},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scale", type=float, choices=(1.0, 1.5), default=1.0)
    args = parser.parse_args()
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ["QT_SCALE_FACTOR"] = str(args.scale)
    from PySide6 import QtMultimedia
    from PySide6.QtWidgets import QApplication

    def forbidden(*_args, **_kwargs):
        raise RuntimeError("Physical enumeration and capture are prohibited in this demo.")

    cv2.VideoCapture = QtMultimedia.QMediaDevices = QtMultimedia.QCamera = forbidden
    cv2.setNumThreads(1)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    visual(QApplication([]), args.output_dir, args.scale)


if __name__ == "__main__":
    main()
