"""Capture guarded offscreen screenshots and measure matched synthetic camera delivery."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from time import perf_counter_ns

import cv2
from demo_facial_parts import summarize, write_json
from demo_live_workspace import Fixture, memory_reader, now_ms, wait_for
from named_camera_fixture import SyntheticMedia
from PySide6 import QtMultimedia
from PySide6.QtCore import QCoreApplication, QEvent, Qt, QTimer
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from dsp_facial_studio import live_session
from dsp_facial_studio.app import create_main_window
from dsp_facial_studio.camera_devices import CameraDevice, CameraDeviceCatalogue
from dsp_facial_studio.live_workspace import CameraLifecycle
from dsp_facial_studio.qt_camera import QtCameraSource


def forbid(*_args, **_kwargs):
    raise AssertionError("Physical camera access is prohibited in this demo.")


class Catalogue(CameraDeviceCatalogue):
    def __init__(self, media):
        super().__init__()
        self.media = media

    def read(self):
        return tuple(CameraDevice(d.id(), d.description()) for d in self.media.devices)


def setup(limit, scale):
    manual = Fixture()
    manual.frames = manual.frames[:1]
    rgb = cv2.cvtColor(manual.frames[0], cv2.COLOR_BGR2RGB)
    h, w, _ = rgb.shape
    image = QImage(rgb, w, h, w * 3, QImage.Format.Format_RGB888).copy()
    media = SyntheticMedia(QtMultimedia.QVideoFrame(image), interval_ms=33)
    catalogue = Catalogue(media)
    sources = []

    def named(identity, settings):
        source = QtCameraSource(identity, settings, media=media)
        sources.append(source)
        return source

    window = create_main_window(
        live_source_factory=manual,
        live_named_source_factory=named,
        live_device_catalogue=catalogue,
    )
    window.resize(*((1280, 840) if scale == 1 else (765, 690)))
    window.show()
    live = window.live
    win_tab = window.tabs
    win_tab.setCurrentWidget(live)
    live.resolution.setCurrentIndex(int(limit == 640))
    return window, live, media, catalogue, manual, sources


def close_window(window):
    window.close()
    wait_for(lambda: not window.isVisible())
    window.deleteLater()
    QCoreApplication.sendPostedEvents(window, QEvent.Type.DeferredDelete)


def visual(output, scale):
    window, live, media, catalogue, _, _ = setup(480, scale)
    controls = live.camera_selector
    tag = int(scale * 100)
    screens = {}

    def save(label):
        QApplication.processEvents()
        image = window.grab()
        name = f"{label}-{tag}.png"
        if not image.save(str(output / name)):
            raise RuntimeError(f"Could not write {name}.")
        screens[label] = {
            "path": name,
            "pixels_wh": [image.width(), image.height()],
            "state": live.state,
            "selection": controls.names.currentText(),
            "start_enabled": live.start_button.isEnabled(),
            "effects": live.latest.applied if live.latest else (),
        }

    saved_devices = media.devices
    try:
        save("01-inactive-manual")
        controls.names.setCurrentIndex(controls.index_for(saved_devices[1].id()))
        save("02-named-selected")
        assert live.start()
        wait_for(lambda: live.latest is not None)
        save("03-named-synthetic-running")
        live.lipstick.enabled.setChecked(True)
        live.glasses.enabled.setChecked(True)
        wait_for(
            lambda: live.latest is not None and set(live.latest.applied) == {"lipstick", "glasses"}
        )
        save("04-lipstick-and-glasses")
        media.release_stop.clear()
        live.stop()
        wait_for(media.stop_requested.is_set)
        save("05-stopping")
        media.release_stop.set()
        wait_for(lambda: live.state is CameraLifecycle.INACTIVE)
        media.devices = saved_devices[:1]
        catalogue.changed.emit()
        wait_for(lambda: not live.start_button.isEnabled())
        save("06-unavailable")
        controls.names.setCurrentIndex(0)
        save("07-switched-to-manual")
        assert live.start()
        wait_for(lambda: live.latest is not None)
        save("08-manual-synthetic-running")
        live.stop()
        wait_for(lambda: live.state is CameraLifecycle.INACTIVE)
        media.devices = saved_devices
        controls.refresh_button.click()
        controls.names.setCurrentIndex(controls.index_for(saved_devices[0].id()))
        media.fail.set()
        assert live.start()
        wait_for(lambda: live.state is CameraLifecycle.FAILED and live._session is None)
        save("09-qt-capture-error")
        assert live.start()
        wait_for(lambda: live.latest is not None)
        live.snapshot_button.click()
        wait_for(lambda: window.still.export_ready and live.state is CameraLifecycle.INACTIVE)
        save("10-snapshot-still-studio")
        write_json(
            output / f"named-screens-{tag}.json",
            {"offscreen": True, "synthetic": True, "screens": screens},
        )
    finally:
        media.release_stop.set()
        close_window(window)


def benchmark(output, backend, limit, duration):
    window, live, media, _, manual, sources = setup(limit, 1)
    if backend == "qt":
        live.camera_selector.names.setCurrentIndex(
            live.camera_selector.index_for(media.devices[0].id())
        )
    live.lipstick.enabled.setChecked(True)
    live.glasses.enabled.setChecked(True)
    clock = QTimer(interval=5, timerType=Qt.TimerType.PreciseTimer)
    beats, accepted, legacy_conversion = [], [], []
    remembered = live_session.preview_rgb
    last = perf_counter_ns()

    def beat():
        nonlocal last
        beats.append(now_ms(last))
        last = perf_counter_ns()

    def on_frame(pair):
        accepted.append(live.last_acceptance_ns)

    def record_legacy(frame, bound):
        started = perf_counter_ns()
        result = remembered(frame, bound)
        legacy_conversion.append(now_ms(started))
        return result

    def stop_and_wait():
        before = perf_counter_ns()
        live.stop()
        command = now_ms(before)
        wait_for(lambda: live.state is CameraLifecycle.INACTIVE)
        return command, now_ms(before)

    mem = memory_reader()
    clock.timeout.connect(beat)
    live.frame_accepted.connect(on_frame)
    if backend == "opencv":
        live_session.preview_rgb = record_legacy
    try:
        last = start = perf_counter_ns()
        clock.start()
        assert live.start()
        wait_for(lambda: bool(accepted))
        first_ms = (accepted[0] - start) / 1e6
        wait_for(lambda: now_ms(start) >= duration * 1000)
        elapsed = now_ms(start) / 1000
        clock.stop()
        live.frame_accepted.disconnect(on_frame)
        session = live._session
        stats = session.stats()
        gui_stale = live.rejected_pairs
        inputs = media.delivered if sources else manual.sources[-1].delivered
        qt = sources[-1].delivery_stats() if sources else None
        command, retired = stop_and_wait()
        counts = {
            "input": inputs,
            "source_publication": stats.frames_captured,
            "render": stats.frames_processed,
            "session_publication": stats.frames_published,
            "gui_acceptance": len(accepted),
        }
        conversion = [n / 1e6 for n in qt.conversion_ns] if qt else legacy_conversion.copy()
        rows = []
        for _ in range(5):
            before = perf_counter_ns()
            assert live.start()
            wait_for(lambda: live.latest is not None)
            cycle_first = (live.last_acceptance_ns - before) / 1e6
            cycle_stop, cycle_retired = stop_and_wait()
            rows.append(
                {"first_ms": cycle_first, "stop_ms": cycle_stop, "retirement_ms": cycle_retired}
            )
        write_json(
            output / f"benchmark-{backend}-{limit}.json",
            {
                "synthetic": True,
                "offscreen": True,
                "backend": backend,
                "limit": limit,
                "observed_seconds": elapsed,
                "nominal_input_rate_hz": 30,
                "source_shape_hw": stats.source_shape,
                "working_shape_hw": stats.preview_shape,
                "counts": counts,
                "rates_hz": {name: count / elapsed for name, count in counts.items()},
                "conversion_ms": summarize(conversion),
                "heartbeat_ms": {**summarize(beats), "max_ms": max(beats)},
                "conversion_samples": len(conversion),
                "heartbeat_samples": len(beats),
                "pending_ingress_high_water": qt.high_water if qt else 0,
                "ingress_overwrites": qt.overwritten if qt else 0,
                "session_overwrites": stats.frame_overwrites,
                "ingress_stale": qt.stale if qt else 0,
                "render_stale": stats.stale_renders,
                "analysis_stale": stats.stale_analyses,
                "gui_stale": gui_stale,
                "fallback_frames": stats.fallback_frames,
                "fallback_fraction": stats.fallback_frames / max(stats.frames_published, 1),
                "first_ms": first_ms,
                "stop_ms": command,
                "retirement_ms": retired,
                "working_set": mem(),
                "cycles": rows,
            },
        )
    finally:
        clock.stop()
        live_session.preview_rgb = remembered
        close_window(window)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("visual", "benchmark"), required=True)
    parser.add_argument("--scale", type=float, choices=(1.0, 1.5), default=1.0)
    parser.add_argument("--size", type=int, choices=(480, 640), default=480)
    parser.add_argument("--backend", choices=("qt", "opencv"), default="qt")
    parser.add_argument("--seconds", type=float, default=6)
    args = parser.parse_args()
    if not 2 <= args.seconds <= 10:
        parser.error("Use a synthetic measurement window between 2 and 10 seconds.")
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ["QT_SCALE_FACTOR"] = str(args.scale)
    cv2.VideoCapture = QtMultimedia.QCamera = QtMultimedia.QMediaDevices = forbid
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    app = QApplication([])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "visual":
        visual(args.output_dir, args.scale)
    else:
        benchmark(args.output_dir, args.backend, args.size, args.seconds)
    app.quit()


if __name__ == "__main__":
    main()
