"""Reproduce Still Studio screenshots and local offscreen GUI latency evidence."""

from __future__ import annotations

import argparse
import json
import os
import platform
from pathlib import Path
from threading import Event
from time import perf_counter_ns

import cv2
import numpy as np
from benchmark_phase2 import THREAD_ENV, windows_memory_reader

from dsp_facial_studio.app import create_main_window
from dsp_facial_studio.still_session import StillImageSession


def forbid_camera(*args, **kwargs):
    raise RuntimeError("This offline probe never opens physical cameras.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--layout-only", action="store_true")
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("Select a new ignored output directory.")
    args.output_dir.mkdir(parents=True)
    os.environ["QT_QPA_PLATFORM"] = "offscreen"

    from PySide6.QtCore import QEventLoop, QPointF, Qt, QTimer, qVersion
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    cv2.VideoCapture = forbid_camera
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    memory = windows_memory_reader() if os.name == "nt" else lambda: None
    startup = perf_counter_ns()
    app = QApplication([])
    startup_app_ms = (perf_counter_ns() - startup) / 1e6
    heartbeat = []
    clock = QTimer(interval=8)
    clock.timeout.connect(lambda: heartbeat.append(perf_counter_ns()))
    clock.start()

    def wait_for(predicate, timeout_ms=8000):
        if predicate():
            return
        loop = QEventLoop()
        check = QTimer(interval=2)
        abort = QTimer(singleShot=True, interval=timeout_ms)

        def inspect():
            if predicate():
                loop.quit()

        check.timeout.connect(inspect)
        abort.timeout.connect(loop.quit)
        check.start()
        abort.start()
        loop.exec()
        assert predicate(), "Qt operation timed out"

    def settle(milliseconds=45):
        loop = QEventLoop()
        QTimer.singleShot(milliseconds, loop.quit)
        loop.exec()

    def ready(studio):
        wait_for(lambda: studio.export_ready or studio.status_label.text().endswith("failed"))
        if not studio.export_ready:
            raise RuntimeError(studio.detail_label.text())

    screenshots = {}

    def screenshot(window, name):
        settle()
        saved = window.grab()
        target = args.output_dir / f"{name}.png"
        if not saved.save(str(target), "PNG"):
            raise RuntimeError(f"Unable to save {target}")
        screenshots[name] = {
            "pixels_wh": [saved.width(), saved.height()],
            "logical_wh": [window.width(), window.height()],
            "device_pixel_ratio": saved.devicePixelRatio(),
            "comparison_logical_wh": [window.still.compare.width(), window.still.compare.height()],
            "file": target.name,
        }

    baseline_memory = memory()
    window = create_main_window()
    window.resize(1280, 720)
    window.show()
    settle(0)
    startup_window_ms = (perf_counter_ns() - startup) / 1e6
    studio = window.still
    samples = {"load": [], "first_effect": [], "cached_change": []}

    def record(group):
        ready(studio)
        samples[group].append(
            {
                "gui_request_to_accepted_ms": studio.request_to_result_ms,
                "stages_ms": dict(studio.latest.timings_ms),
                "geometry_calls": studio.latest.calls.geometry,
                "segmentation_calls": studio.latest.calls.segmentation,
                "cache_hits": studio.latest.cache_hits,
            }
        )

    screenshot(window, "01-startup-empty")
    studio.load_sample()
    record("load")
    screenshot(window, "02-still-default")
    controls = studio.controls
    controls.lipstick.selection.setCurrentIndex(3)
    controls.lipstick.enabled.setChecked(True)
    controls.eyeshadow.enabled.setChecked(True)
    controls.blush.enabled.setChecked(True)
    record("first_effect")
    screenshot(window, "03-makeup")
    studio.categories.setCurrentRow(2)
    controls.hair.selection.setCurrentIndex(1)
    controls.hair.enabled.setChecked(True)
    ready(studio)
    screenshot(window, "04-hair-tint")
    studio.categories.setCurrentRow(1)
    controls.skin.mode.setCurrentIndex(2)
    controls.skin.tone.slider.setValue(10)
    ready(studio)
    screenshot(window, "05-skin-texture")
    controls.expression.mode.setCurrentIndex(1)
    controls.expression.amount.slider.setValue(29)
    controls.expression.brow.slider.setValue(28)
    studio.categories.setCurrentRow(3)
    ready(studio)
    screenshot(window, "06-expression")
    controls.shape.eyes.slider.setValue(24)
    controls.shape.slim.slider.setValue(13)
    studio.categories.setCurrentRow(4)
    ready(studio)
    screenshot(window, "07-face-shape")
    controls.glasses.selection.setCurrentIndex(1)
    controls.glasses.enabled.setChecked(True)
    studio.categories.setCurrentRow(5)
    ready(studio)
    screenshot(window, "08-glasses")
    window.resize(1920, 1080)
    screenshot(window, "09-complete-recipe-desktop")
    reference = studio.latest
    studio.categories.setCurrentRow(studio.pages.count() - 1)
    studio.geometry.provider.setCurrentIndex(studio.geometry.provider.findData("manual"))
    x, y, w, h = reference.box
    studio.geometry.pick_box.setChecked(True)
    point = studio.compare.image_to_widget(0, QPointF(x, y)).toPoint()
    QTest.mouseClick(studio.compare, Qt.MouseButton.LeftButton, pos=point)
    screenshot(window, "10a-manual-first-corner")
    point = studio.compare.image_to_widget(0, QPointF(x + w, y + h)).toPoint()
    QTest.mouseClick(studio.compare, Qt.MouseButton.LeftButton, pos=point)
    studio.geometry.box.setText(",".join(map(str, reference.box)))
    anchor_lookup = {name: xy for name, xy, _ in reference.landmarks}
    for name in ("left_eye_center", "right_eye_center"):
        studio.geometry.anchor.setCurrentIndex(studio.geometry.anchor.findData(name))
        studio.geometry.point.setText(",".join(map(str, anchor_lookup[name])))
    studio.apply_geometry()
    ready(studio)
    screenshot(window, "10-manual-geometry")
    studio.categories.setCurrentRow(0)
    studio.geometry.overlay.setChecked(False)
    studio.compare.zoom_at(0, studio.compare.pane(0).center(), 2)
    studio.compare.pan_by(QPointF(-24, 32))
    screenshot(window, "11-linked-zoom-pan")
    window.resize(1000, 620)
    studio.fit_button.click()
    screenshot(window, "12-small-window")
    window.showMaximized()
    screenshot(window, "13-offscreen-maximized")
    window.showNormal()
    window.resize(1280, 720)
    window.tabs.setCurrentIndex(2)
    wait_for(lambda: window.metrics_label.text().startswith("Mode: "))
    screenshot(window, "14-dsp-laboratory")
    window.tabs.setCurrentIndex(3)
    wait_for(lambda: window._last_inspection is not None)
    screenshot(window, "15-geometry-inspector")
    window.tabs.setCurrentIndex(1)
    screenshot(window, "16-live-placeholder")
    window.tabs.setCurrentIndex(0)
    studio.load_path(args.output_dir / "not-present.png")
    wait_for(lambda: studio.status_label.text() == "Loading failed")
    screenshot(window, "17-loading-error")

    if not args.layout_only:
        for _ in range(11):
            studio.load_sample()
            record("load")
            controls.lipstick.enabled.setChecked(True)
            controls.eyeshadow.enabled.setChecked(True)
            controls.blush.enabled.setChecked(True)
            record("first_effect")
        # Change glasses after a combined source has cached geometry and prior effect stages.
        controls.glasses.enabled.setChecked(True)
        ready(studio)
        for value in range(50, 82):
            controls.glasses.amount.slider.setValue(value)
            record("cached_change")

    working_memory = memory()
    close_start = perf_counter_ns()
    window.close()
    wait_for(lambda: not window.isVisible())
    close_ms = (perf_counter_ns() - close_start) / 1e6
    stopped_memory = memory()

    gate, release = Event(), Event()

    class ControlledSession(StillImageSession):
        def render(self, recipe, **kwargs):
            if recipe.lipstick and not gate.is_set():
                gate.set()
                if not release.wait(6):
                    raise RuntimeError("Benchmark render gate was not released")
            return super().render(recipe, **kwargs)

    pressure = create_main_window(
        still_session_factory=lambda: ControlledSession(max_dimension=800),
    )
    pressure.show()
    worker_studio = pressure.still
    worker_studio.load_sample()
    ready(worker_studio)
    worker_studio.controls.lipstick.enabled.setChecked(True)
    wait_for(gate.is_set)
    try:
        for strength in range(18, 81):
            worker_studio.controls.lipstick.amount.slider.setValue(strength)
        worker_studio.load_sample()
        assert worker_studio.dispatcher.pending_count == 1
        heartbeat_start = len(heartbeat)
        settle(80)
        gate_heartbeats = len(heartbeat) - heartbeat_start
    finally:
        release.set()
    ready(worker_studio)
    stress = {
        "replaced": worker_studio.dispatcher.replaced,
        "peak_pending": worker_studio.dispatcher.peak_pending,
        "stale_results_rejected": worker_studio.stale_results,
        "heartbeat_ticks_during_80ms_gate": gate_heartbeats,
    }
    release.clear()
    gate.clear()
    worker_studio.controls.lipstick.enabled.setChecked(True)
    wait_for(gate.is_set)
    start = perf_counter_ns()
    try:
        immediate = pressure.close()
        close_return_ms = (perf_counter_ns() - start) / 1e6
        settle(80)
        assert pressure.isVisible() and not immediate
    finally:
        release.set()
    wait_for(lambda: not pressure.isVisible())
    stress["inflight_close_return_ms"] = close_return_ms
    stress["inflight_close_total_ms_including_80ms_gate"] = (perf_counter_ns() - start) / 1e6

    def summary(values):
        if not values:
            return {"samples": 0}
        return {
            "samples": len(values),
            "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95)),
            "maximum": float(np.max(values)),
        }

    summaries = {}
    for name, rows in samples.items():
        stage_names = {key for row in rows for key in row["stages_ms"]}
        summaries[name] = {
            "gui_ms": summary([x["gui_request_to_accepted_ms"] for x in rows]),
            "worker_stages_ms": {
                stage: summary([x["stages_ms"][stage] for x in rows if stage in x["stages_ms"]])
                for stage in sorted(stage_names)
            },
        }
    intervals = np.diff(np.asarray(heartbeat, dtype=np.int64)) / 1e6
    report = {
        "qt_version": qVersion(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "opencv_threads": cv2.getNumThreads(),
        "thread_environment": {name: os.environ.get(name) for name in THREAD_ENV},
        "qt_platform": app.platformName(),
        "qt_scale_factor": os.environ.get("QT_SCALE_FACTOR", "1"),
        "camera_activated": False,
        "screenshots": screenshots,
        "startup_ms": {"qt_app": startup_app_ms, "through_first_event_turn": startup_window_ms},
        "summaries": summaries,
        "samples": samples,
        "heartbeat_ms": summary(intervals.tolist()),
        "heartbeat_intervals_ms": intervals.tolist(),
        "memory": {
            "before_window": baseline_memory,
            "active": working_memory,
            "after_first_close": stopped_memory,
        },
        "idle_close_ms": close_ms,
        "controlled_pressure": stress,
    }
    (args.output_dir / "gui-metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(
        f"Saved {len(screenshots)} offscreen screenshots and raw measurements in {args.output_dir}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
