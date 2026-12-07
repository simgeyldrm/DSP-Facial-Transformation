"""Offline Phase 4C screenshots and paced synthetic-source lifecycle measurements."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from threading import Event
from time import perf_counter_ns

import cv2
import numpy as np
from benchmark_phase2 import THREAD_ENV, windows_memory_reader
from demo_facial_parts import summarize, write_json

from dsp_facial_studio.app import create_main_window, default_sample_path
from dsp_facial_studio.camera import CameraError, SourceProperties
from dsp_facial_studio.live_session import LiveState
from dsp_facial_studio.live_workspace import CameraLifecycle
from dsp_facial_studio.still_session import StillImageSession


def now_ms(start_ns):
    return (perf_counter_ns() - start_ns) / 1e6


class Fixture:
    """Shared fixture switches; each start creates a new single-owner source."""

    def __init__(self, limit=None):
        bgr = cv2.imread(str(default_sample_path()))
        if bgr is None:
            raise RuntimeError("Bundled fixture could not be decoded.")
        h, w = bgr.shape[:2]
        image = cv2.resize(bgr, (round(w * 800 / h), 800), interpolation=cv2.INTER_AREA)
        h, w = image.shape[:2]
        self.frames = []
        for i in range(16):
            phase = 2 * np.pi * i / 16
            matrix = cv2.getRotationMatrix2D((w / 2, h / 2), 0.6 * np.sin(phase), 1.0)
            matrix[:, 2] += (2.2 * np.sin(phase), 1.6 * np.cos(phase))
            self.frames.append(cv2.warpAffine(image, matrix, (w, h), borderMode=cv2.BORDER_REFLECT))
        self.blank = np.full_like(image, 224)
        self.mode = "portrait"
        self.limit = limit
        self.sources = []

    def __call__(self, settings):
        source = PacedSource(self)
        self.sources.append(source)
        return source


class PacedSource:
    def __init__(self, fixture):
        self.fixture = fixture
        self.delivered = 0
        self.due_ns = 0
        self.reading = Event()
        self.release = Event()
        self.closed = Event()

    def open(self):
        self.due_ns = perf_counter_ns()
        h, w = self.fixture.blank.shape[:2]
        return SourceProperties(w, h, 30, "paced synthetic fixture")

    def read(self, cancelled):
        mode = self.fixture.mode
        if mode == "blocked":
            self.reading.set()
            if not self.release.wait(15):
                raise CameraError("Synthetic blocked read did not resume.")
        if cancelled.is_set():
            return None
        if mode == "failure":
            raise CameraError("Synthetic fixture stopped delivering frames.")
        if self.fixture.limit is not None and self.delivered >= self.fixture.limit:
            cancelled.wait()
            return None
        due = max(self.due_ns, perf_counter_ns())
        if cancelled.wait(max(0, (due - perf_counter_ns()) / 1e9)):
            return None
        self.due_ns = due + 33_333_333
        frames = self.fixture.frames
        image = self.fixture.blank if mode == "blank" else frames[self.delivered % len(frames)]
        self.delivered += 1
        return image

    def close(self):
        self.closed.set()


def wait_for(predicate, timeout_ms=12000):
    from PySide6.QtCore import QEventLoop, QTimer

    if predicate():
        return
    loop = QEventLoop()
    poll = QTimer(interval=5)
    timeout = QTimer(singleShot=True, interval=timeout_ms)
    poll.timeout.connect(lambda: loop.quit() if predicate() else None)
    timeout.timeout.connect(loop.quit)
    poll.start()
    timeout.start()
    loop.exec()
    if not predicate():
        raise RuntimeError("Timed out waiting for the expected Live Try-On state.")


def memory_reader():
    return windows_memory_reader() if os.name == "nt" else lambda: None


def visual(output, scale, app):
    fixture = Fixture()
    window = create_main_window(live_source_factory=fixture)
    window.resize(*((738, 690) if scale > 1 else (1280, 840)))
    live = window.live
    records = {}

    def capture(label):
        app.processEvents()
        name = f"{label}-{int(scale * 100)}.png"
        if not window.grab().save(str(output / name), "PNG"):
            raise RuntimeError(f"Could not save {name}.")
        pair = live.latest
        records[label] = {
            "screenshot": name,
            "lifecycle": live.state,
            "sequence": pair.sequence if pair else None,
            "revision": pair.revision if pair else None,
            "frame_state": pair.state if pair else None,
            "applied": pair.applied if pair else (),
        }

    def applied(*effects):
        wait_for(lambda: live.latest is not None and live.latest.applied == effects)

    window.show()
    window.tabs.setCurrentWidget(live)
    try:
        capture("inactive")
        start = perf_counter_ns()
        live.start_button.click()
        applied()
        first_ms = now_ms(start)
        capture("active-original")
        live.lipstick.enabled.setChecked(True)
        applied("lipstick")
        capture("lipstick")
        live.lipstick.enabled.setChecked(False)
        live.glasses.enabled.setChecked(True)
        applied("glasses")
        capture("glasses")
        live.lipstick.enabled.setChecked(True)
        applied("lipstick", "glasses")
        capture("combined")
        previous = live.latest.revision
        live.lipstick.amount.slider.setValue(54)
        applied("lipstick", "glasses")
        assert live.latest.revision > previous
        capture("configuration-change")
        fixture.mode = "blank"
        wait_for(lambda: live.latest is not None and live.latest.state == LiveState.NO_FACE)
        assert live.latest.rgb is live.latest.original_rgb
        capture("no-face-fallback")
        refresh_count = live.stats.analysis_completed
        fixture.mode = "portrait"
        applied("lipstick", "glasses")
        assert live.stats.analysis_completed > refresh_count
        capture("geometry-refresh")
        failure = perf_counter_ns()
        fixture.mode = "failure"
        wait_for(lambda: live.state is CameraLifecycle.FAILED and live.start_button.isEnabled())
        failure_ms = now_ms(failure)
        capture("failure")
        fixture.mode = "portrait"
        restart = perf_counter_ns()
        live.start_button.click()
        applied("lipstick", "glasses")
        restart_ms = now_ms(restart)
        source = fixture.sources[-1]
        fixture.mode = "blocked"
        wait_for(source.reading.is_set)
        start_stop = perf_counter_ns()
        live.stop_button.click()
        stop_command_ms = now_ms(start_stop)
        assert live.state is CameraLifecycle.STOPPING and not source.closed.is_set()
        capture("stopping")
        release = perf_counter_ns()
        source.release.set()
        wait_for(lambda: source.closed.is_set() and live.state is CameraLifecycle.INACTIVE)
        released_ms = now_ms(release)
        fixture.mode = "portrait"
        live.start_button.click()
        applied("lipstick", "glasses")
        source = fixture.sources[-1]
        fixture.mode = "blocked"
        wait_for(source.reading.is_set)
        start_capture = perf_counter_ns()
        live.snapshot_button.click()
        wait_for(lambda: window.still.export_ready)
        handoff_ms = now_ms(start_capture)
        assert window.tabs.currentWidget() is window.still and not source.closed.is_set()
        capture("snapshot-still")
        source.release.set()
        wait_for(source.closed.is_set)
    finally:
        for source in fixture.sources:
            source.release.set()
        window.close()
        wait_for(lambda: not window.isVisible())
    write_json(
        output / f"visual-{int(scale * 100)}.json",
        {
            "offscreen": True,
            "synthetic": True,
            "qt_scale": scale,
            "screens": records,
            "first_pair_ms": first_ms,
            "failure_report_and_retirement_ms": failure_ms,
            "user_restart_to_first_combined_pair_ms": restart_ms,
            "blocked_stop_command_ms": stop_command_ms,
            "read_release_to_gui_retirement_ms": released_ms,
            "snapshot_to_accepted_still_while_read_blocked_ms": handoff_ms,
        },
    )


def sustained(output, limit, frames, cycles):
    from PySide6.QtCore import QTimer

    memory = memory_reader()
    baseline = memory()
    fixture = Fixture(frames)
    win = create_main_window(
        live_source_factory=fixture,
        still_session_factory=lambda: StillImageSession(max_dimension=limit),
    )
    win.resize(1280, 840)
    win.show()
    live = win.live
    live.resolution.setCurrentIndex(0 if limit == 480 else 1)
    win.tabs.setCurrentWidget(live)
    live.lipstick.enabled.setChecked(True)
    live.glasses.enabled.setChecked(True)
    gap_timer = QTimer(interval=5)
    heartbeats, rows, lifecycle = [], [], []
    last = perf_counter_ns()

    def beat():
        nonlocal last
        heartbeats.append(now_ms(last))
        last = perf_counter_ns()

    def accepted(pair):
        rows.append(
            {
                "sequence": pair.sequence,
                "processed_ms": pair.processing_ms,
                "read_to_publication_ms": pair.frame_age_ms,
                "publication_to_acceptance_ms": (live.last_acceptance_ns - pair.published_ns) / 1e6,
                "frame_state": pair.state,
                "applied": pair.applied,
            }
        )

    gap_timer.timeout.connect(beat)
    live.frame_accepted.connect(accepted)
    try:
        last = start = perf_counter_ns()
        gap_timer.start()
        live.start_button.click()
        wait_for(
            lambda: live.stats is not None and live.stats.frames_captured >= frames,
            timeout_ms=round(frames * 1500 / 30 + 8000),
        )
        wait_for(lambda: live.latest is not None and live.latest.sequence == frames)
        elapsed = now_ms(start) / 1000
        gap_timer.stop()
        live.frame_accepted.disconnect(accepted)
        stats = live._session.stats()
        accepted_count = live.accepted_count
        invalidated_pairs, rejected_pairs = live.invalidated_pairs, live.rejected_pairs
        active = memory()
        end = perf_counter_ns()
        live.stop()
        stop_call_ms = now_ms(end)
        wait_for(lambda: live.state is CameraLifecycle.INACTIVE)
        stop_retirement_ms = now_ms(end)
        before_cycles = memory()
        fixture.limit = None
        for _ in range(cycles):
            start_cycle = perf_counter_ns()
            live.start_button.click()
            wait_for(lambda: live.latest is not None)
            first = now_ms(start_cycle)
            source = fixture.sources[-1]
            stop = perf_counter_ns()
            live.stop()
            stop_call = now_ms(stop)
            wait_for(
                lambda source=source: (
                    source.closed.is_set() and live.state is CameraLifecycle.INACTIVE
                )
            )
            lifecycle.append(
                {
                    "start_to_first_pair_ms": first,
                    "stop_command_ms": stop_call,
                    "stop_to_retired_ms": now_ms(stop),
                    "memory": memory(),
                }
            )
        after_cycles = memory()
        live.start_button.click()
        wait_for(lambda: live.latest is not None and bool(live.latest.applied))
        start_capture = perf_counter_ns()
        live.snapshot_button.click()
        wait_for(lambda: win.still.export_ready)
        handoff_ms = now_ms(start_capture)
        wait_for(lambda: live.state is CameraLifecycle.INACTIVE)
    finally:
        gap_timer.stop()
        close = perf_counter_ns()
        win.close()
        wait_for(lambda: not win.isVisible())
    close_ms = now_ms(close)
    counts = {
        "capture": stats.frames_captured,
        "analysis": stats.analysis_completed,
        "render": stats.frames_processed,
        "publication": stats.frames_published,
        "gui_acceptance": accepted_count,
    }
    write_json(
        output / f"performance-{limit}.json",
        {
            "synthetic": True,
            "offscreen": True,
            "nominal_fps": 30,
            "duration_s": elapsed,
            "working_shape_hw": stats.preview_shape,
            "acquired_shape_hw": stats.source_shape,
            "thread_environment": {name: os.environ.get(name) for name in THREAD_ENV},
            "opencv_threads": cv2.getNumThreads(),
            "python": sys.version.split()[0],
            "counts": counts,
            "rates_per_s": {key: n / elapsed for key, n in counts.items()},
            "capture_overwrites": stats.frame_overwrites,
            "stale_renders": stats.stale_renders,
            "stale_analyses": stats.stale_analyses,
            "gui_invalidations": invalidated_pairs,
            "gui_rejections": rejected_pairs,
            "refresh_starts": stats.analysis_started,
            "temporal_reuse": stats.accepted_reuse,
            "fallback_frames": stats.fallback_frames,
            "temporal_reuse_ratio": stats.accepted_reuse / stats.frames_published,
            "fallback_ratio": stats.fallback_frames / stats.frames_published,
            "peak_pending_capture": int(stats.frames_captured > 0),
            "peak_pending_result": int(stats.frames_published > 0),
            "peak_gui_delivery_queue": 0,
            "latency": {
                key: summarize([row[key] for row in rows])
                for key in (
                    "processed_ms",
                    "read_to_publication_ms",
                    "publication_to_acceptance_ms",
                )
            },
            "heartbeat": summarize(heartbeats),
            "max_heartbeat_gap_ms": max(heartbeats),
            "snapshot_to_accepted_still_ms": handoff_ms,
            "close_to_window_hidden_ms": close_ms,
            "sustained_stop_command_ms": stop_call_ms,
            "sustained_stop_retired_ms": stop_retirement_ms,
            "memory_baseline": baseline,
            "memory_active": active,
            "memory_before_cycles": before_cycles,
            "memory_after_cycles": after_cycles,
            "memory_after_close": memory(),
            "cycles": lifecycle,
            "rows": rows,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("visual", "performance"), required=True)
    parser.add_argument("--size", type=int, choices=(480, 640), default=480)
    parser.add_argument("--scale", type=float, choices=(1.0, 1.5), default=1.0)
    parser.add_argument("--frames", type=int, default=450)
    parser.add_argument("--cycles", type=int, default=10)
    args = parser.parse_args()
    if args.frames < 300 or args.cycles < 5:
        parser.error("Use at least 300 sustained frames and five start-stop cycles.")
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ["QT_SCALE_FACTOR"] = str(args.scale)
    from PySide6.QtWidgets import QApplication

    def forbid(*args, **kwargs):
        raise RuntimeError("Physical camera access is forbidden in this demo.")

    cv2.VideoCapture = forbid
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    app = QApplication([])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "visual":
        visual(args.output_dir, args.scale, app)
    else:
        sustained(args.output_dir, args.size, args.frames, args.cycles)


if __name__ == "__main__":
    main()
