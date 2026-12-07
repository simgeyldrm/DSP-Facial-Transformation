"""Reproduce the Phase 4D headless measurements and offline Qt evidence."""

from __future__ import annotations

import argparse
import os
import platform
from functools import partial
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import cv2
import numpy as np
from benchmark_phase2 import THREAD_ENV
from demo_facial_parts import summarize, write_json
from demo_live_workspace import memory_reader, wait_for
from demo_still import recipes

from dsp_facial_studio import app as desktop
from dsp_facial_studio.core.spectral import comparable_log_spectra, compute_fft2, reconstruct_ifft2
from dsp_facial_studio.scientific_lab import (
    compare_snapshot,
    evaluate_filter,
    filter_diagnostics,
    lab_manifest,
)
from dsp_facial_studio.still_session import StillImageSession


def elapsed(start):
    return (perf_counter_ns() - start) / 1e6


def numerical(output):
    h, w, tone = 48, 80, 9
    signal = np.broadcast_to(0.5 + 0.2 * np.cos(2 * np.pi * tone * np.arange(w) / w), (h, w))
    image = np.repeat(signal[..., None], 3, axis=2).astype(np.float32)
    transform = compute_fft2(image)
    ac = np.abs(transform)
    ac[h // 2, w // 2] = 0
    restored, imag = reconstruct_ifft2(transform)
    tone_result = filter_diagnostics(
        evaluate_filter(
            image, transform, mode="gaussian", sigma=0, boost_gain=0, cutoff_ratio=0.15
        ),
        "file",
        "Deterministic sinusoid",
    )
    impulse = np.zeros((65, 65, 3), np.float32)
    impulse[32, 32] = 1
    response_errors = {}
    for mode in ("gaussian", "high_pass", "high_boost"):
        result = filter_diagnostics(
            evaluate_filter(
                impulse,
                compute_fft2(impulse),
                mode=mode,
                sigma=1.35,
                boost_gain=1.25,
                cutoff_ratio=0.15,
                clip_boost=False,
            ),
            "file",
            "Centered impulse",
        )
        x = np.arange(65) - 32
        direct = np.exp(-2j * np.pi * result.response.cycles_per_pixel[:, None] * x)
        measured = direct @ result.processed[..., 0].sum(axis=0, dtype=np.float64)
        response_errors[mode] = float(np.max(np.abs(measured - result.response.actual)))
    write_json(
        output / "analytical-fixtures.json",
        {
            "sinusoid": lab_manifest(tone_result),
            "strongest_non_dc_bins_yx": np.argwhere(ac > 0.99 * ac.max()).tolist(),
            "expected_frequency_cycles_per_pixel": tone / w,
            "inverse_max_real_error": float(np.max(np.abs(restored - signal))),
            "inverse_max_imaginary": imag,
            "direct_spatial_impulse_max_error": response_errors,
        },
    )


def cpu(output, limit, iterations, memory):
    with StillImageSession(max_dimension=limit) as session:
        session.load(desktop.default_sample_path())
        rendered = session.render(recipes()["complete"])
        snapshot = session.scientific_snapshot(rendered, source_id=1, revision=1, name="sample.jpg")
    image = snapshot.original
    a = compute_fft2(image)
    b = compute_fft2(rendered.image)
    stages = {
        "input_fft": [],
        "shared_log_magnitude": [],
        "gaussian_filter": [],
        "processed_fft_shared_log_band_energy": [],
        "full_paired_comparison": [],
    }
    for index in range(iterations + 5):
        start = perf_counter_ns()
        computed = compute_fft2(image)
        fft_ms = elapsed(start)
        start = perf_counter_ns()
        comparable_log_spectra(computed, b)
        log_ms = elapsed(start)
        filtered = evaluate_filter(
            image, a, mode="gaussian", sigma=2, boost_gain=1, cutoff_ratio=0.15
        )
        start = perf_counter_ns()
        compare_snapshot(snapshot)
        comparison_ms = elapsed(start)
        if index >= 5:
            samples = (fft_ms, log_ms, filtered.filter_ms, filtered.spectrum_ms, comparison_ms)
            for rows, sample in zip(stages.values(), samples, strict=True):
                rows.append(sample)
    write_json(
        output / f"cpu-{limit}.json",
        {
            "shape_hw": list(image.shape[:2]),
            "warmup_iterations": 5,
            "stages": {name: summarize(rows) for name, rows in stages.items()},
            "process_memory_bytes": memory(),
            "threads": thread_config(),
        },
    )


def gui(output, limit, iterations, scale, app, memory):
    from PySide6.QtCore import Qt, QTimer

    def forbidden(*_args, **_kwargs):
        raise AssertionError("This offline demo must not access camera devices.")

    with (
        patch.object(cv2, "VideoCapture", forbidden),
        patch.object(
            desktop,
            "VerticalSliceEngine",
            partial(desktop.VerticalSliceEngine, max_dimension=limit),
        ),
    ):
        window = desktop.create_main_window(
            still_session_factory=lambda: StillImageSession(max_dimension=limit),
            initial_still_path=desktop.default_sample_path(),
            live_source_factory=forbidden,
        )
    window.resize(*((738, 690) if scale > 1 else (1280, 840)))
    studio = window.still
    plots = window.lab_plots
    shots = {}

    def capture(name, tab=None):
        if tab is not None:
            plots.setCurrentIndex(tab)
        app.processEvents()
        target = output / f"{name}-{round(scale * 100)}.png"
        screenshot = window.grab()
        if not screenshot.save(str(target), "PNG"):
            raise OSError(f"Could not save {target}.")
        shots[name] = {
            "path": target.as_posix(),
            "pixels_wh": [screenshot.width(), screenshot.height()],
            "device_pixel_ratio": screenshot.devicePixelRatio(),
        }

    def accepted(mode=None):
        wait_for(
            lambda: (
                window.lab_result is not None and (mode is None or window.lab_result.mode == mode)
            )
        )

    def use(mode):
        window.lab_source.setCurrentIndex(window.lab_source.findData(mode))
        window.lab_use_btn.click()
        accepted(mode)

    gaps = []
    last = perf_counter_ns()

    def heartbeat():
        nonlocal last
        now = perf_counter_ns()
        gaps.append((now - last) / 1e6)
        last = now

    timer = QTimer()
    timer.setTimerType(Qt.TimerType.PreciseTimer)
    timer.setInterval(5)
    timer.timeout.connect(heartbeat)
    try:
        window.show()
        wait_for(lambda: studio.export_ready)
        initial = {
            "lab_requests_before_activation": window._dsp_request_id,
            "lab_active_threads_before_activation": window._dsp_lane.pool.activeThreadCount(),
            "inspector_requests_before_activation": window._inspect_request_id,
            "before_activation_bytes": memory(),
        }
        assert not any(list(initial.values())[:3])
        last = perf_counter_ns()
        timer.start()
        window.tabs.setCurrentWidget(window._dsp_tab)
        accepted("file")
        timer.stop()
        first = window.lab_request_ms
        cold_gaps = gaps.copy()

        visual = limit == 800
        if visual:
            capture("01-local-gaussian", 0)
            window.mode_combo.setCurrentIndex(window.mode_combo.findData("high_pass"))
            accepted("file")
            capture("02-signed-high-pass-phase", 1)
            window.mode_combo.setCurrentIndex(window.mode_combo.findData("high_boost"))
            window.lab_clip.setChecked(False)
            accepted("file")
            capture("03-high-boost-unclipped", 0)
            capture("04-radial-discrete-response", 2)
            use("pair")
            assert window.lab_result.snapshot.geometry is None
            capture("05-identity-unavailable-geometry", 3)
            window.lab_inspect_btn.click()
            wait_for(
                lambda: window._last_inspection is not None and not window._inspector_lane.busy
            )
            capture("06-unavailable-inspector")

        window.tabs.setCurrentWidget(studio)
        for control in (studio.controls.lipstick, studio.controls.hair, studio.controls.glasses):
            control.enabled.setChecked(True)
            control.amount.slider.setValue(65)
        studio.controls.expression.mode.setCurrentIndex(1)
        wait_for(lambda: studio.export_ready)
        window.tabs.setCurrentWidget(window._dsp_tab)
        if visual:
            use("original")
            capture("07-still-original", 0)
            use("processed")
            capture("08-still-processed", 0)
        use("pair")
        if visual:
            capture("09-mixed-common-spectra", 0)
            capture("10-mixed-fr15-difference-support", 3)
            if scale == 1:
                assert window.export_scientific_evidence(output / "mixed-800.zip")
                wait_for(lambda: window.lab_export_btn.isEnabled())
                assert (output / "mixed-800.zip").is_file()
            window.lab_inspect_btn.click()
            wait_for(
                lambda: window._last_inspection is not None and not window._inspector_lane.busy
            )
            window.legacy_cb.setChecked(True)
            window.mask_combo.setCurrentIndex(window.mask_combo.findData("hair"))
            capture("11-source-hair-legacy-points")
            window.mask_combo.setCurrentIndex(window.mask_combo.findData("combined"))
            capture("12-source-combined-protection")
            window.tabs.setCurrentWidget(studio)
            studio.controls.lipstick.amount.slider.setValue(56)
            wait_for(lambda: studio.export_ready)
            window.tabs.setCurrentWidget(window._dsp_tab)
            assert "Earlier revision" in window.lab_provenance.text()
            assert not window.lab_export_btn.isEnabled()
            capture("13-pinned-earlier-revision", 3)

        if iterations:
            use("file")
            window.mode_combo.setCurrentIndex(window.mode_combo.findData("gaussian"))
            accepted("file")
            plots.setCurrentIndex(0)
            gaps.clear()
            last = perf_counter_ns()
            timer.start()
            for value in (4, 6, 8, 10):
                window.sigma_slider.setValue(value)
            accepted("file")
            assert window.lab_result.filtering.sigma == 2.5
            filter_ms, pair_ms, handoff_ms = [], [], []
            for index in range(iterations + 3):
                window.sigma_slider.setValue(8 if index % 2 == 0 else 9)
                accepted("file")
                if index >= 3:
                    filter_ms.append(window.lab_request_ms)
            for index in range(iterations + 3):
                use("pair")
                if index >= 3:
                    pair_ms.append(window.lab_request_ms)
                    handoff_ms.append(window.lab_handoff_ms)
            repeating_bytes = memory()
            for _ in range(12):
                window.tabs.setCurrentWidget(studio)
                app.processEvents()
                window.tabs.setCurrentWidget(window._dsp_tab)
                app.processEvents()
            timer.stop()
            write_json(
                output / f"gui-{limit}.json",
                {
                    "shape_hw": list(window.lab_result.original.shape[:2]),
                    "warmup_iterations": 3,
                    "initial": initial,
                    "first_local_request_ms": first,
                    "cold_heartbeat": summarize(cold_gaps),
                    "warm_heartbeat": summarize(gaps),
                    "stages": {
                        "local_filter_request_to_accept": summarize(filter_ms),
                        "pair_science_request_to_accept": summarize(pair_ms),
                        "explicit_still_handoff_to_accept": summarize(handoff_ms),
                    },
                    "transitions": 24,
                    "before_transitions_bytes": repeating_bytes,
                    "after_transitions_bytes": memory(),
                    "maximum_waiting_science_requests": window._dsp_lane.peak_pending,
                    "threads": thread_config(),
                },
            )
        if shots:
            write_json(output / f"screens-{round(scale * 100)}.json", shots)
    finally:
        timer.stop()
        window.close()
        wait_for(lambda: not window.isVisible())


def thread_config():
    return {
        "python": platform.python_version(),
        "os": platform.platform(),
        "opencv_threads": cv2.getNumThreads(),
        "thread_environment": {name: os.environ.get(name) for name in THREAD_ENV},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("numerical", "cpu", "gui"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, choices=(800, 1200), default=800)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--scale", type=float, choices=(1.0, 1.5), default=1.0)
    args = parser.parse_args()
    if args.iterations < 0 or (args.mode == "cpu" and args.iterations == 0):
        parser.error("CPU mode requires positive iterations. GUI mode allows zero for screenshots.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    memory = memory_reader()
    if args.mode == "numerical":
        numerical(args.output_dir)
    elif args.mode == "cpu":
        cpu(args.output_dir, args.limit, args.iterations, memory)
    else:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        os.environ["QT_SCALE_FACTOR"] = str(args.scale)
        from PySide6.QtWidgets import QApplication

        gui(args.output_dir, args.limit, args.iterations, args.scale, QApplication([]), memory)


if __name__ == "__main__":
    main()
