"""Reproduce FR15 cases, CPU timing, and offscreen Still Studio evidence locally."""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np
from benchmark_phase2 import windows_memory_reader
from demo_advanced_age import THREADS, aging, analysis, as_rgb, rejuvenation
from demo_facial_parts import summarize, write_json, write_png

from dsp_facial_studio.app import create_main_window, default_sample_path
from dsp_facial_studio.effects.advanced_age import AdvancedAgeParams
from dsp_facial_studio.effects.age import SkinEffect, SkinTextureParams
from dsp_facial_studio.effects.composition import EffectComposer, EffectRecipe, TintPresetRef
from dsp_facial_studio.effects.expressions import GeometricEffect, GeometryParams
from dsp_facial_studio.effects.glasses import GlassesSettings
from dsp_facial_studio.effects.metrics import (
    analyze_still,
    face_correlation,
    face_region,
    face_ssim,
    gray_crop,
    measure_quality,
    measurement_payload,
    mse_psnr,
    pixel_changes,
)
from dsp_facial_studio.still_session import StillImageSession


def recipes():
    lipstick = TintPresetRef("lipstick.burgundy", 0.75)
    eyeshadow = TintPresetRef("eyeshadow.bronze", 0.65)
    blush = TintPresetRef("blush.rose", 0.55)
    tint = TintPresetRef("hair.auburn", 0.7)
    glasses = GlassesSettings("glasses.black-frame")
    smile = (GeometryParams(GeometricEffect.SMILE, 0.75),)
    return {
        "identity": EffectRecipe(),
        "lipstick-low": EffectRecipe(lipstick=replace(lipstick, intensity=0.30)),
        "lipstick": EffectRecipe(lipstick=lipstick),
        "eyeshadow": EffectRecipe(eyeshadow=eyeshadow),
        "blush": EffectRecipe(blush=blush),
        "hair-tint": EffectRecipe(hair_tint=tint),
        "hair-gray": EffectRecipe(age=AdvancedAgeParams(SkinEffect.AGING, hair_gray=0.7)),
        "skin-texture": EffectRecipe(skin=SkinTextureParams(SkinEffect.AGING, 0.65)),
        "wrinkles": EffectRecipe(age=AdvancedAgeParams(SkinEffect.AGING, wrinkles=0.75)),
        "expression": EffectRecipe(geometry=smile),
        "eye-size": EffectRecipe(geometry=(GeometryParams(GeometricEffect.EYE_ENLARGE, 0.7),)),
        "face-slim": EffectRecipe(geometry=(GeometryParams(GeometricEffect.FACE_SLIM, 0.7),)),
        "age-shape": EffectRecipe(age=AdvancedAgeParams(SkinEffect.AGING, geometry=0.7)),
        "glasses": EffectRecipe(glasses=glasses),
        "aging": aging(),
        "rejuvenation": rejuvenation(),
        "mixed": replace(
            aging(),
            lipstick=lipstick,
            eyeshadow=eyeshadow,
            blush=blush,
            hair_tint=tint,
            geometry=smile,
            glasses=glasses,
        ),
    }


def visual(output):
    image, face, masks = analysis(800)
    composer = EffectComposer(image, face, masks)
    write_png(output / "original.png", image)
    records = {}
    for name, recipe in recipes().items():
        render = composer.render(recipe)
        diagnostic = analyze_still(image, render)
        report = measure_quality(image, render.image, face)
        if diagnostic.outside_support_max != 0:
            raise RuntimeError(f"Unexpected off-support differences: {name}")
        write_png(output / f"{name}.png", render.image)
        write_png(output / f"{name}-difference.png", as_rgb(diagnostic.absolute_rgb_difference * 6))
        write_png(output / f"{name}-support.png", as_rgb(render.effective_support))
        records[name] = {
            "recipe": asdict(recipe),
            "measurements": measurement_payload(report),
            "effective_support_pixels": int(np.count_nonzero(render.effective_support)),
            "outside_support_max": diagnostic.outside_support_max,
            "rgb_resampling_calls": render.rgb_resampling_calls,
            "warnings": render.warnings,
        }
    write_json(
        output / "effect-measurements.json",
        {
            "difference_map_gain": 6,
            "source": "bundled portrait",
            "cases": records,
        },
    )


def memory_reader():
    return windows_memory_reader() if os.name == "nt" else lambda: None


def environment():
    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "opencv_threads": cv2.getNumThreads(),
        "math_threads": {name: os.environ.get(name) for name in THREADS},
    }


def cpu(output, size):
    memory = memory_reader()
    baseline = memory()
    image, face, masks = analysis(size)
    render = EffectComposer(image, face, masks).render(recipes()["mixed"])
    delta = np.subtract(image, render.image, dtype=np.float64)
    absolute = np.abs(delta)
    x0, y0, x1, y1 = face_region(image.shape[:2], face.bbox).bounds_xyxy
    a, b = (gray_crop(rgb[y0:y1, x0:x1]) for rgb in (image, render.image))
    endpoints = {
        "pixel_change_count_from_prepared_abs_delta": lambda: pixel_changes(absolute),
        "mse_psnr_from_prepared_delta": lambda: mse_psnr(delta),
        "pearson_from_prepared_gray_crops": lambda: face_correlation(a, b),
        "ssim_from_prepared_gray_crops": lambda: face_ssim(a, b),
        "complete_measurements": lambda: measure_quality(image, render.image, face),
        "existing_difference_support_color_and_fft": lambda: analyze_still(image, render),
    }
    measurements = {}
    for name, action in endpoints.items():
        for _ in range(5):
            action()
        samples = []
        for _ in range(100):
            start = perf_counter_ns()
            action()
            samples.append((perf_counter_ns() - start) / 1e6)
        measurements[name] = summarize(samples)
    write_json(
        output / f"cpu-{size}.json",
        {
            "environment": environment(),
            "working_shape_hw": image.shape[:2],
            "face_shape_hw": a.shape,
            "discarded_warmups": 5,
            "baseline_memory": baseline,
            "final_memory": memory(),
            "timings": measurements,
        },
    )


def gui(output, size, scale):
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ["QT_SCALE_FACTOR"] = str(scale)
    from PySide6.QtCore import QEventLoop, QTimer
    from PySide6.QtWidgets import QApplication

    def camera_forbidden(*args, **kwargs):
        raise RuntimeError("Offline metrics evidence does not open a camera.")

    def wait_for(predicate):
        if predicate():
            return
        loop = QEventLoop()
        poll, timeout = QTimer(interval=5), QTimer(singleShot=True, interval=18000)
        poll.timeout.connect(lambda: loop.quit() if predicate() else None)
        timeout.timeout.connect(loop.quit)
        poll.start()
        timeout.start()
        loop.exec()
        if not predicate():
            raise RuntimeError("Still Studio did not finish the requested operation.")

    def save_image(window, name):
        app.processEvents()
        if not window.grab().save(str(output / name), "PNG"):
            raise RuntimeError(f"Cannot save screenshot {name}")

    cv2.VideoCapture = camera_forbidden
    app = QApplication([])
    memory = memory_reader()
    baseline = memory()
    win = create_main_window(
        initial_still_path=default_sample_path(),
        still_session_factory=lambda: StillImageSession(max_dimension=size),
    )
    win.resize(1280, 840)
    win.show()
    samples, heartbeat = [], []
    stem = f"{size}-{int(scale * 100)}"
    timer = QTimer(interval=5)
    previous = perf_counter_ns()

    def tick():
        nonlocal previous
        now = perf_counter_ns()
        heartbeat.append((now - previous) / 1e6)
        previous = now

    timer.timeout.connect(tick)
    try:
        studio = win.still
        wait_for(lambda: studio.export_ready)
        studio.categories.setCurrentRow(studio.pages.count() - 2)
        studio.quality.calculate.click()
        wait_for(lambda: studio.metrics_ready)
        save_image(win, f"identity-{stem}.png")
        studio.controls.lipstick.enabled.setChecked(True)
        wait_for(lambda: studio.export_ready)
        for _ in range(5):
            studio.quality.calculate.click()
            wait_for(lambda: studio.metrics_ready)
        previous = perf_counter_ns()
        timer.start()
        for _ in range(30):
            studio.quality.calculate.click()
            wait_for(lambda: studio.metrics_ready)
            samples.append(studio.metrics_request_ms)
        timer.stop()
        if scale != 1.0:
            win.resize(738, 690)
        save_image(win, f"lipstick-{stem}.png")
        target = output / f"lipstick-{stem}-report.json"
        if not studio.export_current_metrics(target):
            raise RuntimeError("Unable to export the calculated metrics.")
        wait_for(lambda: studio.metrics_ready and target.is_file())
        record = {
            "offscreen": True,
            "working_shape_hw": studio.latest.original.hw,
            "environment": environment(),
            "qt_scale": win.devicePixelRatioF(),
            "latency_ms": summarize(samples),
            "warmed_event_loop_gap_ms": summarize(heartbeat),
            "maximum_event_loop_gap_ms": max(heartbeat),
            "timer_interval_ms": timer.interval(),
            "discarded_warmups": 5,
            "analysis_calls": asdict(studio.metrics_result.calls),
            "baseline_memory": baseline,
            "active_memory": memory(),
        }
    finally:
        timer.stop()
        win.close()
        wait_for(lambda: not win.isVisible())
    record["post_close_memory"] = memory()
    write_json(output / f"gui-{stem}.json", record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--mode", choices=("visual", "cpu", "gui"), required=True)
    parser.add_argument("--size", choices=(800, 1200), type=int, default=800)
    parser.add_argument("--scale", choices=(1.0, 1.5), type=float, default=1.0)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    if args.mode == "visual":
        visual(args.output_dir)
    elif args.mode == "cpu":
        cpu(args.output_dir, args.size)
    else:
        gui(args.output_dir, args.size, args.scale)


if __name__ == "__main__":
    main()
