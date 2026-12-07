"""Reproduce FR5 portrait, synthetic, CPU and offscreen Qt evidence locally."""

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
from demo_facial_parts import summarize, write_json, write_png

from dsp_facial_studio.app import create_main_window, default_sample_path
from dsp_facial_studio.core.image_io import load_image
from dsp_facial_studio.effects.advanced_age import (
    AdvancedAgeParams,
    prepare_hair_graying,
    prepare_wrinkles,
    render_hair_graying,
    render_wrinkles,
)
from dsp_facial_studio.effects.age import SkinEffect, SkinTextureParams
from dsp_facial_studio.effects.color import linear_luminance, linear_to_srgb, srgb_to_linear
from dsp_facial_studio.effects.composition import EffectComposer, EffectRecipe, TintPresetRef
from dsp_facial_studio.effects.expressions import (
    GeometricEffect,
    GeometryParams,
    compile_facial_warps,
    prepare_facial_map,
)
from dsp_facial_studio.effects.glasses import GlassesSettings
from dsp_facial_studio.effects.warp import compose_inverse_map, resample_rgb
from dsp_facial_studio.vision import ClassicalHaarGeometryProvider, ClassicalSegmentationProvider
from dsp_facial_studio.vision.contracts import CANONICAL_MASK_NAMES, SegmentationMasks

THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def analysis(limit):
    image = load_image(default_sample_path(), max_dimension=limit)
    with ClassicalHaarGeometryProvider() as provider:
        face = provider.detect(image)
    if face is None:
        raise RuntimeError("Bundled sample face fixture was unavailable.")
    return image, face, ClassicalSegmentationProvider().segment(image, face)


def aging():
    return EffectRecipe(
        skin=SkinTextureParams(SkinEffect.AGING, 0.65),
        age=AdvancedAgeParams(SkinEffect.AGING, 0.7, 0.65, 0.65),
    )


def rejuvenation():
    return EffectRecipe(
        skin=SkinTextureParams(SkinEffect.REJUVENATION, 0.7, tone_lift=0.012),
        age=AdvancedAgeParams(SkinEffect.REJUVENATION, geometry=0.70),
    )


def as_rgb(plane):
    return np.repeat(plane[..., None], 3, axis=2)


def weights(field):
    result = np.zeros(field.shape, np.float32)
    if field.bounds is not None:
        result[field.bounds] = field.weights
    return result


def light(image):
    linear = srgb_to_linear(image)
    y = linear_luminance(linear)
    c = np.linalg.norm(linear - y[..., None], axis=2)
    return y, c


def signed(plane, ceiling):
    weight = np.clip(plane / ceiling, -1, 1)
    return np.stack((np.maximum(weight, 0), np.zeros_like(weight), np.maximum(-weight, 0)), axis=2)


def visual(output):
    image, face, masks = analysis(800)
    composer = EffectComposer(image, face, masks)
    bw, bg = prepare_wrinkles(face, masks), prepare_hair_graying(masks)
    yy, cc = light(image)
    write_png(output / "original.png", image)
    write_png(output / "wrinkle-field.png", as_rgb(weights(bw)))
    write_png(output / "hair-mask.png", as_rgb(masks.hair))
    write_png(output / "gray-protected-coverage.png", as_rgb(weights(bg)))

    cases = {
        "accepted-skin-only": replace(aging(), age=None),
        "aging": aging(),
        "rejuvenation": rejuvenation(),
        "aging-styled": replace(
            aging(),
            lipstick=TintPresetRef("lipstick.burgundy", 0.55),
            blush=TintPresetRef("blush.rose", 0.30),
            hair_tint=TintPresetRef("hair.auburn", 0.65),
            geometry=(GeometryParams(GeometricEffect.SMILE, 0.55),),
            glasses=GlassesSettings("glasses.black-frame"),
        ),
    }
    for suffix, strength in (("low", 0.35), ("mid", 0.65), ("high", 1.0)):
        cases[f"wrinkles-{suffix}"] = EffectRecipe(
            age=AdvancedAgeParams(SkinEffect.AGING, wrinkles=strength)
        )
        cases[f"gray-{suffix}"] = EffectRecipe(
            age=AdvancedAgeParams(SkinEffect.AGING, hair_gray=strength)
        )
        cases[f"jaw-{suffix}"] = EffectRecipe(
            age=AdvancedAgeParams(SkinEffect.AGING, geometry=strength)
        )
    cases["rejuvenation-shape"] = EffectRecipe(
        age=AdvancedAgeParams(SkinEffect.REJUVENATION, geometry=1)
    )
    measurements = {}
    outputs = {}
    for label, recipe in cases.items():
        result = composer.render(recipe, use_cache=False)
        outputs[label] = result.image
        write_png(output / f"{label}.png", result.image)
        measurements[label] = {
            "support_pixels": int(result.effective_support.sum()),
            "changed_pixels": int(result.changed_pixels.sum()),
            "off_support_changed": int(
                np.count_nonzero(result.changed_pixels & ~result.effective_support)
            ),
            "rgb_resamples": result.rgb_resampling_calls,
            "geometry": asdict(result.geometry) if result.geometry else None,
            "warnings": result.warnings,
        }
    wrinkled_y, _ = light(outputs["wrinkles-high"])
    gray_y, gray_c = light(outputs["gray-high"])
    write_png(output / "wrinkle-signed-luminance.png", signed(wrinkled_y - yy, 0.04))
    write_png(output / "gray-signed-luminance.png", signed(gray_y - yy, 0.054))
    write_png(output / "gray-chroma-reduction.png", as_rgb(np.clip((cc - gray_c) / 0.30, 0, 1)))
    measurements["wrinkle_max_abs_delta_y"] = float(np.max(abs(wrinkled_y - yy)))
    measurements["gray_delta_y_range"] = [float(np.min(gray_y - yy)), float(np.max(gray_y - yy))]
    measurements["gray_max_chroma_reduction"] = float(np.max(cc - gray_c))
    for name in ("jaw-high", "rejuvenation-shape", "aging-styled"):
        compiled = compile_facial_warps(face, cases[name].active_geometry)
        warp = compose_inverse_map(prepare_facial_map(compiled))
        displacement = np.zeros(image.shape[:2], np.float32)
        displacement[warp.roi] = warp.displacement
        jacobian = np.zeros(image.shape[:2], np.float32)
        roi = warp.roi
        jacobian[roi[0].start : roi[0].stop - 1, roi[1].start : roi[1].stop - 1] = (
            warp.jacobian_min - 1
        )
        write_png(output / f"{name}-displacement.png", as_rgb(np.clip(displacement / 12, 0, 1)))
        write_png(output / f"{name}-jacobian.png", signed(jacobian, 0.5))
        points = np.array(list(face.landmarks.values()))
        returned = warp.source_points(warp.transform_points(points))
        measurements[name]["max_forward_residual_px"] = float(
            np.linalg.norm(returned - points, axis=1).max()
        )
    unavailable = EffectComposer(image).render(aging())
    write_png(output / "missing-analysis.png", unavailable.image)
    measurements["missing_analysis"] = {
        "exact_identity": bool(np.array_equal(image, unavailable.image)),
        "warnings": unavailable.warnings,
    }
    measurements["H_by_W"] = image.shape[:2]
    measurements["synthetic_gray"] = synthetic_gray(output)
    write_json(output / "visual-results.json", measurements)


def synthetic_gray(output):
    patch = np.repeat(np.linspace(0.65, 1.0, 112)[None, :, None], 48, axis=0)
    original = np.concatenate(
        [
            patch * np.array(rgb)
            for rgb in ((0.035, 0.018, 0.009), (0.28, 0.16, 0.09), (0.84, 0.67, 0.48))
        ],
        axis=0,
    )
    encoded = linear_to_srgb(original).astype(np.float32)
    shape = encoded.shape[:2]
    layers = dict.fromkeys(CANONICAL_MASK_NAMES, np.zeros(shape, np.float32))
    layers["hair"] = np.ones(shape, np.float32)
    field = prepare_hair_graying(SegmentationMasks(shape, **layers))
    processed = render_hair_graying(encoded, field, 1).image
    write_png(output / "gray-synthetic-patches.png", np.hstack((encoded, processed)))
    before, bc = light(encoded)
    after, ac = light(processed)
    return [
        {
            "patch": label,
            "mean_delta_y": float((after[s] - before[s]).mean()),
            "luma_span_ratio": float(np.ptp(after[s]) / np.ptp(before[s])),
            "chroma_ratio": float(ac[s].mean() / bc[s].mean()),
        }
        for i, label in enumerate(("dark", "medium", "light"))
        for s in (slice(i * 48, (i + 1) * 48),)
    ]


def _memory():
    return windows_memory_reader() if os.name == "nt" else lambda: None


def report_times(task, samples):
    for _ in range(5):
        task(0)
    result = []
    for i in range(samples):
        start = perf_counter_ns()
        task(i)
        result.append((perf_counter_ns() - start) / 1e6)
    return summarize(result)


def cpu(output, limit):
    memory = _memory()
    pre = memory()
    image, face, masks = analysis(limit)
    composer = EffectComposer(image, face, masks)
    recipe = aging()
    bw, bg = prepare_wrinkles(face, masks), prepare_hair_graying(masks)
    warp = compose_inverse_map(
        prepare_facial_map(compile_facial_warps(face, recipe.active_geometry))
    )
    cold = composer.render(recipe, use_cache=False)
    composer.render(recipe)
    tasks = {
        "wrinkle_field": (lambda _: prepare_wrinkles(face, masks), 100),
        "wrinkle_render": (lambda _: render_wrinkles(image, bw, 0.70), 100),
        "gray_render": (lambda _: render_hair_graying(image, bg, 0.65), 100),
        "age_geometry_map": (
            lambda _: compose_inverse_map(
                prepare_facial_map(compile_facial_warps(face, recipe.active_geometry))
            ),
            100,
        ),
        "rgb_resampling": (lambda _: resample_rgb(image, warp), 100),
        "combined_bypass": (lambda _: composer.render(recipe, use_cache=False), 20),
        "changed_gray_cached": (
            lambda i: composer.render(
                replace(recipe, age=replace(recipe.age, hair_gray=0.64 if i % 2 else 0.66))
            ),
            30,
        ),
        "identical_recipe": (lambda _: composer.render(recipe), 30),
    }
    samples = {k: report_times(f, n) for k, (f, n) in tasks.items()}
    check = replace(recipe, age=replace(recipe.age, hair_gray=0.68))
    cached = composer.render(check)
    equal = np.array_equal(cached.image, composer.render(check, use_cache=False).image)
    write_json(
        output / f"cpu-{limit}.json",
        {
            "shape_hw": image.shape[:2],
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "opencv": cv2.__version__,
            "opencv_threads": cv2.getNumThreads(),
            "math_threads": {key: os.environ.get(key) for key in THREADS},
            "discarded_warmups_each": 5,
            "timings": samples,
            "before_analysis_memory": pre,
            "after_bench_memory": memory(),
            "cache": asdict(composer.cache_info),
            "first_bypass_stage_ms": cold.timings_ms,
            "changed_gray_cache_hits": cached.cache_hits,
            "cache_bypass_pixel_equal": bool(equal),
        },
    )


def gui(output, scale):
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ["QT_SCALE_FACTOR"] = str(scale)
    from PySide6.QtCore import QEventLoop, QTimer
    from PySide6.QtWidgets import QApplication

    def forbid_camera(*args, **kwargs):
        raise RuntimeError("Offline GUI evidence does not open a camera.")

    def wait_for(predicate):
        if predicate():
            return
        loop = QEventLoop()
        poll = QTimer(interval=5)
        limit = QTimer(singleShot=True, interval=15000)
        poll.timeout.connect(lambda: loop.quit() if predicate() else None)
        limit.timeout.connect(loop.quit)
        poll.start()
        limit.start()
        loop.exec()
        if not predicate():
            raise RuntimeError("Still Studio did not reach the requested revision.")

    def shot(window, name):
        app.processEvents()
        if not window.grab().save(str(output / f"{name}.png"), "PNG"):
            raise RuntimeError(f"Could not save {name} screenshot.")

    cv2.VideoCapture = forbid_camera
    app = QApplication([])
    memory = _memory()
    before = memory()
    win = create_main_window(initial_still_path=default_sample_path())
    win.resize(1280, 840)
    win.show()
    try:
        studio = win.still
        wait_for(lambda: studio.export_ready)
        studio.categories.setCurrentRow(1)
        controls = studio.controls
        controls.skin.mode.setCurrentIndex(1)
        for toggle, _, _, _ in (controls.age.wrinkles, controls.age.hair_gray, controls.age.shape):
            toggle.setChecked(True)
        wait_for(lambda: studio.export_ready)
        studio.pages.widget(1).ensureWidgetVisible(controls.age)
        label = "normal" if scale == 1 else "150percent"
        shot(win, f"still-aging-{label}")
        samples = []
        for setting in range(53, 63):
            controls.age.hair_gray[1].slider.setValue(setting)
            wait_for(lambda: studio.export_ready)
            samples.append(studio.request_to_result_ms)
        shape = studio.latest.original.hw
        final_calls = asdict(studio.latest.calls)
        win.resize(738, 690)
        app.processEvents()
        studio.pages.widget(1).ensureWidgetVisible(controls.age)
        shot(win, f"still-aging-compact-{label}")
        controls.skin.mode.setCurrentIndex(2)
        controls.skin.tone.slider.setValue(12)
        controls.age.shape[0].setChecked(True)
        wait_for(lambda: studio.export_ready)
        shot(win, f"still-rejuvenation-{label}")
        record = {
            "offscreen": True,
            "qt_dpr": win.devicePixelRatioF(),
            "working_shape_hw": shape,
            "hair_gray_request_to_result": summarize(samples),
            "calls": final_calls,
            "baseline_memory": before,
            "active_memory": memory(),
        }
    finally:
        win.close()
        wait_for(lambda: not win.isVisible())
    record["post_close_memory"] = memory()
    write_json(output / f"gui-{label}.json", record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("visual", "cpu", "gui"), required=True)
    parser.add_argument("--size", type=int, choices=(800, 1200), default=800)
    parser.add_argument("--scale", type=float, choices=(1.0, 1.5), default=1.0)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    if args.mode == "visual":
        visual(args.output_dir)
    elif args.mode == "cpu":
        cpu(args.output_dir, args.size)
    else:
        gui(args.output_dir, args.scale)


if __name__ == "__main__":
    main()
