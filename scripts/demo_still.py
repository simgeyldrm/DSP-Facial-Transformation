"""Reproduce Batch 5 still renders, export verification and headless CPU measurements."""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np
from benchmark_phase2 import THREAD_ENV, windows_memory_reader
from demo_lipstick import rgb8, write_png

from dsp_facial_studio.core.image_io import load_image
from dsp_facial_studio.effects.age import SkinEffect, SkinTextureParams
from dsp_facial_studio.effects.catalog import GLASSES_PRESETS
from dsp_facial_studio.effects.composition import EffectRecipe, TintPresetRef
from dsp_facial_studio.effects.expressions import GeometricEffect, GeometryParams
from dsp_facial_studio.effects.glasses import EyeAnchors, GlassesSettings, render_glasses
from dsp_facial_studio.still_session import StillImageSession

SAMPLE = Path("sample.png")
BLACK, GOLD = (entry.identifier for entry in GLASSES_PRESETS)


def recipes():
    glass = GlassesSettings(BLACK, allow_estimated=True)
    color = EffectRecipe(lipstick=TintPresetRef("lipstick.coral", 0.72))
    skin = EffectRecipe(skin=SkinTextureParams(SkinEffect.REJUVENATION, 0.60))
    geometry = EffectRecipe(
        geometry=(
            GeometryParams(GeometricEffect.SMILE, 0.65),
            GeometryParams(GeometricEffect.EYE_ENLARGE, 0.57),
        )
    )
    makeup = replace(
        color,
        hair_tint=TintPresetRef("hair.auburn", 0.68),
        blush=TintPresetRef("blush.rose"),
        eyeshadow=TintPresetRef("eyeshadow.plum"),
    )
    return {
        "original": EffectRecipe(),
        "black-frame": EffectRecipe(glasses=glass),
        "gold-frame": EffectRecipe(glasses=replace(glass, preset_id=GOLD)),
        "color-only": color,
        "skin-only": skin,
        "geometry-only": geometry,
        "makeup-and-hair": makeup,
        "geometry-and-glasses": replace(geometry, glasses=glass),
        "complete": replace(makeup, skin=skin.skin, geometry=geometry.geometry, glasses=glass),
    }


def safe_json(value):
    """Represent undefined Phase 1 spectral ratios as null in JSON."""
    if isinstance(value, dict):
        return {key: safe_json(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [safe_json(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def summarize(rows):
    names = sorted({key for row in rows for key in row["timings_ms"]})
    summary = {}
    for name in names:
        values = [row["timings_ms"].get(name, 0.0) for row in rows]
        summary[name] = {
            "median_ms": float(np.median(values)),
            "p95_ms": float(np.percentile(values, 95)),
        }
    return summary


def sample(session, recipe, *, use_cache=True):
    before = session.calls
    result = session.render(recipe, use_cache=use_cache)
    after = session.calls
    return {
        "timings_ms": result.timings_ms,
        "cache_hits": result.cache_hits,
        "cache_misses": result.cache_misses,
        "geometry_calls": after.geometry - before.geometry,
        "segmentation_calls": after.segmentation - before.segmentation,
        "rgb_resampling_calls": result.rgb_resampling_calls,
        "retained_array_bytes": session.cache_info.retained_array_bytes,
    }


def measure(session, complete, iterations, memory):
    geometry = (*complete.geometry[:-1], replace(complete.geometry[-1], intensity=0.38))
    cases = {
        "warm_complete": (complete, complete, True),
        "lipstick_change": (
            complete,
            replace(complete, lipstick=TintPresetRef("lipstick.coral", 0.47)),
            True,
        ),
        "skin_intensity_change": (
            complete,
            replace(complete, skin=replace(complete.skin, intensity=0.24)),
            True,
        ),
        "geometry_change": (complete, replace(complete, geometry=geometry), True),
        "glasses_change": (
            complete,
            replace(complete, glasses=replace(complete.glasses, opacity=0.58)),
            True,
        ),
        "uncached_complete": (complete, complete, False),
    }
    report = {}
    for name, (a, b, cached) in cases.items():
        session.clear_cache()
        start_memory = memory()
        for i in range(5):
            sample(session, (a, b)[i % 2], use_cache=cached)
        rows = [sample(session, (b, a)[i % 2], use_cache=cached) for i in range(iterations)]
        report[name] = {
            "summary_ms": summarize(rows),
            "raw_samples": rows,
            "memory_before": start_memory,
            "memory_after": memory(),
        }
    return report


def synthetic(folder):
    report = {}
    for label, (left, right) in {
        "upright": ((49, 54), (119, 54)),
        "rotated-and-clipped": ((12, 32), (99, 76)),
    }.items():
        image = np.full((110, 168, 3), 0.61, np.float32)
        for center in (left, right):
            cv2.circle(image, center, 4, (0.36, 0.26, 0.23), -1)
        anchors = EyeAnchors(left, right, ("manual", "manual"), 1.0)
        result = render_glasses(image, anchors, GlassesSettings(GOLD, opacity=1))
        if result.fit is None:
            raise RuntimeError(f"Synthetic glasses did not fit: {result.warning}")
        write_png(folder / f"synthetic-{label}.png", rgb8(np.hstack((image, result.image))))
        write_png(folder / f"synthetic-{label}-alpha.png", rgb8(result.alpha))
        report[label] = asdict(result.fit) | {
            "alpha_range": [float(result.alpha.min()), float(result.alpha.max())],
            "outside_alpha_exact": bool(
                np.array_equal(image[result.alpha == 0], result.image[result.alpha == 0])
            ),
        }
    return report


def visuals(session, folder, examples):
    records = {}
    complete_manifest = {}
    for name, recipe in examples.items():
        result = session.render(recipe)
        path = folder / f"{name}.png"
        manifest = session.export(path, allow_working_resolution=True)
        quantized = np.rint(result.image * 255.0).astype(np.float32) / np.float32(255)
        exact = np.array_equal(load_image(path), quantized)
        if not exact:
            raise RuntimeError(f"PNG export mismatch: {name}")
        records[name] = {
            "exact_png_quantization": exact,
            "changed_pixels": int(np.count_nonzero(result.changed_pixels)),
            "geometry": asdict(result.geometry) if result.geometry is not None else None,
            "glasses_fit": asdict(result.glasses_fit) if result.glasses_fit is not None else None,
            "rgb_resampling_calls_on_edit": result.rgb_resampling_calls,
            "warnings": result.warnings,
        }
        if name == "complete":
            complete_manifest = manifest
    original, final = session.compare()
    metrics = session.analyze()
    write_png(folder / "before-after.png", rgb8(np.hstack((original, final.image))))
    write_png(
        folder / "spatial-difference.png", rgb8(np.clip(metrics.absolute_rgb_difference * 4, 0, 1))
    )
    write_png(folder / "effective-support.png", final.effective_support.astype(np.uint8) * 255)
    write_png(folder / "actual-changed-support.png", final.changed_pixels.astype(np.uint8) * 255)
    write_png(
        folder / "fft-shared-scale.png",
        rgb8(np.hstack((metrics.original_log_spectrum, metrics.final_log_spectrum))),
    )
    jpeg = folder / "complete.jpg"
    jpeg_manifest = session.export(jpeg, allow_working_resolution=True)
    decoded = load_image(jpeg)
    if decoded.shape != final.image.shape:
        raise RuntimeError("JPEG export changed dimensions.")
    return {
        "recipes": records,
        "complete_export": complete_manifest,
        "complete_jpeg_export": jpeg_manifest,
        "jpeg_decoded_mean_absolute_rgb_error": float(np.mean(np.abs(decoded - final.image))),
        "complete_metrics": {
            "changed_pixel_count": metrics.changed_pixel_count,
            "outside_support_max": metrics.outside_support_max,
            "mean_linear_y_shift": metrics.mean_luminance_shift,
            "rms_linear_y_shift": metrics.rms_luminance_shift,
            "rms_linear_chroma_shift": metrics.rms_chrominance_shift,
            "spectrum": asdict(metrics.spectrum),
            "shared_log_max": metrics.spectrum_log_max,
        },
        "visual_scales": {"spatial_difference_gain": 4, "log_spectra_shared_peak": True},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=100)
    args = parser.parse_args()
    if args.output_dir.exists() or args.iterations < 100:
        parser.error("Choose a new local output directory and at least 100 warm iterations.")
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    memory = windows_memory_reader() if os.name == "nt" else lambda: None
    initial_memory = memory()
    examples = recipes()
    complete = examples["complete"]
    with StillImageSession(max_dimension=800) as session:
        start = perf_counter_ns()
        shape = session.load(SAMPLE)
        load_ms = (perf_counter_ns() - start) / 1e6
        start = perf_counter_ns()
        prep = session.prepare(complete)
        processing_ms = load_ms + (perf_counter_ns() - start) / 1e6
        calls = asdict(session.calls)
        first = sample(session, complete)
        after_first = memory()
        profiles = measure(session, complete, args.iterations, memory)
        after_profile = memory()
        session.clear_cache()
        args.output_dir.mkdir(parents=True)
        picture_evidence = visuals(session, args.output_dir, examples)
        synthetic_evidence = synthetic(args.output_dir)
        retained = asdict(session.cache_info)
        all_calls = asdict(session.calls)
    report = {
        "image": SAMPLE.name,
        "working_shape_hw": shape,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "opencv_threads": cv2.getNumThreads(),
        "threads": {name: os.environ.get(name) for name in THREAD_ENV},
        "warm_iterations": args.iterations,
        "discarded_warmups_each_mode": 5,
        "initial_processing_ms": processing_ms,
        "load_ms": load_ms,
        "analysis_ms": prep,
        "initial_analysis_calls": calls,
        "first_complete_render": first,
        "session_analysis_calls_after_demo": all_calls,
        "memory_before_initial_processing": initial_memory,
        "memory_after_first_render": after_first,
        "memory_after_benchmark": after_profile,
        "cache_after_visuals": retained,
        "cache_after_close": asdict(session.cache_info),
        "benchmarks": profiles,
        "visuals": picture_evidence,
        "synthetic": synthetic_evidence,
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(safe_json(report), indent=2, allow_nan=False), encoding="utf-8"
    )
    print(f"Saved local Batch 5 evidence to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
