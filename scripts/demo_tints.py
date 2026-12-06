"""Render and benchmark the four local tint effects on one shared Haar analysis."""

from __future__ import annotations

import argparse
import cProfile
import json
import os
import platform
import pstats
import sys
from functools import partial
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np
from demo_lipstick import effect_metrics, lightness, rgb8, scaled_difference, write_png, zoom_grid

from dsp_facial_studio.core.image_io import load_image
from dsp_facial_studio.effects import (
    render_blush,
    render_eyeshadow,
    render_hair_tint,
    render_lipstick,
)
from dsp_facial_studio.effects.catalog import get_preset
from dsp_facial_studio.effects.hair import HAIR_EXCLUSIONS
from dsp_facial_studio.effects.makeup import BLUSH_EXCLUSIONS, EYESHADOW_EXCLUSIONS
from dsp_facial_studio.effects.tint import PROTECTED_CORE_THRESHOLD
from dsp_facial_studio.vision import ClassicalHaarGeometryProvider, ClassicalSegmentationProvider

_PROFILE_STAGES = {
    "validated_coverages",
    "validate_image",
    "validate_mask",
    "render_tint",
    "_shift_chroma",
    "_side_balance",
    "mask_support_slices",
}


def elapsed_ms(start: int) -> float:
    return (perf_counter_ns() - start) / 1e6


def measure(renderer, image, masks, preset_id: str, iterations: int):
    start = perf_counter_ns()
    params = get_preset(preset_id).parameters(1.0)
    initialization = elapsed_ms(start)

    start = perf_counter_ns()
    high = renderer(image, masks, params)
    first = elapsed_ms(start)
    for _ in range(5):
        renderer(image, masks, params)
    samples = []
    for _ in range(iterations):
        start = perf_counter_ns()
        renderer(image, masks, params)
        samples.append(elapsed_ms(start))

    profile = cProfile.Profile()
    profile.enable()
    profile_runs = 20
    for _ in range(profile_runs):
        renderer(image, masks, params)
    profile.disable()
    stages = {
        name: {
            "mean_inclusive_ms_per_render": times[3] * 1000 / profile_runs,
            "calls_per_render": times[1] / profile_runs,
        }
        for (_, _, name), times in pstats.Stats(profile).stats.items()
        if name in _PROFILE_STAGES
    }
    timing = {
        "initialization_ms": initialization,
        "first_render_ms": first,
        "discarded_warmups": 5,
        "warm_samples_ms": samples,
        "warm_median_ms": float(np.median(samples)),
        "warm_p95_ms": float(np.percentile(samples, 95)),
        "separate_profile_iterations": profile_runs,
        "profile_inclusive_stages": stages,
    }
    return high, timing


def render_comparison(
    folder,
    renderer,
    image,
    masks,
    source_lightness,
    exclusions,
    preset_ids,
    iterations,
    chin_y,
):
    primary, second, third = map(get_preset, preset_ids)
    high, timing = measure(renderer, image, masks, primary.identifier, iterations)
    if not np.any(high.effective_mask):
        raise ValueError(f"Empty effective support for {primary.effect_type}.")
    cases = (
        ("low", primary, 0.25),
        ("medium", primary, 0.60),
        ("high", primary, 1.0),
        ("alternate-1", second, 0.75),
        ("alternate-2", third, 1.0 if third == second else 0.75),
    )
    protected = np.logical_or.reduce(
        [getattr(masks, name) >= PROTECTED_CORE_THRESHOLD for name in exclusions]
    )
    folder.mkdir(parents=True)
    views = [("Original", image)]
    variants = {}
    for name, preset, intensity in cases:
        result = high if name == "high" else renderer(image, masks, preset.parameters(intensity))
        metrics, spatial, lightness_difference = effect_metrics(
            image, result, source_lightness, protected
        )
        metrics["protected_core_pixels"] = metrics.pop("excluded_mouth_core_pixels")
        metrics["max_encoded_rgb_change_protected"] = metrics.pop(
            "max_encoded_rgb_change_mouth_core"
        )
        support = result.effective_mask > 0.0
        delta = lightness_difference[support]
        metrics["lightness_error_active_mean"] = float(delta.mean()) if delta.size else None
        metrics["lightness_error_active_rms"] = (
            float(np.sqrt(np.mean(delta**2))) if delta.size else None
        )
        metrics["effective_alpha_sum"] = float(result.effective_mask.sum(dtype=np.float64))
        metrics["gamut_limited_percentage"] = 100 * metrics["gamut_limited_fraction"]
        variants[name] = {
            "preset": preset.identifier,
            "target_srgb": preset.target_rgb,
            "intensity": intensity,
            **metrics,
        }
        write_png(folder / f"{name}.png", rgb8(result.image))
        views.append((f"{preset.display_name} / {intensity:.2f}", result.image))
        if name == "high":
            spatial_map, spatial_max = scaled_difference(spatial)
            lightness_map, lightness_max = scaled_difference(lightness_difference)
    write_png(folder / "original.png", rgb8(image))
    write_png(folder / "effective-mask.png", np.rint(high.effective_mask * 65535).astype(np.uint16))
    write_png(folder / "region-zoom.png", zoom_grid(views, high.effective_mask, chin_y))
    write_png(folder / "spatial-difference.png", spatial_map)
    write_png(folder / "lightness-difference.png", lightness_map)
    return {
        "protected_mask_names": exclusions,
        "variants": variants,
        "timing": timing,
        "high_difference_png_scaling": {
            "spatial_65535_means_encoded_rgb_error": spatial_max,
            "lightness_65535_means_absolute_delta_l_star": lightness_max,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=Path("sample.jpg"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/phase3-batch2-tints"))
    parser.add_argument("--iterations", type=int, default=100)
    args = parser.parse_args()
    if args.iterations < 100 or args.output_dir.exists():
        parser.error("Use at least 100 warm iterations and a new local output directory.")

    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    image = load_image(args.image, max_dimension=800)
    with ClassicalHaarGeometryProvider() as provider:
        start = perf_counter_ns()
        geometry = provider.detect(image)
        detection_ms = elapsed_ms(start)
    if geometry is None:
        parser.error("No Haar face detected in the selected image.")
    segmenter = ClassicalSegmentationProvider()
    start = perf_counter_ns()
    masks = segmenter.segment(image, geometry)
    segmentation_ms = elapsed_ms(start)
    source_lightness = lightness(image)
    cases = (
        (
            "lipstick",
            render_lipstick,
            ("inner_mouth_exclusion",),
            ("lipstick.classic-red", "lipstick.burgundy", "lipstick.coral"),
            geometry.landmarks["chin"][1],
        ),
        (
            "eyeshadow",
            render_eyeshadow,
            EYESHADOW_EXCLUSIONS,
            ("eyeshadow.plum", "eyeshadow.bronze", "eyeshadow.smoky-gray"),
            0.0,
        ),
        (
            "blush",
            partial(render_blush, geometry=geometry),
            BLUSH_EXCLUSIONS,
            ("blush.rose", "blush.peach", "blush.peach"),
            0.0,
        ),
        (
            "hair-tint",
            render_hair_tint,
            HAIR_EXCLUSIONS,
            ("hair.honey-blonde", "hair.auburn", "hair.ash-blonde"),
            0.0,
        ),
    )
    results = {}
    for name, renderer, exclusions, ids, chin_y in cases:
        results[name] = render_comparison(
            args.output_dir / name,
            renderer,
            image,
            masks,
            source_lightness,
            exclusions,
            ids,
            args.iterations,
            chin_y,
        )
    report = {
        "image": args.image.name,
        "image_shape_hwc": list(image.shape),
        "provider": geometry.provider_name,
        "geometry_warnings": geometry.warnings,
        "protection_threshold": PROTECTED_CORE_THRESHOLD,
        "hardware": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "logical_cpus": os.cpu_count(),
            "opencv_threads": cv2.getNumThreads(),
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "opencv": cv2.__version__,
        },
        "detection_ms_once": detection_ms,
        "segmentation_ms_once": segmentation_ms,
        "effects": results,
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Saved four local comparisons, profiles, and timing samples to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
