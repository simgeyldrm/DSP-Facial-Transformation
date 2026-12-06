"""Run local portrait warp demos and a controlled single-resampling comparison."""

from __future__ import annotations

import argparse
import json
import os
import platform
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import cv2
import numpy as np
from demo_lipstick import rgb8, write_png

from dsp_facial_studio.core.image_io import load_image
from dsp_facial_studio.effects.color import linear_to_srgb, srgb_to_linear
from dsp_facial_studio.effects.expressions import (
    GeometricEffect,
    GeometryParams,
    compile_facial_warps,
    prepare_facial_map,
    render_geometry,
)
from dsp_facial_studio.effects.warp import (
    WarpPrimitive,
    compose_inverse_map,
    identity_map,
    prepare_inverse_map,
    resample_rgb,
    resample_soft_mask,
)
from dsp_facial_studio.vision import ClassicalHaarGeometryProvider, ClassicalSegmentationProvider

COMBINED = (
    GeometricEffect.SMILE,
    GeometricEffect.BROW_RAISE,
    GeometricEffect.EYE_ENLARGE,
    GeometricEffect.FACE_SLIM,
)
STRENGTHS = {"low": 0.25, "medium": 0.60, "high": 1.0}


def params(effects, amount):
    return tuple(GeometryParams(effect, amount) for effect in effects)


def color_map(field, lo, hi):
    gray = rgb8(np.clip((field - lo) / (hi - lo), 0, 1))
    return cv2.cvtColor(cv2.applyColorMap(gray, cv2.COLORMAP_VIRIDIS), cv2.COLOR_BGR2RGB)


def canvas(warp, field, identity):
    full = np.full(warp.shape, identity, dtype=field.dtype)
    full[warp.roi] = field
    return full


def write_zoom(path, source, output, geometry):
    h, w = source.shape[:2]
    scale = geometry.interocular_distance
    radius = round(0.76 * scale)
    eye_mid = np.mean(
        [geometry.landmarks[f"{side}_eye_center"] for side in ("left", "right")], axis=0
    )
    anchors = (
        ("Eye and brow", eye_mid - (0, 0.16 * scale)),
        ("Mouth", geometry.landmarks["mouth_center"]),
        (
            "Lower face",
            np.mean([geometry.landmarks[f"{side}_cheek"] for side in ("left", "right")], axis=0),
        ),
    )
    zooms = []
    for label, (x, y) in anchors:
        x, y = round(x), round(y)
        crop = (
            slice(max(0, y - radius // 2), min(h, y + radius // 2 + 1)),
            slice(max(0, x - radius), min(w, x + radius + 1)),
        )
        panels = []
        for name, image in (("Original", source), ("Warped", output)):
            tile = cv2.resize(rgb8(image[crop]), (340, 170), interpolation=cv2.INTER_AREA)
            tile = cv2.copyMakeBorder(tile, 30, 0, 0, 0, cv2.BORDER_CONSTANT, value=(22, 22, 22))
            cv2.putText(
                tile,
                f"{label} | {name}",
                (7, 21),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (245, 245, 245),
                1,
                cv2.LINE_AA,
            )
            panels.append(tile)
        zooms.append(np.hstack(panels))
    write_png(path, np.vstack(zooms))


def bilinear_coordinate_residual(warp, source_points, destinations):
    inside = (
        (destinations[:, 0] >= warp.roi[1].start)
        & (destinations[:, 0] < warp.roi[1].stop - 1)
        & (destinations[:, 1] >= warp.roi[0].start)
        & (destinations[:, 1] < warp.roi[0].stop - 1)
    )
    sampled = destinations.copy()
    x, y = destinations[inside].T - np.array([warp.roi[1].start, warp.roi[0].start])[:, None]
    col, row = np.floor(x).astype(int), np.floor(y).astype(int)
    u, v = x - col, y - row
    for i, axis in enumerate((warp.source_x, warp.source_y)):
        sampled[inside, i] = (
            (1 - u) * (1 - v) * axis[row, col]
            + u * (1 - v) * axis[row, col + 1]
            + (1 - u) * v * axis[row + 1, col]
            + u * v * axis[row + 1, col + 1]
        )
    return float(np.max(np.linalg.norm(sampled - source_points, axis=1), initial=0))


def jacobian_summary(warp):
    support = warp.support
    if support.size:
        cells = support[:-1, :-1] | support[1:, :-1] | support[:-1, 1:] | support[1:, 1:]
        mins = warp.jacobian_min[cells]
        maxs = warp.jacobian_max[cells]
    else:
        mins = maxs = np.array([], dtype=np.float32)
    if not mins.size:
        mins = maxs = np.ones(1, dtype=np.float32)
    return {
        "min": float(mins.min()),
        "p01": float(np.percentile(mins, 1)),
        "p05": float(np.percentile(mins, 5)),
        "p50": float(np.percentile(mins, 50)),
        "max": float(maxs.max()),
        "nonpositive_sampled_cells": int(np.count_nonzero(warp.jacobian_min <= 0)),
    }


def render_case(folder, image, geometry, effects, amount):
    with patch.object(cv2, "remap", wraps=cv2.remap) as gather:
        run = render_geometry(image, geometry, params(effects, amount))
        calls = gather.call_count
    warp = run.warp
    support = canvas(warp, warp.support, False)
    h, w = warp.shape
    write_png(folder / "portrait.png", rgb8(run.image))
    max_displacement = float(warp.displacement.max(initial=0))
    points = np.array(list(geometry.landmarks.values()))
    destinations = warp.transform_points(points)
    residual = np.linalg.norm(warp.source_points(destinations) - points, axis=1)
    return run, {
        "primitives": len(warp.primitives),
        "skipped": run.recipe.skipped,
        "scale_px": run.recipe.scale,
        "scale_source": run.recipe.scale_source,
        "active_pixels": int(support.sum()),
        "max_displacement_px": max_displacement,
        "max_displacement_over_facial_scale": max_displacement / run.recipe.scale,
        "jacobian_of_active_cells": jacobian_summary(warp),
        "out_of_bounds_samples": int(
            np.count_nonzero(
                (warp.source_x < 0)
                | (warp.source_x > w - 1)
                | (warp.source_y < 0)
                | (warp.source_y > h - 1)
            )
        ),
        "max_encoded_change_outside_support": float(
            np.max(np.abs(run.image[~support] - image[~support]), initial=0)
        ),
        "max_landmark_analytic_roundtrip_px": float(residual.max(initial=0)),
        "max_landmark_sampled_map_residual_px": bilinear_coordinate_residual(
            warp, points, destinations
        ),
        "rgb_resampling_calls": calls,
    }


def write_maps(folder, image, run, geometry, grid):
    warp = run.warp
    displacement = canvas(warp, warp.displacement, 0)
    jacobian = np.ones(warp.shape, dtype=np.float32)
    jacobian[warp.roi[0].start : warp.roi[0].stop - 1, warp.roi[1].start : warp.roi[1].stop - 1] = (
        warp.jacobian_min
    )
    # Identical scale across cases. Visual scales are recorded in the manifest.
    write_png(folder / "displacement.png", color_map(displacement, 0, 0.10 * run.recipe.scale))
    write_png(folder / "jacobian-cell-minimum.png", color_map(jacobian, 0.30, 1.70))
    diff = np.max(np.abs(run.image - image), axis=2)
    write_png(folder / "spatial-difference.png", color_map(diff, 0, 0.5))
    write_png(folder / "deformed-grid.png", rgb8(resample_rgb(grid, warp)))
    write_zoom(folder / "region-zooms.png", image, run.image, geometry)


def synthetic_experiment(folder):
    shape = (161, 193)
    cx, cy = 96, 80
    a = WarpPrimitive((cx, cy), 38, (0.5, 0))
    b = WarpPrimitive((cx, cy), 38, (-0.5, 0))
    first = compose_inverse_map(prepare_inverse_map(shape, (a,)))
    second = compose_inverse_map(prepare_inverse_map(shape, (b,)))
    combined = compose_inverse_map(prepare_inverse_map(shape, (a, b)))
    x, y = identity_map(shape)
    texture = ((x + y) % 2).astype(np.float32)
    edge = (x >= cx).astype(np.float32)
    results = {}
    roi = (slice(cy - 6, cy + 7), slice(cx - 6, cx + 7))
    for name, field in (("checkerboard", texture), ("step-edge", edge)):
        original = np.repeat(field[:, :, None], 3, axis=2)
        with patch.object(cv2, "remap", wraps=cv2.remap) as gather:
            single = resample_rgb(original, combined)
            single_calls = gather.call_count
            sequential = resample_rgb(resample_rgb(original, first), second)
            sequential_calls = gather.call_count - single_calls
        write_png(
            folder / f"{name}.png",
            np.hstack([rgb8(a[roi]) for a in (original, single, sequential)])
            .repeat(10, axis=0)
            .repeat(10, axis=1),
        )

        def metric(image, *, fixture=name):
            data = srgb_to_linear(image[roi][:, :, 0])
            gradient = np.diff(data, axis=1)
            return (
                float(np.sqrt(np.mean(gradient**2)))
                if fixture == "checkerboard"
                else float(np.max(np.abs(gradient)))
            )

        baseline = metric(original)
        results[name] = {
            "original": baseline,
            "single": metric(single),
            "sequential": metric(sequential),
            "single_rgb_resamples": single_calls,
            "sequential_rgb_resamples": sequential_calls,
        }
    # For a locally affine linear-light ramp, continuous bilinear interpolation
    # agrees with the analytical value at each absolute inverse-map coordinate.
    rgb_ramp = linear_to_srgb(np.stack((x / 192, y / 160, (x + y) / 352), -1)).astype(np.float32)
    sx, sy = combined.source_x[combined.support], combined.source_y[combined.support]
    ideal = np.column_stack((sx / 192, sy / 160, (sx + sy) / 352))
    rendered = srgb_to_linear(resample_rgb(rgb_ramp, combined)[combined.roi][combined.support])
    results["ramp_max_abs_linear_rgb_error"] = np.max(np.abs(rendered - ideal), axis=0).tolist()
    impulse = np.zeros(shape, dtype=np.float32)
    impulse[cy, cx] = 1
    results["soft_mask_half_pixel_impulse_expected"] = 0.5
    results["soft_mask_half_pixel_impulse_observed"] = float(
        resample_soft_mask(impulse, first)[cy, cx]
    )
    results["center_max_composite_displacement_px"] = float(
        canvas(combined, combined.displacement, 0)[roi].max()
    )
    return results


def benchmark(image, geometry, mask, effects, iterations):
    stages = (
        "map_construction",
        "map_composition_and_safety",
        "rgb_resampling",
        "optional_soft_mask_transport",
        "total_geometry",
    )
    samples = {stage: [] for stage in stages}
    recipe_params = params(effects, 1)
    warmups = 5
    for i in range(iterations + warmups):
        start = perf_counter_ns()
        prepared = prepare_facial_map(compile_facial_warps(geometry, recipe_params))
        constructed = perf_counter_ns()
        warp = compose_inverse_map(prepared)
        composed = perf_counter_ns()
        image_out = resample_rgb(image, warp)
        rgb_end = perf_counter_ns()
        mask_out = resample_soft_mask(mask, warp)
        mask_end = perf_counter_ns()
        if i >= warmups:
            values = (
                constructed - start,
                composed - constructed,
                rgb_end - composed,
                mask_end - rgb_end,
                rgb_end - start,
            )
            for stage, value in zip(stages, values, strict=True):
                samples[stage].append(value / 1e6)
        del image_out, mask_out
    return {
        stage: {
            "median_ms": float(np.median(values)),
            "p95_ms": float(np.percentile(values, 95)),
            "raw_samples_ms": values,
        }
        for stage, values in samples.items()
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=100)
    args = parser.parse_args()
    if args.iterations < 100:
        parser.error("Use at least 100 warm iterations.")
    if args.output_dir.exists():
        parser.error("Select a new output directory to preserve earlier results.")
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    image = load_image("sample.jpg", max_dimension=800)
    with ClassicalHaarGeometryProvider() as provider:
        geometry = provider.detect(image)
    if geometry is None:
        raise RuntimeError("Haar found no face on the bundled sample.")
    masks = ClassicalSegmentationProvider().segment(image, geometry)
    args.output_dir.mkdir(parents=True)
    write_png(args.output_dir / "original.png", rgb8(image))
    x, y = identity_map(image.shape[:2])
    grid = np.repeat(
        np.where((x % 14 == 0) | (y % 14 == 0), 0.18, 0.86).astype(np.float32)[:, :, None],
        3,
        axis=2,
    )
    write_png(args.output_dir / "original-grid.png", rgb8(grid))
    cases = {effect.value: (effect,) for effect in GeometricEffect} | {"combined": COMBINED}
    metrics = {}
    for name, effects in cases.items():
        metrics[name] = {}
        strengths = {"high": 1.0} if name == "neutral" else STRENGTHS
        for label, strength in strengths.items():
            folder = args.output_dir / name / label
            folder.mkdir(parents=True)
            run, metrics[name][label] = render_case(folder, image, geometry, effects, strength)
            if label == "high" and name != "neutral":
                write_maps(folder, image, run, geometry, grid)
    synthetic_dir = args.output_dir / "synthetic"
    synthetic_dir.mkdir()
    report = {
        "image": "sample.jpg",
        "image_shape_hwc": image.shape,
        "provider": geometry.provider_name,
        "logical_cpus": os.cpu_count(),
        "opencv_threads": cv2.getNumThreads(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "thread_env": {
            k: os.environ.get(k)
            for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        },
        "warm_iterations": args.iterations,
        "discarded_warmups": 5,
        "timing_scope": "Effect only. Geometry and source mask reused. Total excludes mask.",
        "visual_ranges": {
            "displacement": [0, "0.10 facial scale in px"],
            "jacobian": [0.30, 1.70],
            "max_encoded_rgb_difference": [0, 0.5],
        },
        "cases": metrics,
        "synthetic": synthetic_experiment(synthetic_dir),
        "benchmark_ms": {
            "smile": benchmark(
                image, geometry, masks.face_oval, (GeometricEffect.SMILE,), args.iterations
            ),
            "combined": benchmark(image, geometry, masks.face_oval, COMBINED, args.iterations),
        },
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(f"Saved local warp evidence to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
