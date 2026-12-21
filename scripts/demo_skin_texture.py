"""Generate local Batch 4 skin-texture images, DSP fixtures and CPU timings."""

from __future__ import annotations

import argparse
import json
import os
import platform
from dataclasses import asdict
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np
from demo_lipstick import rgb8, write_png

from dsp_facial_studio.core.image_io import load_image
from dsp_facial_studio.core.spatial_dsp import gaussian_kernel_1d
from dsp_facial_studio.effects.age import (
    SkinEffect,
    SkinScales,
    SkinTextureParams,
    apply_skin_texture,
    decompose_luminance,
    prepare_skin_texture,
    render_skin_texture,
)
from dsp_facial_studio.effects.color import linear_luminance, linear_to_srgb, srgb_to_linear
from dsp_facial_studio.vision import ClassicalHaarGeometryProvider, ClassicalSegmentationProvider
from dsp_facial_studio.vision.contracts import CANONICAL_MASK_NAMES, SegmentationMasks

STRENGTHS = {"low": 0.25, "medium": 0.60, "high": 1.0}
FIXTURE_SCALES = SkinScales(1.0, 3.0)


def decoded_y(image):
    return linear_luminance(srgb_to_linear(image))


def gray_image(y):
    return np.repeat(linear_to_srgb(y)[..., None], 3, axis=2).astype(np.float32)


def false_color(values, lo, hi):
    gray = rgb8(np.clip((values - lo) / (hi - lo), 0.0, 1.0))
    return cv2.cvtColor(cv2.applyColorMap(gray, cv2.COLORMAP_VIRIDIS), cv2.COLOR_BGR2RGB)


def labels_grid(panels, names, width=192, height=140):
    row = []
    for panel, label in zip(panels, names, strict=True):
        if panel.ndim == 2:
            panel = np.repeat(panel[:, :, None], 3, axis=2)
        panel = cv2.resize(panel, (width, height), interpolation=cv2.INTER_NEAREST)
        tile = cv2.copyMakeBorder(panel, 28, 0, 0, 0, cv2.BORDER_CONSTANT, value=(25, 25, 25))
        cv2.putText(
            tile, label, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (245, 245, 245), 1, cv2.LINE_AA
        )
        row.append(tile)
    return np.hstack(row)


def spectral_crop(coverage):
    """Highest-mean-coverage 64 px square fully within the original frame."""
    extent = min(64, *coverage.shape)
    integral = cv2.integral(coverage, sdepth=cv2.CV_64F)
    totals = (
        integral[extent:, extent:]
        - integral[:-extent, extent:]
        - integral[extent:, :-extent]
        + integral[:-extent, :-extent]
    )
    row, col = (int(i) for i in np.unravel_index(totals.argmax(), totals.shape))
    return slice(row, row + extent), slice(col, col + extent)


def spectrum(luminance):
    h, w = luminance.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    sample = (luminance - np.sum(luminance * win) / win.sum()) * win
    power = np.abs(np.fft.fft2(sample)) ** 2 / (h * w * np.sum(win**2))
    radius = np.hypot(np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None, :])
    weights = (radius < 1 / 16, (radius >= 1 / 16) & (radius < 3 / 16), radius >= 3 / 16)
    energies = {
        name: float(power[region].sum())
        for name, region in zip(("low", "medium", "high"), weights, strict=True)
    }
    return energies, np.fft.fftshift(power)


def rms(values, weights):
    return float(np.sqrt(np.average(values**2, weights=weights))) if weights.any() else 0.0


def detail_statistics(prepared):
    core = prepared.coverage[prepared.roi]
    bands = prepared.bands
    gradient = []
    for axis in (0, 1):
        pairs = np.minimum(
            core.take(range(core.shape[axis] - 1), axis=axis),
            core.take(range(1, core.shape[axis]), axis=axis),
        )
        gradient.append(rms(np.diff(prepared.luminance, axis=axis), pairs))
    support = core > 0
    reconstruction = bands.base + bands.medium + bands.fine - prepared.luminance
    return {
        "fine_rms_y": rms(bands.fine, core),
        "medium_rms_y": rms(bands.medium, core),
        "vertical_gradient_rms_y": gradient[0],
        "horizontal_gradient_rms_y": gradient[1],
        "reconstruction_max_abs_y": float(np.max(abs(reconstruction[support]), initial=0)),
    }


def detail_energy(prepared):
    coverage = prepared.coverage[prepared.roi]
    bands = prepared.bands
    power = bands.fine**2 + bands.medium**2
    numerator = cv2.boxFilter(power * coverage, -1, (9, 9), borderType=cv2.BORDER_REFLECT)
    denominator = cv2.boxFilter(coverage, -1, (9, 9), borderType=cv2.BORDER_REFLECT)
    average = np.divide(numerator, denominator, out=np.zeros_like(power), where=denominator > 0)
    field = np.zeros(prepared.coverage.shape, dtype=np.float64)
    field[prepared.roi] = np.where(coverage > 0, average, 0)
    return field


def write_layers(folder, prepared):
    coverage = prepared.coverage
    active = coverage[prepared.roi] > 0
    bands = prepared.bands
    write_png(folder / "effective-skin.png", rgb8(coverage))
    write_png(folder / "protected-regions.png", prepared.protected.astype(np.uint8) * 255)
    for name, layer in (
        ("base", bands.base),
        ("fine-detail", bands.fine),
        ("medium-detail", bands.medium),
        ("edge-detail-weight", bands.edge_weight),
    ):
        field = np.zeros(coverage.shape, dtype=np.float64)
        if name.endswith("-detail"):
            field[prepared.roi] = np.where(active, 0.5 + layer / 0.12, 0)
        elif name == "base":
            field[prepared.roi] = np.where(active, linear_to_srgb(np.clip(layer, 0, 1)), 0)
        else:
            field[prepared.roi] = np.where(active, layer, 0)
        write_png(folder / f"{name}.png", rgb8(np.clip(field, 0.0, 1.0)))


def portrait_cases(folder, image, masks, prepared):
    crop = spectral_crop(prepared.coverage)
    source_rgb = srgb_to_linear(image)
    source_y = linear_luminance(source_rgb)
    source_c = source_rgb - source_y[..., None]
    original_energy, original_fft = spectrum(source_y[crop])
    stats = {"original": detail_statistics(prepared) | {"spectral_energy_y2": original_energy}}
    spectra, names = [original_fft], ["Original"]
    views = [rgb8(image[crop])]
    support = prepared.coverage > 0
    source_detail = detail_energy(prepared)
    additions = []
    range_for_detail = max(float(np.percentile(source_detail[support], 98)), 1e-8)
    write_png(
        folder / "original-detail-energy.png", false_color(source_detail, 0, range_for_detail)
    )
    for effect in SkinEffect:
        for step, strength in STRENGTHS.items():
            name = f"{effect.value}-{step}"
            result = apply_skin_texture(prepared, SkinTextureParams(effect, strength))
            write_png(folder / f"{name}.png", rgb8(result.image))
            diff = np.max(np.abs(result.image - image), axis=2)
            write_png(folder / f"{name}-difference.png", false_color(diff, 0, 0.06))
            analyzed = prepare_skin_texture(result.image, masks, scales=prepared.scales)
            field = detail_energy(analyzed)
            write_png(folder / f"{name}-detail-energy.png", false_color(field, 0, range_for_detail))
            pixels = srgb_to_linear(result.image)
            y = linear_luminance(pixels)
            rgb_chroma = pixels - y[..., None]
            chroma_error = np.max(np.abs(rgb_chroma - source_c), axis=-1)
            dy = y - source_y
            energies, fft = spectrum(y[crop])
            limits = asdict(result.limits) | {
                "range_limited_percent": result.limits.range_limited_percent
            }
            stats[name] = (
                detail_statistics(analyzed)
                | limits
                | {
                    "spectral_energy_y2": energies,
                    "max_encoded_change_outside_support": float(diff[~support].max(initial=0)),
                    "max_encoded_change_in_protected": float(
                        diff[prepared.protected].max(initial=0)
                    ),
                    "weighted_mean_y_shift": float(np.average(dy, weights=prepared.coverage)),
                    "max_chroma_deviation_linear_rgb": float(chroma_error[support].max(initial=0)),
                    "weighted_rms_chroma_deviation_linear_rgb": rms(
                        chroma_error, prepared.coverage
                    ),
                }
            )
            additions.append((name, rgb8(result.image[crop])))
            names.append(name)
            spectra.append(fft)
    peak = max(float(a.max()) for a in spectra)
    display_db = (-65.0, 0.0)
    images = [
        false_color(10 * np.log10(np.maximum(field / peak, 1e-20)), *display_db)
        for field in spectra
    ]
    # Repeat the original as a reference for both effect rows.
    write_png(
        folder / "spectra-shared-scale.png",
        np.vstack(
            (
                labels_grid(images[:4], names[:4]),
                labels_grid(images[:1] + images[4:], names[:1] + names[4:]),
            )
        ),
    )
    for index in (0, 3):
        row = additions[index : index + 3]
        write_png(
            folder / f"{row[0][0].split('-')[0]}-skin-zoom.png",
            labels_grid(views + [tile for _, tile in row], ["Original"] + [n for n, _ in row]),
        )
    tone = apply_skin_texture(
        prepared, SkinTextureParams(SkinEffect.REJUVENATION, 0.60, tone_lift=0.01)
    )
    write_png(folder / "rejuvenation-medium-tone-lift.png", rgb8(tone.image))
    return {
        "cases": stats,
        "effective_skin_pixels": int(support.sum()),
        "explicitly_protected_pixels_including_background": int(prepared.protected.sum()),
        "scales": asdict(prepared.scales),
        "spectral_crop_xywh": [crop[1].start, crop[0].start, 64, 64],
        "spectral_crop_mean_coverage": float(np.mean(prepared.coverage[crop])),
        "spectral_crop_minimum_coverage": float(np.min(prepared.coverage[crop])),
        "spectral_crop_protected_count": int(np.count_nonzero(prepared.protected[crop])),
        "fft_display_db_relative_to_common_peak": display_db,
        "fft_display_common_peak_y2": peak,
        "detail_energy_display_max_y2": range_for_detail,
    }


def response(sigma, frequency):
    kernel = gaussian_kernel_1d(sigma)
    n = np.arange(kernel.size) - kernel.size // 2
    return float(kernel @ np.cos(2 * np.pi * frequency * n))


def uniform_masks(shape):
    ones, zeros = (np.full(shape, value, np.float32) for value in (1, 0))
    return SegmentationMasks(
        shape,
        **{name: ones if name in ("skin", "face_oval") else zeros for name in CANONICAL_MASK_NAMES},
    )


def synthetic(folder):
    shape = (35, 280)
    yy, xx = np.indices(shape)
    masks = uniform_masks(shape)
    rows = []
    response_rows = []
    for frequency in (0.0234375, 0.09375, 0.28125):
        wave = np.cos(2 * np.pi * frequency * xx)
        y = 0.32 + 0.012 * wave
        image = gray_image(y)
        baseline = decoded_y(image)
        outputs = [rgb8(image)]
        narrow = response(1.0, frequency)
        broad = response(3.0, frequency)
        for effect in SkinEffect:
            params = SkinTextureParams(effect, 0.82)
            out = render_skin_texture(image, masks, params, scales=FIXTURE_SCALES)
            outputs.append(rgb8(out.image))
            fit = np.column_stack((np.ones(256), wave[17, 12:268]))
            a = np.linalg.lstsq(fit, baseline[17, 12:268], rcond=None)[0][1]
            b = np.linalg.lstsq(fit, decoded_y(out.image)[17, 12:268], rcond=None)[0][1]
            predicted = 1 + 0.82 * (
                (params.fine_gain - 1) * (1 - narrow) + (params.medium_gain - 1) * (narrow - broad)
            )
            response_rows.append(
                {
                    "effect": effect.value,
                    "cycles_per_pixel": frequency,
                    "predicted_gain": predicted,
                    "observed_gain": float(b / a),
                    "absolute_error": float(abs(b / a - predicted)),
                }
            )
        rows.append(
            labels_grid(
                outputs,
                [f"Input {frequency:.3f} cyc/px", "Aging", "Rejuvenation"],
                width=280,
                height=70,
            )
        )
    write_png(folder / "sinusoidal-bands.png", np.vstack(rows))

    steps = {}
    rng = np.random.default_rng(19)
    for name, field in (
        ("step", np.where(xx < 140, 0.18, 0.75)),
        ("noise", 0.37 + rng.normal(0, 0.008, shape)),
    ):
        image = gray_image(field)
        y = decoded_y(image)
        outputs = [rgb8(image)]
        stats = {"source_std_y": float(y.std())}
        bands = decompose_luminance(y, np.ones(shape), FIXTURE_SCALES)
        for effect in SkinEffect:
            params = SkinTextureParams(effect, 1)
            out = render_skin_texture(image, masks, params, scales=FIXTURE_SCALES)
            observed = decoded_y(out.image)
            outputs.append(rgb8(out.image))
            # Unguarded reference keeps the same gain and increment cap.
            unguarded = y + np.clip(
                (params.fine_gain - 1) * bands.fine + (params.medium_gain - 1) * bands.medium,
                -0.045,
                0.045,
            )
            stats[effect.value] = {
                "std_ratio": float(observed.std() / y.std()),
                "edge_gradient_ratio": float(
                    np.max(abs(np.diff(observed, axis=1))) / np.max(abs(np.diff(y, axis=1)))
                ),
                "overshoot_y": max(0.0, float(observed.max() - y.max())),
                "undershoot_y": max(0.0, float(y.min() - observed.min())),
                "unguarded_max_abs_halo_y": float(np.max(abs((unguarded - y)[:, 131:149]))),
                "guarded_max_abs_change_y": float(np.max(abs(observed - y))),
            }
        write_png(
            folder / f"{name}.png",
            labels_grid(outputs, ["Input", "Aging", "Rejuvenation"], width=280, height=90),
        )
        steps[name] = stats
    impulse = (xx == 140) & (yy == 17)
    bands = decompose_luminance(impulse, np.ones(shape), FIXTURE_SCALES)
    k = gaussian_kernel_1d(3)
    impulse_error = float(np.max(abs(bands.base[8:27, 131:150] - np.outer(k, k))))
    return {
        "sinusoids": response_rows,
        "step_and_noise": steps,
        "medium_gaussian_impulse_max_abs_error": impulse_error,
    }


def benchmark(image, masks, prepared, effect, iterations):
    result = {}
    params = SkinTextureParams(effect, 0.6)
    for mode in ("fresh", "reused_decomposition"):
        samples = {}
        for iteration in range(iterations + 5):
            stages = {}
            start = perf_counter_ns()
            if mode == "fresh":
                render_skin_texture(image, masks, params, timings_ns=stages)
            else:
                apply_skin_texture(prepared, params, timings_ns=stages)
            stages["total"] = perf_counter_ns() - start
            if iteration >= 5:
                for name, value in stages.items():
                    samples.setdefault(name, []).append(value / 1e6)
        result[mode] = {
            key: {
                "median_ms": float(np.median(values)),
                "p95_ms": float(np.percentile(values, 95)),
                "raw_samples_ms": values,
            }
            for key, values in samples.items()
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=100)
    args = parser.parse_args()
    if args.output_dir.exists() or args.iterations < 100:
        parser.error("Use a new output directory and at least 100 warm iterations.")
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    image = load_image("sample.png", max_dimension=800)
    with ClassicalHaarGeometryProvider() as provider:
        face = provider.detect(image)
    if face is None:
        raise RuntimeError("Haar found no face on the bundled sample.")
    masks = ClassicalSegmentationProvider().segment(image, face)
    prepared = prepare_skin_texture(image, masks)
    if prepared.roi is None:
        raise RuntimeError("Empty effective skin coverage on the bundled sample.")
    args.output_dir.mkdir(parents=True)
    synthetic_dir = args.output_dir / "synthetic"
    synthetic_dir.mkdir()
    write_png(args.output_dir / "original.png", rgb8(image))
    write_layers(args.output_dir, prepared)
    report = {
        "image": "sample.png",
        "image_shape_hwc": image.shape,
        "provider": face.provider_name,
        "processor": platform.processor(),
        "platform": platform.platform(),
        "logical_cpus": os.cpu_count(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "opencv_threads": cv2.getNumThreads(),
        "thread_env": {
            k: os.environ.get(k)
            for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        },
        "warm_iterations": args.iterations,
        "discarded_warmups": 5,
        "portrait": portrait_cases(args.output_dir, image, masks, prepared),
        "synthetic": synthetic(synthetic_dir),
        "benchmark_ms": {
            effect.value: benchmark(image, masks, prepared, effect, args.iterations)
            for effect in SkinEffect
        },
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(f"Saved local Batch 4 evidence to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
