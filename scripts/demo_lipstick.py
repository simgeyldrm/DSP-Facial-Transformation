"""Render local lipstick comparisons and measure effect-only CPU latency."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from dsp_facial_studio.core.image_io import load_image
from dsp_facial_studio.effects import LipstickParams, LipstickResult, render_lipstick
from dsp_facial_studio.effects.color import cie_lightness, linear_luminance, srgb_to_linear
from dsp_facial_studio.effects.makeup import MOUTH_CORE_THRESHOLD
from dsp_facial_studio.vision import (
    ClassicalHaarGeometryProvider,
    ClassicalSegmentationProvider,
    ManualGeometryProvider,
    OnnxFaceLandmarkerProvider,
)
from dsp_facial_studio.vision.contracts import mask_support_slices

CLASSIC_RED = (0.72, 0.10, 0.15)
VARIANTS = {
    "red-low": LipstickParams(CLASSIC_RED, 0.25),
    "red-medium": LipstickParams(CLASSIC_RED, 0.60),
    "red-high": LipstickParams(CLASSIC_RED),
    "burgundy": LipstickParams((0.42, 0.06, 0.14), 0.75),
    "coral": LipstickParams((0.93, 0.42, 0.36), 0.75),
}


def lightness(image: np.ndarray) -> np.ndarray:
    return cie_lightness(linear_luminance(srgb_to_linear(image)))


def effect_metrics(
    image: np.ndarray, result: LipstickResult, source_l: np.ndarray, mouth_core: np.ndarray
) -> tuple[dict, np.ndarray, np.ndarray]:
    support = result.effective_mask > 0.0
    affected = int(np.count_nonzero(support))
    spatial_diff = np.max(np.abs(result.image - image), axis=-1)
    rendered_l = lightness(result.image)
    lightness_diff = np.abs(rendered_l - source_l)
    gradient_before, gradient_after = [], []
    for mask, before, after in (
        (support, source_l, rendered_l),
        (support.T, source_l.T, rendered_l.T),
    ):
        pairs = mask[:, 1:] & mask[:, :-1]
        gradient_before.append(np.diff(before, axis=1)[pairs])
        gradient_after.append(np.diff(after, axis=1)[pairs])
    before_values = np.concatenate(gradient_before)
    after_values = np.concatenate(gradient_after)
    rms_before = float(np.sqrt(np.mean(before_values**2))) if before_values.size else None
    rms_after = float(np.sqrt(np.mean(after_values**2))) if after_values.size else None
    return (
        {
            "affected_pixels": affected,
            "max_encoded_rgb_change_outside_support": float(spatial_diff[~support].max(initial=0)),
            "excluded_mouth_core_pixels": int(np.count_nonzero(mouth_core)),
            "max_encoded_rgb_change_mouth_core": float(spatial_diff[mouth_core].max())
            if mouth_core.any()
            else None,
            "lightness_error_active_max": float(lightness_diff[support].max())
            if affected
            else None,
            "lightness_error_active_p95": float(np.percentile(lightness_diff[support], 95))
            if affected
            else None,
            "lightness_gradient_support_pairs": int(before_values.size),
            "lightness_gradient_rms_before": rms_before,
            "lightness_gradient_rms_after": rms_after,
            "lightness_gradient_max_error": float(np.abs(after_values - before_values).max())
            if before_values.size
            else None,
            "gamut_limited_pixels": result.gamut_limited_pixels,
            "gamut_limited_fraction": result.gamut_limited_pixels / affected if affected else None,
        },
        spatial_diff,
        lightness_diff,
    )


def write_png(path: Path, pixels: np.ndarray) -> None:
    if pixels.ndim == 3:
        pixels = cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".png", pixels)
    if not ok:
        raise OSError(f"Failed to encode {path.name}.")
    path.write_bytes(encoded.tobytes())


def rgb8(image: np.ndarray) -> np.ndarray:
    return np.rint(image * 255.0).astype(np.uint8)


def scaled_difference(diff: np.ndarray) -> tuple[np.ndarray, float]:
    maximum = float(diff.max(initial=0))
    if maximum == 0.0:
        return np.zeros(diff.shape, dtype=np.uint16), maximum
    return np.rint(diff / maximum * 65535.0).astype(np.uint16), maximum


def zoom_grid(views: list[tuple[str, np.ndarray]], mask: np.ndarray, chin_y: float) -> np.ndarray:
    bounds = mask_support_slices(mask, pad=22)
    if bounds is None:
        raise ValueError(
            "No effective lip pixels. Choose a supported image or adjust the manual box."
        )
    y, x = bounds
    bottom = min(mask.shape[0], max(y.stop, round(chin_y) + 8))
    zooms = []
    for label, image in views:
        crop = rgb8(image[y.start : bottom, x])
        scale = min(300 / crop.shape[1], 280 / crop.shape[0])
        size = (max(1, round(crop.shape[1] * scale)), max(1, round(crop.shape[0] * scale)))
        resized = cv2.resize(crop, size, interpolation=cv2.INTER_LINEAR)
        panel = np.full((316, 310, 3), 26, dtype=np.uint8)
        left = (panel.shape[1] - size[0]) // 2
        top = (280 - size[1]) // 2
        panel[top : top + size[1], left : left + size[0]] = resized
        cv2.putText(
            panel,
            label,
            (10, 303),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )
        zooms.append(panel)
    return np.vstack((np.hstack(zooms[:3]), np.hstack(zooms[3:])))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=Path("sample.jpg"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/phase3-batch1-lipstick"))
    parser.add_argument("--provider", choices=("haar", "manual", "onnx"), default="haar")
    parser.add_argument("--manual-box", nargs=4, type=float, metavar=("X", "Y", "W", "H"))
    parser.add_argument("--iterations", type=int, default=100)
    args = parser.parse_args()
    if args.iterations <= 0 or args.output_dir.exists():
        parser.error("Use a positive iteration count and a new output directory.")
    if args.provider == "manual" and args.manual_box is None:
        parser.error("Manual geometry requires --manual-box in the resized image coordinates.")
    if args.provider != "manual" and args.manual_box is not None:
        parser.error("--manual-box is only used with --provider manual.")

    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    image = load_image(args.image, max_dimension=800)
    if args.provider == "manual":
        provider = ManualGeometryProvider(tuple(args.manual_box))
    elif args.provider == "onnx":
        provider = OnnxFaceLandmarkerProvider(allow_download=False)
    else:
        provider = ClassicalHaarGeometryProvider()
    with provider:
        start = perf_counter_ns()
        geometry = provider.detect(image)
        detection_ms = (perf_counter_ns() - start) / 1e6
    if geometry is None:
        parser.error("No face detected. Try --provider manual with a box around the face.")
    segmenter = ClassicalSegmentationProvider()
    start = perf_counter_ns()
    masks = segmenter.segment(image, geometry)
    segmentation_ms = (perf_counter_ns() - start) / 1e6

    params = VARIANTS["red-high"]
    start = perf_counter_ns()
    high = render_lipstick(image, masks, params)
    cold_ms = (perf_counter_ns() - start) / 1e6
    for _ in range(5):
        render_lipstick(image, masks, params)
    samples = []
    for _ in range(args.iterations):
        start = perf_counter_ns()
        render_lipstick(image, masks, params)
        samples.append((perf_counter_ns() - start) / 1e6)

    results = {
        name: high if name == "red-high" else render_lipstick(image, masks, params)
        for name, params in VARIANTS.items()
    }
    cards = zoom_grid(
        [("Original", image)]
        + [(name.replace("-", " ").title(), res.image) for name, res in results.items()],
        high.effective_mask,
        geometry.landmarks["chin"][1],
    )
    source_l = lightness(image)
    mouth_core = masks.inner_mouth_exclusion >= MOUTH_CORE_THRESHOLD
    variants = {}
    for name, result in results.items():
        metrics, spatial, lightness_diff = effect_metrics(image, result, source_l, mouth_core)
        variants[name] = {
            "intensity": VARIANTS[name].intensity,
            "target_srgb": VARIANTS[name].target_rgb,
            **metrics,
        }
        if name == "red-high":
            spatial_png, spatial_max = scaled_difference(spatial)
            lightness_png, lightness_max = scaled_difference(lightness_diff)

    args.output_dir.mkdir(parents=True)
    for name, result in results.items():
        write_png(args.output_dir / f"{name}.png", rgb8(result.image))
    write_png(args.output_dir / "original.png", rgb8(image))
    alpha_png = np.rint(high.effective_mask * 65535.0).astype(np.uint16)
    write_png(args.output_dir / "effective-lip-mask.png", alpha_png)
    write_png(args.output_dir / "lip-region-zoom.png", cards)
    write_png(args.output_dir / "spatial-difference.png", spatial_png)
    write_png(args.output_dir / "lightness-difference.png", lightness_png)

    report = {
        "image": args.image.name,
        "image_shape_hwc": list(image.shape),
        "provider": geometry.provider_name,
        "geometry_warnings": geometry.warnings,
        "mouth_core_threshold": MOUTH_CORE_THRESHOLD,
        "timing": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "opencv": cv2.__version__,
            "opencv_threads": cv2.getNumThreads(),
            "detection_ms_once": detection_ms,
            "segmentation_ms_once": segmentation_ms,
            "red_high_effect_first_ms": cold_ms,
            "discarded_effect_warmups": 5,
            "red_high_effect_warm_samples_ms": samples,
            "red_high_effect_warm_median_ms": float(np.median(samples)),
            "red_high_effect_warm_p95_ms": float(np.percentile(samples, 95)),
        },
        "red_high_difference_png_scaling": {
            "spatial_65535_means_encoded_rgb_error": spatial_max,
            "lightness_65535_means_absolute_delta_l_star": lightness_max,
        },
        "variants": variants,
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Saved five lipstick variants, diagnostics, and raw timing to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
