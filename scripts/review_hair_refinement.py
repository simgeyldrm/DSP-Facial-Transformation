"""Compare the accepted Phase 4F.1 prototype and refined hair rendering offline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from dsp_facial_studio.core.image_io import load_image
from dsp_facial_studio.effects.catalog import get_preset
from dsp_facial_studio.effects.color import linear_luminance, srgb_to_linear
from dsp_facial_studio.effects.hair import render_hair_tint, render_natural_hair_tint
from dsp_facial_studio.vision import ClassicalHaarGeometryProvider, ClassicalSegmentationProvider
from dsp_facial_studio.vision.model_registry import sha256_file
from dsp_facial_studio.vision.selfie_segmentation import HybridHairSegmentationProvider

PRESETS = ("honey-blonde", "copper", "black", "silver")


def inspection_regions(shape, box):
    """Raster inspection windows relative to the face box, for proxy sums only."""
    x, y, w, h = box
    row, col = np.ogrid[: shape[0], : shape[1]]

    def window(a, b, c, d):
        return (col >= x + a * w) & (col < x + c * w) & (row >= y + b * h) & (row < y + d * h)

    return {
        "central_part": window(0.44, -0.34, 0.56, -0.02),
        "forehead": window(0.22, 0.01, 0.78, 0.26),
        "viewer_left_ear": window(-0.10, 0.32, 0.12, 0.64),
        "viewer_right_ear": window(0.88, 0.32, 1.10, 0.64),
        "viewer_left_cheek": window(0.13, 0.47, 0.37, 0.71),
        "viewer_right_cheek": window(0.63, 0.47, 0.87, 0.71),
    }


def measure_color(source, old, new, common):
    y0 = linear_luminance(srgb_to_linear(source))

    def luminance_stats(rgb):
        y = linear_luminance(srgb_to_linear(rgb))
        plane = y[common]
        detail = (y - cv2.GaussianBlur(y, (0, 0), 1.0))[common]
        return {
            "luminance_p10_p50_p90": np.quantile(plane, [0.1, 0.5, 0.9]).tolist(),
            "mean_linear_luminance_delta": float(np.mean(plane - y0[common])),
            "detail_std": float(detail.std()),
        }

    return {
        name: luminance_stats(rgb)
        for name, rgb in (("source", source), ("before", old), ("refined", new))
    }


def save_sheet(path, source, raw, effective, prior, before, after):
    def overlay(mask, color):
        alpha = 0.48 * mask[..., None]
        return source * (1 - alpha) + np.asarray(color) * alpha

    def panel(label, rgb):
        raster = cv2.resize(rgb, (250, round(rgb.shape[0] * 250 / rgb.shape[1])))
        pixels = np.rint(np.clip(raster, 0, 1) * 255).astype(np.uint8)
        panel = cv2.copyMakeBorder(pixels, 28, 1, 1, 1, cv2.BORDER_CONSTANT, value=(22, 22, 22))
        cv2.putText(
            panel, label, (7, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (239,) * 3, 1, cv2.LINE_AA
        )
        return panel

    cyan = (0.06, 0.86, 1.0)
    first = [
        panel("Source", source),
        panel("Raw hair probability", overlay(raw, cyan)),
        panel("Final render alpha", overlay(effective, cyan)),
        panel(
            "Alpha removed from prior", overlay(np.clip(prior - effective, 0, 1), (1, 0.25, 0.1))
        ),
    ]
    presets = []
    for preset in PRESETS:
        label = get_preset(f"hair.{preset}").display_name
        presets.extend(
            [panel(f"{label} / before", before[preset]), panel(f"{label} / refined", after[preset])]
        )
    sheet = np.vstack([np.hstack(row) for row in (first, presets[:4], presets[4:])])
    if not cv2.imwrite(str(path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR)):
        raise OSError(f"Could not write {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=Path, default=Path("sample.png"))
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/phase4f1-refinement"))
    parser.add_argument("--max-dimension", type=int, default=480)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    image = load_image(args.sample, max_dimension=args.max_dimension)
    with np.load(args.before, allow_pickle=False) as archive:
        before = dict(archive)
    if not np.array_equal(before["source"], image):
        raise ValueError("Before raster must match the current decoded source exactly.")
    with ClassicalHaarGeometryProvider() as detector:
        geometry = detector.detect(image)
    if geometry is None:
        raise ValueError("Comparison requires a Haar face detection.")
    provider = HybridHairSegmentationProvider()
    try:
        classical = ClassicalSegmentationProvider().segment(image, geometry)
        coverage = provider.hair_coverage(image, geometry)
        masks = provider.segment(image, geometry)
    finally:
        provider.close()
    if masks.metadata.get("provider_name") != provider.name:
        raise RuntimeError("This comparison requires the pinned multiclass provider.")

    params = {preset: get_preset(f"hair.{preset}").parameters(1.0) for preset in PRESETS}
    renders = {preset: render_natural_hair_tint(image, masks, p) for preset, p in params.items()}
    final_alpha = renders["honey-blonde"].effective_mask
    exact = {
        label: bool(
            np.array_equal(
                result.image[result.effective_mask == 0], image[result.effective_mask == 0]
            )
        )
        for label, result in renders.items()
    }
    classic = render_hair_tint(image, classical, params["honey-blonde"])
    baseline_exact = bool(np.array_equal(classic.image, before["classical"]))
    if not all(exact.values()) or not baseline_exact:
        raise AssertionError("Image support or classical baseline changed unexpectedly.")
    common = cv2.erode(
        ((final_alpha >= 0.80) & (before["effective"] >= 0.80)).astype(np.uint8),
        np.ones((7, 7), np.uint8),
    ).astype(bool)
    if not common.any():
        raise ValueError("No common high-coverage interior to measure.")
    regions = inspection_regions(image.shape[:2], geometry.bbox)
    regions["strong_part_guard_proxy"] = coverage.part_protection >= 0.98
    regions["semantic_skin_proxy"] = coverage.protected_skin
    regions["classical_skin_core"] = masks.skin >= 0.5
    planes = {
        "raw_probability": coverage.raw_hair,
        "refined_segmentation": masks.hair,
        "previous_effective_alpha": before["effective"],
        "final_effective_alpha": final_alpha,
    }
    evidence = {
        "source_sha256": sha256_file(args.sample),
        "before_sha256": sha256_file(args.before),
        "dimensions_h_w": list(image.shape[:2]),
        "off_support_exact": exact,
        "classical_before_pixels_exact": baseline_exact,
        "common_interior_count": int(common.sum()),
        "region_proxies": {
            name: {
                "pixels": int(region.sum()),
                **{
                    key: float(plane[region].sum(dtype=np.float64)) for key, plane in planes.items()
                },
            }
            for name, region in regions.items()
        },
        "preset_luma": {
            label: measure_color(image, before[label], result.image, common)
            for label, result in renders.items()
        },
    }
    args.output.mkdir(parents=True, exist_ok=True)
    save_sheet(
        args.output / "hair-contact-sheet.png",
        image,
        coverage.raw_hair,
        final_alpha,
        before["effective"],
        before,
        {label: result.image for label, result in renders.items()},
    )
    (args.output / "hair-refinement.json").write_text(
        json.dumps(evidence, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
