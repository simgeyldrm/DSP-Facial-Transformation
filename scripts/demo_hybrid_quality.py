"""Offline CPU A/B measurements and contact sheet for the hybrid quality prototype."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from demo_live import COMBINED, POLICY, affine, frames_for, snapshot
from validate_phase2 import read_reference_mask

from dsp_facial_studio.core.image_io import load_image
from dsp_facial_studio.effects.catalog import get_preset
from dsp_facial_studio.effects.color import linear_luminance, srgb_to_linear
from dsp_facial_studio.effects.hair import render_hair_tint, render_natural_hair_tint
from dsp_facial_studio.live_analysis import LiveAnalyzer, hybrid_live_analyzer, project_analysis
from dsp_facial_studio.live_session import LiveRenderer
from dsp_facial_studio.vision import ClassicalHaarGeometryProvider, ClassicalSegmentationProvider
from dsp_facial_studio.vision.evaluation import evaluate_mask_against_reference
from dsp_facial_studio.vision.model_registry import sha256_file
from dsp_facial_studio.vision.selfie_segmentation import HybridHairSegmentationProvider


def replay(rgb, make_analyzer):
    renderer = LiveRenderer()
    analyzer = make_analyzer()
    try:
        base = analyzer.analyze(snapshot(rgb, 0, 0.0), True)
        if base.geometry is None:
            raise RuntimeError("The reference portrait requires a detected face.")
        white = np.full_like(rgb, 0.91)
        no_face = analyzer.analyze(snapshot(white, 4, 0.22), True)
        recovered = analyzer.analyze(snapshot(rgb, 11, 0.66), True)
        cases = {
            **{
                f"accepted_fixture_{i}": (image, base, i / 30)
                for i, image in enumerate(frames_for(rgb))
            },
            "roll_8": (affine(rgb, angle=8)[0], base, 0.08),
            "roll_18": (affine(rgb, angle=18)[0], base, 0.08),
            "shift_40": (affine(rgb, shift=(40, 0))[0], base, 0.08),
            "dim": (rgb * 0.45, base, 0.08),
            "blank": (white, base, 0.08),
            "no_face": (white, no_face, 0.25),
            "expired": (rgb, base, 0.62),
            "tracking_failure": (rgb, replace(base, features=base.features[:0]), 0.26),
            "recovered": (rgb, recovered, 0.69),
        }
        cases = {
            **cases,
            "shear": (
                cv2.warpAffine(
                    rgb,
                    np.array([[1.0, 0.16, -0.08 * rgb.shape[0]], [0.0, 1.0, 0.0]]),
                    rgb.shape[1::-1],
                    borderMode=cv2.BORDER_REFLECT,
                ),
                base,
                0.08,
            ),
        }
        report = {}
        for i, (label, (image, key, stamp)) in enumerate(cases.items(), 20):
            frame = snapshot(image, i, stamp)
            projected = project_analysis(key, frame, POLICY)
            result, support, _, applied = renderer.render(frame, COMBINED, projected)
            outside_exact = bool(np.array_equal(result[~support], frame.rgb[~support]))
            if not outside_exact or (not projected.valid and applied):
                raise AssertionError(f"Unexpected render support in {label}.")
            report[label] = {
                "reuse_accepted": projected.valid,
                "reason": projected.reason,
                "applied": list(applied),
                "outside_support_exact": outside_exact,
                "fresh_detection": analyzer.analyze(frame, False).geometry is not None,
            }
        return {"provider": base.geometry.provider_name, "cases": report}
    finally:
        analyzer.close()


def measure_pair(calls, iterations):
    samples = {name: [] for name in calls}
    for i in range(iterations + 2):
        ordered = tuple(calls.items())
        if i % 2:
            ordered = ordered[::-1]
        for name, call in ordered:
            start = perf_counter()
            call()
            if i >= 2:
                samples[name].append((perf_counter() - start) * 1000)
    return {
        name: {
            "median_ms": float(np.median(row)),
            "p95_ms": float(np.percentile(row, 95)),
            "samples_ms": row,
        }
        for name, row in samples.items()
    }


def texture_measurement(before, after, interior):
    def detail(rgb):
        y = linear_luminance(srgb_to_linear(rgb))
        return (y - cv2.GaussianBlur(y, (0, 0), 1.0))[interior]

    source, tinted = detail(before), detail(after)
    if not source.size or source.std() == 0.0:
        return None
    return float(tinted.std() / source.std())


def contact_sheet(folder, source, baseline, hybrid, results, preset):
    def overlay(mask):
        coverage = 0.40 * mask[:, :, None]
        return source * (1.0 - coverage) + np.array([0.09, 0.85, 0.96]) * coverage

    def panel(title, rgb):
        scaled = cv2.resize(rgb, (320, round(rgb.shape[0] * 320 / rgb.shape[1])))
        pixels = np.rint(np.clip(scaled, 0, 1) * 255).astype(np.uint8)
        canvas = cv2.copyMakeBorder(pixels, 32, 1, 1, 1, cv2.BORDER_CONSTANT, value=(24, 24, 24))
        cv2.putText(
            canvas, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.51, (240,) * 3, 1, cv2.LINE_AA
        )
        return canvas

    fixed, hybrid_fixed, natural = results
    tiles = (
        ("Source", source),
        ("Classical mask", overlay(baseline)),
        ("Hybrid mask", overlay(hybrid)),
        ("White both / red CV / cyan hybrid", np.stack((baseline, hybrid, hybrid), axis=-1)),
        (preset, source),
        ("Classical mask / fixed luminance", fixed.image),
        ("Hybrid mask / fixed luminance", hybrid_fixed.image),
        ("Hybrid mask / natural DSP", natural.image),
    )
    panels = [panel(label, pixels) for label, pixels in tiles]
    path = folder / "hair-comparison.png"
    if not cv2.imwrite(
        str(path), np.vstack((np.hstack(panels[:4]), np.hstack(panels[4:])))[:, :, ::-1]
    ):
        raise OSError(f"Could not write {path}.")


def annotation_scores(manifest, source, image, masks):
    record = json.loads(manifest.read_text(encoding="utf-8"))
    if (
        record["image_shape_hw"] != list(image.shape[:2])
        or record.get("image_sha256") != sha256_file(source)
        or not record.get("provenance")
    ):
        raise ValueError("Reference must match the source hash and working dimensions.")
    hair = read_reference_mask(manifest.parent / record["masks"]["hair"], image.shape[:2])
    planes = {
        key: read_reference_mask(manifest.parent / value, image.shape[:2]) >= 0.5
        for key, value in record.get("auxiliary_masks", {}).items()
        if key in {"scalp", "background"}
    }
    return {
        name: {
            **asdict(evaluate_mask_against_reference(mask, hair)),
            **{f"{key}_soft_alpha_sum": float(mask[plane].sum()) for key, plane in planes.items()},
        }
        for name, mask in masks.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=Path, default=Path("sample.jpg"))
    parser.add_argument("--output", type=Path, default=Path("results/phase4f1"))
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--preset", default="hair.honey-blonde")
    parser.add_argument("--max-dimension", type=int, default=480)
    parser.add_argument("--iterations", type=int, default=12)
    args = parser.parse_args()
    if args.iterations < 2:
        parser.error("--iterations must be at least two")

    cv2.setNumThreads(1)
    image = load_image(args.sample, max_dimension=args.max_dimension)
    with ClassicalHaarGeometryProvider() as detector:
        geometry = detector.detect(image)
    if geometry is None:
        raise SystemExit("The comparison image needs detectable Haar geometry.")

    classical, hybrid = ClassicalSegmentationProvider(), HybridHairSegmentationProvider()
    try:
        baseline, proposed = classical.segment(image, geometry), hybrid.segment(image, geometry)
        if fallback := proposed.metadata.get("segmentation_fallback"):
            raise SystemExit(fallback)
        protection = hybrid.hair_coverage(image, geometry)
        masks = {"classical": baseline.hair, "hybrid": proposed.hair}
        preset = get_preset(args.preset)
        params = preset.parameters(1.0)
        color_calls = {
            "classical_fixed": lambda: render_hair_tint(image, baseline, params),
            "hybrid_fixed": lambda: render_hair_tint(image, proposed, params),
            "hybrid_natural": lambda: render_natural_hair_tint(image, proposed, params),
        }
        results = {name: call() for name, call in color_calls.items()}
        interior = cv2.erode(
            np.logical_and.reduce(
                [item.effective_mask >= 0.80 for item in results.values()]
            ).astype(np.uint8),
            np.ones((7, 7), np.uint8),
        ).astype(bool)
        report = {
            "image_shape": list(image.shape),
            "iterations_per_stage": args.iterations,
            "opencv_threads": cv2.getNumThreads(),
            "preset": preset.identifier,
            "independent_annotation_scores": (
                annotation_scores(args.reference, args.sample, image, masks)
                if args.reference is not None
                else None
            ),
            "mask_proxies": {
                name: {
                    "hair_pixels_alpha_ge_half": int((mask >= 0.5).sum()),
                    "hair_soft_alpha_sum": float(mask.sum()),
                    "model_confident_skin_scalp_proxy_alpha_sum": float(
                        mask[protection.protected_skin].sum()
                    ),
                    "model_confident_background_proxy_alpha_sum": float(
                        mask[protection.protected_background].sum()
                    ),
                    "classical_face_skin_proxy_alpha_sum": float(mask[baseline.skin >= 0.5].sum()),
                }
                for name, mask in masks.items()
            },
            "color": {
                name: {
                    "outside_support_exact": bool(
                        np.array_equal(
                            result.image[result.effective_mask == 0],
                            image[result.effective_mask == 0],
                        )
                    ),
                    "common_interior_detail_std_ratio": texture_measurement(
                        image, result.image, interior
                    ),
                    "common_interior_mean_linear_luma_shift": (
                        float(
                            np.mean(
                                linear_luminance(srgb_to_linear(result.image[interior]))
                                - linear_luminance(srgb_to_linear(image[interior]))
                            )
                        )
                        if interior.any()
                        else None
                    ),
                    "gamut_guard_pixels": result.gamut_limited_pixels,
                }
                for name, result in results.items()
            },
            "common_interior_pixels": int(interior.sum()),
            "warm_segmentation": measure_pair(
                {
                    "classical": lambda: classical.segment(image, geometry),
                    "hybrid": lambda: hybrid.segment(image, geometry),
                },
                args.iterations,
            ),
            "warm_recolor": measure_pair(color_calls, args.iterations),
            "motion_replay": {
                "classical": replay(image, LiveAnalyzer),
                "hybrid": replay(image, hybrid_live_analyzer),
            },
        }
        if not all(item["outside_support_exact"] for item in report["color"].values()):
            raise AssertionError("Recoloring modified pixels outside support.")
        args.output.mkdir(parents=True, exist_ok=True)
        contact_sheet(
            args.output, image, baseline.hair, proposed.hair, results.values(), preset.display_name
        )
        (args.output / "quality.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        print(f"Saved {args.output / 'hair-comparison.png'} and {args.output / 'quality.json'}.")
    finally:
        hybrid.close()


if __name__ == "__main__":
    main()
