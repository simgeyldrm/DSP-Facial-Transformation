"""Compare the reviewed 4F.6 hair snapshot with the targeted correction."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from review_advanced_hair import PRESETS, image_cell, marked_means, residual_energy

from dsp_facial_studio.core.image_io import load_image
from dsp_facial_studio.effects.catalog import get_preset
from dsp_facial_studio.effects.contracts import TintParams
from dsp_facial_studio.effects.hair import render_multiscale_hair_tint
from dsp_facial_studio.vision import ClassicalSegmentationProvider, OnnxFaceLandmarkerProvider
from dsp_facial_studio.vision.compute import ComputeConfig
from dsp_facial_studio.vision.hair_segmenter import HairSegmenter, hair_probability
from dsp_facial_studio.vision.model_registry import sha256_file
from dsp_facial_studio.vision.selfie_segmentation import (
    SelfieMulticlass,
    class_probabilities,
    refine_hair,
)

MASKS = (
    "hair_512",
    "hair_256",
    "skin_probability_256",
    "skin_guard",
    "old_unguided",
    "old_guided",
    "new_unguided",
    "new_guided",
    "old_part_guard",
    "new_part_guard",
    "eyes",
    "eyebrows",
    "classical_skin",
    "old_render_alpha",
    "new_render_alpha",
)
# Source-coordinate spot checks, separate from the frozen evaluation polygons.
COPPER_SPOTS = {
    "covered_brow": (134, 270, 159, 284),
    "covered_eye_corner": (142, 313, 155, 325),
    "visible_eye": (172, 320, 183, 330),
    "visible_brow": (182, 269, 193, 283),
}


def load_baseline(directory, manifest):
    def module(filename, path):
        source = directory / filename
        data = source.read_bytes().replace(b"\r\n", b"\n")
        digest = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        if digest != manifest["blobs"][path]:
            raise ValueError(f"Baseline hash mismatch for {filename}.")
        spec = importlib.util.spec_from_file_location(f"baseline_{source.stem}", source)
        loaded = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = loaded
        spec.loader.exec_module(loaded)
        return loaded

    return (
        module("selfie_segmentation.py", "src/dsp_facial_studio/vision/selfie_segmentation.py"),
        module("hair.py", "src/dsp_facial_studio/effects/hair.py"),
    )


def source_image(path):
    image = load_image(path, max_dimension=640)
    if path.stem == "side-part":
        h, w = image.shape[:2]
        return image[int(0.035 * h) : int(0.275 * h), int(0.34 * w) : int(0.66 * w)].copy()
    return image


def effect_masks(classical, coverage):
    return type(classical)(
        classical.image_shape,
        **{**classical.as_dict(), "hair": coverage.alpha},
        metadata={**classical.metadata, "hair_skin_override": coverage.skin_override},
    )


def vitmatte_session(path):
    import onnxruntime as ort

    if sha256_file(path) != "bf28d2e0be2c073286e88d60ad649d7123da2749a2d99133fd1098d5887e0225":
        raise ValueError("ViTMatte export hash mismatch.")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    assert [node.name for node in session.get_inputs()] == ["pixel_values"]
    assert [node.name for node in session.get_outputs()] == ["alphas"]
    return session


def compare_vitmatte(session, image, unguided, classical, preset):
    h, w = image.shape[:2]
    # The same fused evidence and hard guards define the trimap. Test edge
    # refinement within support without inventing a separate scalp annotation.
    background = unguided.alpha == 0
    core = cv2.erode((unguided.alpha >= 0.98).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    trimap = np.where(background, 0, np.where(core, 1, 128 / 255)).astype(np.float32)
    chw = np.concatenate((2 * image - 1, trimap[..., None]), axis=2).transpose(2, 0, 1)
    tensor = np.pad(chw, ((0, 0), (0, -h % 32), (0, -w % 32)))[None].copy(order="C")
    [raw] = session.run(["alphas"], {"pixel_values": tensor})
    assert raw.shape == (1, 1, *tensor.shape[-2:]) and np.isfinite(raw).all()
    alpha = np.clip(raw[0, 0, :h, :w], 0, 1).copy()
    alpha[background], alpha[core] = 0, 1
    masks = effect_masks(classical, replace(unguided, alpha=alpha))
    return render_multiscale_hair_tint(
        image, masks, TintParams(get_preset(preset).target_rgb, 0.85)
    )


def compare_presets(image, old, new, cuda, old_render):
    report, examples = {}, {}
    for preset in PRESETS:
        params = TintParams(get_preset(preset).target_rgb, 0.85)
        before = old_render(image, old, params)
        after = render_multiscale_hair_tint(image, new, params)
        gpu = render_multiscale_hair_tint(image, cuda, params)
        for output in (after, gpu):
            outside = output.effective_mask == 0
            np.testing.assert_array_equal(output.image[outside], image[outside])
        stable = (before.effective_mask > 0.72) & (after.effective_mask > 0.72)
        common = cv2.erode(stable.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        texture = None
        if common.any():
            texture = []
            for sigma in (1, 3):
                source = max(residual_energy(image, common, sigma), 1e-9)
                texture.append(
                    [residual_energy(r.image, common, sigma) / source for r in (before, after)]
                )
        rgb_delta = float(np.max(abs(after.image - gpu.image)))
        assert rgb_delta < 1 / 255, (preset, rgb_delta)
        report[preset] = {
            "texture_ratio_sigma_1_and_3": texture,
            "texture_pixels": int(common.sum()),
            "off_support_bitwise_cpu_cuda": True,
            "cpu_cuda_rgb_max": rgb_delta,
        }
        examples[preset] = (before, after)
    return report, examples


def measure_case(image, face, predictions, baseline, classical, preset, vitmatte):
    coarse, detail, coarse_cuda, detail_cuda = predictions
    old = baseline[0].refine_hair(image, coarse, face.bbox, detail=detail)
    updated = refine_hair(image, coarse, face.bbox, detail=detail)
    unguided = refine_hair(image, coarse, face.bbox, detail=detail, guided=False)
    cuda = refine_hair(image, coarse_cuda, face.bbox, detail=detail_cuda)
    results, examples = compare_presets(
        image,
        effect_masks(classical, old),
        effect_masks(classical, updated),
        effect_masks(classical, cuda),
        baseline[1].render_multiscale_hair_tint,
    )
    before, after = examples[preset]
    target = image.shape[:2][::-1]
    probs = cv2.resize(coarse[0], target)
    layers = dict(
        zip(
            MASKS,
            (
                cv2.resize(detail, target),
                probs[..., 1],
                probs[..., 2] + probs[..., 3],
                updated.skin_guard,
                baseline[0]
                .refine_hair(image, coarse, face.bbox, detail=detail, guided=False)
                .alpha,
                old.alpha,
                unguided.alpha,
                updated.alpha,
                old.part_protection,
                updated.part_protection,
                classical.eyes,
                classical.eyebrows,
                classical.skin,
                before.effective_mask,
                after.effective_mask,
            ),
            strict=True,
        )
    )
    if vitmatte is not None:
        matte = compare_vitmatte(vitmatte, image, unguided, classical, preset)
        layers["vitmatte_render_alpha"] = matte.effective_mask
    info = {
        "presets": results,
        "alpha_at_least_half_pixels": [
            int(np.count_nonzero(v >= 0.5)) for v in (before.effective_mask, after.effective_mask)
        ],
        "cpu_cuda_mask_max": float(np.max(abs(updated.alpha - cuda.alpha))),
    }
    return info, layers, before.image, after.image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, default=Path("results/phase4f6"))
    parser.add_argument("--output", type=Path, default=Path("results/phase4f6b"))
    parser.add_argument("--compare-vitmatte", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    marks = args.fixtures / "regions.json"
    manifest = json.loads((args.fixtures / "tested-snapshot.json").read_bytes())
    assert sha256_file(marks) == manifest["evidence"]["regions.json"]
    baseline = load_baseline(args.output / "baseline", manifest)
    previous = json.loads((args.fixtures / "quality.json").read_bytes())
    markings = json.loads(marks.read_bytes())["images"]
    cpu, cuda = ComputeConfig("cpu"), ComputeConfig("cuda")
    hair, hair_cuda = HairSegmenter(compute=cpu), HairSegmenter(compute=cuda)
    coarse, coarse_cuda = SelfieMulticlass(compute=cpu), SelfieMulticlass(compute=cuda)
    geometry, segmentation = OnnxFaceLandmarkerProvider(), ClassicalSegmentationProvider()
    vitmatte = vitmatte_session(args.compare_vitmatte) if args.compare_vitmatte else None
    cases, rows, details = {}, [], []
    focus = {
        "sample": (248, 45, 360, 180, "Hair part"),
        "copper": (105, 215, 275, 400, "Copper eye crop"),
    }
    presets = dict(
        zip(
            ("sample", "blonde", "copper", "natural", "side-part"),
            (PRESETS[0], PRESETS[1], PRESETS[3], PRESETS[2], PRESETS[3]),
            strict=True,
        )
    )
    paths = [Path("sample.png"), *sorted((args.fixtures / "hair-set").glob("*.jpg"))]
    for path in paths:
        name = path.stem
        assert sha256_file(path) == previous["cases"][name]["sha256"]
        rgb = source_image(path)
        face = geometry.detect(rgb)
        assert face is not None, path
        predictions = (
            class_probabilities(coarse.logits(rgb)),
            hair_probability(hair.logits(rgb)),
            class_probabilities(coarse_cuda.logits(rgb)),
            hair_probability(hair_cuda.logits(rgb)),
        )
        info, layers, before, after = measure_case(
            rgb,
            face,
            predictions,
            baseline,
            segmentation.segment(rgb, face),
            presets[name],
            vitmatte,
        )
        info["source_only_regions"] = marked_means(tuple(layers.values()), markings.get(name, {}))
        cases[name] = info
        style = presets[name].removeprefix("hair.").removeprefix("honey-").title()
        rows.append(
            np.hstack(
                [
                    image_cell(rgb, name),
                    image_cell(layers["old_render_alpha"], "Before alpha"),
                    image_cell(layers["new_render_alpha"], "After alpha"),
                    image_cell(before, f"{style} before"),
                    image_cell(after, f"{style} after"),
                ]
            )
        )
        if name in focus:
            x1, y1, x2, y2, title = focus[name]
            details.append(
                np.hstack(
                    [
                        image_cell(arr[y1:y2, x1:x2], label)
                        for arr, label in (
                            (rgb, title),
                            (layers["hair_512"], "Raw 512"),
                            (layers["skin_guard"], "256 skin guard"),
                            (layers["new_guided"], "Guided + guards"),
                            (layers["new_render_alpha"], "After render alpha"),
                        )
                    ]
                )
            )
        if name == "copper":
            info["source_coordinate_diagnostics"] = {
                label: {key: float(value[y1:y2, x1:x2].mean()) for key, value in layers.items()}
                for label, (x1, y1, x2, y2) in COPPER_SPOTS.items()
            }
    geometry.close()
    providers = [hair_cuda.execution.primary, coarse_cuda.execution.primary]
    assert providers == ["CUDA", "CUDA"], providers
    report = {
        "layer_order": tuple(layers),
        "frozen_regions_sha256": sha256_file(marks),
        "accelerated_providers": providers,
        "cases": cases,
    }
    (args.output / "quality.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    assert cv2.imwrite(str(args.output / "hair-correction.jpg"), np.vstack((*rows, *details)))
    print("Validated five portraits, four presets, two backends.", flush=True)


if __name__ == "__main__":
    main()
