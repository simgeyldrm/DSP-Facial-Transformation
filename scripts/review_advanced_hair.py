"""Replay the Phase 4F.6 source-only markings, model parity, and visual comparison."""

from __future__ import annotations

import argparse
import json
import subprocess
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np

from dsp_facial_studio.core.image_io import load_image
from dsp_facial_studio.effects.catalog import get_preset
from dsp_facial_studio.effects.color import linear_luminance, srgb_to_linear
from dsp_facial_studio.effects.contracts import TintParams
from dsp_facial_studio.effects.hair import render_multiscale_hair_tint, render_natural_hair_tint
from dsp_facial_studio.vision.compute import ComputeConfig, ModelSession
from dsp_facial_studio.vision.hair_segmenter import (
    HAIR_EXPORT,
    HAIR_REFERENCE,
    HairSegmenter,
    hair_model_input,
    hair_probability,
)
from dsp_facial_studio.vision.model_registry import sha256_file, verify_model_file
from dsp_facial_studio.vision.onnx_provider import OnnxFaceLandmarkerProvider
from dsp_facial_studio.vision.segmentation import ClassicalSegmentationProvider
from dsp_facial_studio.vision.selfie_segmentation import (
    SelfieMulticlass,
    class_probabilities,
    refine_hair,
)

PRESETS = ("hair.honey-blonde", "hair.copper", "hair.black", "hair.silver")


def stats(samples):
    return {"median": float(np.median(samples)), "p95": float(np.percentile(samples, 95))}


def infer(model, inputs, iterations):
    model.logits(inputs[0])
    samples, outputs = [], []
    for count in range(iterations):
        for image in inputs:
            start = perf_counter()
            out = model.logits(image)
            samples.append(1000 * (perf_counter() - start))
            if count == 0:
                outputs.append(out)
    return outputs, stats(samples)


def parity(left, right):
    return {
        "logit_max": float(np.max(abs(left - right))),
        "probability_max": float(np.max(abs(hair_probability(left) - hair_probability(right)))),
        "class_agreement": float(np.mean(left.argmax(axis=-1) == right.argmax(axis=-1))),
    }


def reference_logits(reference_python, model, inputs, output):
    with TemporaryDirectory(dir=output) as directory:
        tensors = Path(directory) / "rgba.npy"
        logits = Path(directory) / "reference.npy"
        np.save(tensors, np.stack([hair_model_input(image) for image in inputs]))
        subprocess.run(
            [
                str(reference_python.resolve()),
                "-B",
                "scripts/verify_selfie_export.py",
                "--reference-worker",
                str(model),
                str(tensors),
                str(logits),
            ],
            check=True,
        )
        return np.load(logits, allow_pickle=False)


def placement(model_path, sample_tensor, profile_prefix):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.enable_profiling = True
    options.profile_file_prefix = str(profile_prefix)
    session = ModelSession(model_path, options, ComputeConfig("cuda"))
    session.run(None, {"rgba": sample_tensor})
    trace = Path(session.session.end_profiling())
    return dict(
        Counter(
            row["args"]["provider"]
            for row in json.loads(trace.read_bytes())
            if row.get("cat") == "Node" and "provider" in row.get("args", {})
        )
    )


def marked_means(masks, markings):
    h, w = masks[0].shape
    result = {}
    for name, polygons in markings.items():
        region = np.zeros((h, w), np.uint8)
        coordinates = [
            np.rint(np.asarray(polygon) * max(h, w) / 380).astype(np.int32) for polygon in polygons
        ]
        cv2.fillPoly(region, coordinates, 1)
        result[name] = {
            "pixels": int(region.sum()),
            "means": [float(m[region > 0].mean()) for m in masks],
        }
    return result


def image_cell(image, title):
    frame = np.full((216, 164, 3), 239, dtype=np.uint8)
    scale = min(164 / image.shape[1], 184 / image.shape[0])
    w, h = round(image.shape[1] * scale), round(image.shape[0] * scale)
    image = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
    if image.ndim == 2:
        image = np.repeat(image[..., None], 3, axis=2)
    x = (164 - w) // 2
    frame[:h, x : x + w] = np.rint(image[..., ::-1] * 255).astype(np.uint8)
    cv2.putText(
        frame, title, (5, 205), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (20, 20, 20), 1, cv2.LINE_AA
    )
    return frame


def residual_energy(image, selection, sigma):
    linear_y = linear_luminance(srgb_to_linear(image))
    residual = linear_y - cv2.GaussianBlur(linear_y, (0, 0), sigma)
    return float(residual[selection].std())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/phase4f6"))
    parser.add_argument("--reference-python", type=Path, required=True)
    parser.add_argument("--models", type=Path, default=Path("models"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    out = args.output
    source_paths = [Path("sample.jpg"), *sorted((out / "hair-set").glob("*.jpg"))]
    inputs = [load_image(path, max_dimension=640) for path in source_paths]
    # The public full-body example is cropped from source-only inspection.
    for i, path in enumerate(source_paths):
        if path.stem == "side-part":
            h, w = inputs[i].shape[:2]
            inputs[i] = inputs[i][
                int(0.035 * h) : int(0.275 * h), int(0.34 * w) : int(0.66 * w)
            ].copy()
    marks = json.loads((out / "regions.json").read_bytes())
    for spec in (HAIR_REFERENCE, HAIR_EXPORT):
        verify_model_file(args.models / spec.filename, spec)
    hair_cpu = HairSegmenter(args.models)
    hair_cuda = HairSegmenter(args.models, compute=ComputeConfig("cuda", report=True))
    old_cpu = SelfieMulticlass(args.models)
    old_cuda = SelfieMulticlass(args.models, compute=ComputeConfig("cuda", report=True))
    reference = reference_logits(
        args.reference_python, args.models / HAIR_REFERENCE.filename, inputs, out
    )
    logits_cpu, hair_cpu_ms = infer(hair_cpu, inputs, 8)
    logits_cuda, hair_cuda_ms = infer(hair_cuda, inputs, 8)
    mc_cpu, mc_cpu_ms = infer(old_cpu, inputs, 8)
    mc_cuda, mc_cuda_ms = infer(old_cuda, inputs, 8)
    report = {
        "method": "40 warm calls per model/backend; includes input resize, ORT run and transfers.",
        "models_ms": {
            "512_CPU": hair_cpu_ms,
            "512_requested_CUDA": hair_cuda_ms,
            "256_CPU": mc_cpu_ms,
            "256_requested_CUDA": mc_cuda_ms,
        },
        "512_providers": hair_cuda.session.providers,
        "256_providers": old_cuda.execution.providers,
        "512_node_placement": placement(
            args.models / HAIR_EXPORT.filename, hair_model_input(inputs[0]), out / "placement"
        ),
        "mask_order": [
            "256 raw",
            "512 raw",
            "256 guided",
            "fused unguided",
            "fused guided",
            "256 effective",
            "advanced effective",
        ],
        "markings": marks["provenance"],
        "cases": {},
    }
    rows = []
    geometry = OnnxFaceLandmarkerProvider(allow_download=False)
    segment = ClassicalSegmentationProvider()
    for index, (path, image) in enumerate(zip(source_paths, inputs, strict=True)):
        face = geometry.detect(image)
        case = {
            "sha256": sha256_file(path),
            "hw": image.shape[:2],
            "LiteRT_CPU": parity(reference[index], logits_cpu[index]),
            "CPU_CUDA": parity(logits_cpu[index], logits_cuda[index]),
        }
        report["cases"][path.stem] = case
        for comparison in ("LiteRT_CPU", "CPU_CUDA"):
            numbers = case[comparison]
            if numbers["class_agreement"] < 0.9999 or numbers["probability_max"] > 0.01:
                raise RuntimeError(
                    f"{comparison} conversion parity failed on {path.name}: {numbers}"
                )
        if face is None:
            case["geometry"] = "Unavailable for this image; render not evaluated"
            continue
        p256 = class_probabilities(mc_cpu[index])
        p512 = hair_probability(logits_cpu[index])
        baseline = refine_hair(image, p256, face.bbox)
        unguided = refine_hair(image, p256, face.bbox, detail=p512, guided=False)
        proposed = refine_hair(image, p256, face.bbox, detail=p512)
        cuda = refine_hair(
            image,
            class_probabilities(mc_cuda[index]),
            face.bbox,
            detail=hair_probability(logits_cuda[index]),
        )
        masks_cpu = segment._segment(
            image, face, hair_override=(proposed.alpha, proposed.confidence)
        )
        masks_cuda = segment._segment(image, face, hair_override=(cuda.alpha, cuda.confidence))
        masks_cpu.metadata["hair_skin_override"] = proposed.skin_override
        masks_cuda.metadata["hair_skin_override"] = cuda.skin_override
        masks_before = segment._segment(
            image, face, hair_override=(baseline.alpha, baseline.confidence)
        )
        case["coverage_05"] = [int((m.alpha >= 0.5).sum()) for m in (baseline, unguided, proposed)]
        case["mask_cpu_cuda_max"] = float(np.max(abs(proposed.alpha - cuda.alpha)))
        cells = [
            image_cell(image, path.stem),
            image_cell(baseline.alpha, "256 guided"),
            image_cell(proposed.alpha, "512 + skin guard"),
        ]
        recipes = {}
        for preset in PRESETS:
            params = TintParams(get_preset(preset).target_rgb, 0.85)
            before = render_natural_hair_tint(image, masks_before, params)
            after = render_multiscale_hair_tint(image, masks_cpu, params)
            accelerated = render_multiscale_hair_tint(image, masks_cuda, params)
            assert np.array_equal(
                after.image[after.effective_mask == 0], image[after.effective_mask == 0]
            )
            common = (
                cv2.erode(
                    ((before.effective_mask > 0.72) & (after.effective_mask > 0.72)).astype(
                        np.uint8
                    ),
                    np.ones((7, 7), np.uint8),
                )
                > 0
            )
            errors = abs(after.image - accelerated.image)
            recipes[preset] = {
                "common_interior_pixels": int(common.sum()),
                "band_std_retention": [
                    [
                        residual_energy(effect.image, common, sigma)
                        / max(residual_energy(image, common, sigma), 1e-9)
                        for sigma in (1, 3)
                    ]
                    for effect in (before, after)
                ]
                if common.any()
                else None,
                "cuda_rgb_max": float(errors.max()),
                "cuda_rgb_p99": float(np.percentile(errors, 99)),
                "off_support_bitwise": True,
            }
            color = preset.removeprefix("hair.").removeprefix("honey-").title()
            cells.extend(
                (
                    image_cell(before.image, f"{color} before"),
                    image_cell(after.image, f"{color} after"),
                )
            )
        rows.append(np.hstack(cells))
        case["recipes"] = recipes
        case["source_only_regions"] = marked_means(
            (
                baseline.raw_hair,
                cv2.resize(p512, image.shape[:2][::-1]),
                baseline.alpha,
                unguided.alpha,
                proposed.alpha,
                before.effective_mask,
                after.effective_mask,
            ),
            marks["images"].get(path.stem, {}),
        )
    geometry.close()
    (out / "quality.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if rows:
        assert cv2.imwrite(str(out / "hair-contact-sheet.jpg"), np.vstack(rows))


if __name__ == "__main__":
    main()
