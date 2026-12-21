"""Check pinned SelfieMulticlass ONNX logits and probabilities against official LiteRT."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def reference_worker(model: str, inputs: str, outputs: str) -> None:
    from ai_edge_litert.interpreter import Interpreter

    interpreter = Interpreter(model_path=model, num_threads=2)
    interpreter.allocate_tensors()
    (input_info,) = interpreter.get_input_details()
    (output_info,) = interpreter.get_output_details()
    logits = []
    for tensor in np.load(inputs, allow_pickle=False):
        interpreter.set_tensor(input_info["index"], tensor)
        interpreter.invoke()
        logits.append(interpreter.get_tensor(output_info["index"]))
    np.save(outputs, np.stack(logits), allow_pickle=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-python", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--sample", type=Path, default=Path("sample.png"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import cv2
    import onnxruntime as ort

    from dsp_facial_studio.core.image_io import load_image
    from dsp_facial_studio.vision.model_registry import verify_model_file
    from dsp_facial_studio.vision.selfie_segmentation import (
        CLASSES,
        EXPORT,
        REFERENCE,
        SelfieMulticlass,
        class_probabilities,
        model_input,
    )

    for spec in (REFERENCE, EXPORT):
        verify_model_file(args.model_dir / spec.filename, spec)
    source = load_image(args.sample, max_dimension=480)
    fixtures = {
        "portrait": source,
        "portrait_dim": source * 0.45,
        "portrait_mirror": cv2.flip(source, 1),
        "constant_white": np.ones((256, 256, 3), dtype=np.float32),
        "random_rgb": np.random.default_rng(41).random((256, 256, 3), dtype=np.float32),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        input_path = Path(temp) / "input.npy"
        reference_path = Path(temp) / "reference.npy"
        np.save(input_path, np.stack([model_input(image) for image in fixtures.values()]))
        subprocess.run(
            [
                str(args.reference_python.resolve()),
                "-B",
                __file__,
                "--reference-worker",
                str(args.model_dir / REFERENCE.filename),
                str(input_path),
                str(reference_path),
            ],
            check=True,
        )
        reference = np.load(reference_path, allow_pickle=False)

    session = SelfieMulticlass(args.model_dir)
    rows = {}
    for (name, image), expected in zip(fixtures.items(), reference, strict=True):
        actual = session.logits(image)
        p, q = class_probabilities(actual), class_probabilities(expected)
        logits_error, prob_error = np.abs(actual - expected), np.abs(p - q)
        agree = float(np.mean(p.argmax(axis=-1) == q.argmax(axis=-1)))
        row = {
            "max_absolute_logit_error": float(logits_error.max()),
            "per_class_max_absolute_probability_error": dict(
                zip(CLASSES, map(float, prob_error.max(axis=(0, 1, 2))), strict=True)
            ),
            "argmax_agreement": agree,
            "pass": bool(
                logits_error.max() <= 2e-4 and prob_error.max() <= 5e-5 and agree >= 0.9999
            ),
        }
        rows[name] = row
    report = {
        "reference_sha256": REFERENCE.sha256,
        "onnx_sha256": EXPORT.sha256,
        "onnxruntime_version": ort.__version__,
        "fixtures": rows,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not all(row["pass"] for row in rows.values()):
        raise SystemExit(f"Parity thresholds failed. See {args.output}")
    print(f"Parity passed on {len(rows)} CPU fixtures. {args.output}")


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--reference-worker":
        reference_worker(*sys.argv[2:])
    else:
        main()
