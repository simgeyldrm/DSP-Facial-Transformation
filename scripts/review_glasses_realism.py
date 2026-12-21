"""Compare the accepted pose renderer with the procedural eyewear meshes."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from demo_pose_glasses import SHAPE, synthetic, timings

from dsp_facial_studio.core.image_io import load_image
from dsp_facial_studio.effects import pose_glasses
from dsp_facial_studio.effects.glasses import EyeAnchors, GlassesSettings
from dsp_facial_studio.vision import OnnxFaceLandmarkerProvider
from dsp_facial_studio.vision.head_pose import fit_geometry_pose, solve_head_pose
from dsp_facial_studio.vision.model_registry import sha256_file

STYLES = (
    ("Black acetate", GlassesSettings("glasses.black-frame")),
    ("Champagne metal", GlassesSettings("glasses.gold-frame")),
)
REFERENCE_SHA256 = "5fecf5814d39943b0d1894660dfc5a9fce326c3bc22a4487936e25f8afb76aef"


def load_reference(path):
    if sha256_file(path) != REFERENCE_SHA256:
        raise ValueError("The previous renderer does not match the accepted source hash.")
    spec = importlib.util.spec_from_file_location(
        "dsp_facial_studio.effects.old_pose_glasses", path
    )
    if spec is None or spec.loader is None:
        raise ValueError("The previous renderer is not a Python module.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.render_pose_glasses


def panel(image, eyes, label):
    points = np.asarray((eyes.left, eyes.right))
    cx, cy = points.mean(axis=0)
    iod = np.linalg.norm(points[1] - points[0])
    xs = slice(max(0, round(cx - 1.57 * iod)), min(image.shape[1], round(cx + 1.57 * iod)))
    ys = slice(max(0, round(cy - 0.95 * iod)), min(image.shape[0], round(cy + 0.96 * iod)))
    view = cv2.resize(image[ys, xs], (244, 149), interpolation=cv2.INTER_AREA)
    rgb = np.rint(np.clip(view, 0, 1) * 255).astype(np.uint8)
    out = cv2.copyMakeBorder(rgb, 23, 1, 1, 1, cv2.BORDER_CONSTANT, value=(24, 24, 24))
    cv2.putText(out, label, (7, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (238,) * 3, 1, cv2.LINE_AA)
    return out


def eye_opacity(alpha, eyes):
    points = np.asarray((eyes.left, eyes.right))
    iod = np.linalg.norm(points[1] - points[0])
    y, x = np.ogrid[: alpha.shape[0], : alpha.shape[1]]
    core = np.zeros(alpha.shape, dtype=bool)
    near = np.zeros(alpha.shape, dtype=bool)
    for cx, cy in points:
        distance = (x - cx) ** 2 + (y - cy) ** 2
        core |= distance <= (0.038 * iod) ** 2
        near |= distance <= (0.10 * iod) ** 2
    return {
        "pupil_core_max_alpha": float(alpha[core].max()),
        "near_eye_mean_alpha": float(alpha[near].mean()),
    }


def require_pose(detector, image):
    face = detector.detect(image)
    if face is None:
        raise ValueError("The local portrait needs detectable ONNX landmarks.")
    pose, message = fit_geometry_pose(face)
    if pose is None:
        raise ValueError(message)
    return pose, EyeAnchors.from_geometry(face)


def guard_deltas(image, pose, settings, rendered):
    def no_hair(_, roi, *_rest):
        return np.zeros((roi[0].stop - roi[0].start, roi[1].stop - roi[1].start), np.float32)

    with patch.object(pose_glasses, "_temple_matte", no_hair):
        without_hair = pose_glasses.render_pose_glasses(image, pose, settings)
    with patch.object(pose_glasses, "_bridge_shadow", lambda *args: np.zeros_like(args[3])):
        without_shadow = pose_glasses.render_pose_glasses(image, pose, settings)
    return {
        "rear_hair_attenuated_pixels": int(np.count_nonzero(without_hair.alpha > rendered.alpha)),
        "rear_hair_removed_alpha": float(np.maximum(without_hair.alpha - rendered.alpha, 0).sum()),
        "contact_shadow_pixels": int(np.count_nonzero(rendered.alpha > without_shadow.alpha)),
        "max_contact_shadow_alpha": float(
            np.maximum(rendered.alpha - without_shadow.alpha, 0).max()
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=Path("sample.png"))
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/phase4f2-realism"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    reference = load_reference(args.before)
    render = pose_glasses.render_pose_glasses
    image = load_image(args.image, max_dimension=480)
    h, w = image.shape[:2]
    rotated = cv2.warpAffine(
        image,
        cv2.getRotationMatrix2D((w / 2, h / 2), 15, 1),
        (w, h),
        borderMode=cv2.BORDER_REFLECT_101,
    )
    with OnnxFaceLandmarkerProvider() as detector:
        pose, eyes = require_pose(detector, image)
        rolled_pose, rolled_eyes = require_pose(detector, rotated)
    views = [
        ("Portrait", image, pose, eyes),
        ("Portrait roll 15°", rotated, rolled_pose, rolled_eyes),
    ]
    for name, angles in (("Synthetic yaw 36°", (0, 36, 0)), ("Synthetic pitch -23°", (0, 0, -23))):
        fixture, data, anchors = synthetic(angles)
        fitted, warning = solve_head_pose(data, SHAPE, 0.98)
        if fitted is None:
            raise ValueError(warning)
        views.append((name, fixture, fitted, anchors))

    rows, results = [], {}
    for name, fixture, fitted, anchors in views:
        cards, measurements = [], {}
        for style, settings in STYLES:
            old = reference(fixture, fitted, settings)
            new = render(fixture, fitted, settings)
            if old.fit is None or new.fit is None:
                raise ValueError(f"Missing fit in {name} for {style}.")
            if not np.array_equal(fixture[new.alpha == 0], new.image[new.alpha == 0]):
                raise AssertionError("Off-support pixels changed.")
            measurements[style] = {
                **eye_opacity(new.alpha, anchors),
                "exact_off_support": True,
            }
            if name == "Portrait":
                measurements[style].update(guard_deltas(fixture, fitted, settings, new))
            printable = name.replace("°", "").replace("Portrait roll", "Roll")
            material = style if name == "Portrait" else style.split()[-1].capitalize()
            cards.extend(
                (
                    panel(old.image, anchors, f"{printable} / prior"),
                    panel(new.image, anchors, f"{printable} / {material}"),
                )
            )
        results[name] = measurements
        rows.append(np.hstack(cards))

    calls = {}
    for style, settings in STYLES:
        calls[f"{style} / prior"] = lambda settings=settings: reference(image, pose, settings)
        calls[f"{style} / mesh"] = lambda settings=settings: render(image, pose, settings)
    report = {
        "source_sha256": sha256_file(args.image),
        "reference_renderer_sha256": REFERENCE_SHA256,
        "portrait_shape_h_w": list(image.shape[:2]),
        "opencv_threads": cv2.getNumThreads(),
        "views": results,
        "cpu_latency": timings(calls),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    sheet = np.vstack(rows)
    if not cv2.imwrite(
        str(args.output / "glasses-realism.png"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR)
    ):
        raise OSError("Unable to write contact sheet.")
    (args.output / "glasses-realism.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
