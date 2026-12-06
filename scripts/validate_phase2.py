"""Generate a local geometry and mask grid and evaluate any independent annotations."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from dsp_facial_studio.vision import (
    background_leakage_ratio,
    evaluate_mask_against_reference,
    normalized_landmark_error,
)
from dsp_facial_studio.vision.inspector import (
    GeometryInspectorEngine,
    InspectionResult,
    render_inspection_overlay,
)


def read_reference_mask(path: Path, shape: tuple[int, int]) -> np.ndarray:
    mask = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if mask is None or mask.shape != shape:
        raise ValueError(f"Reference mask {path} must use inspection image dimensions {shape}.")
    return mask.astype(np.float32) / np.float32(255.0)


def hair_counts(mask: np.ndarray, split: int) -> dict[str, int]:
    return {
        "viewer_left": int(np.count_nonzero(mask[:, :split])),
        "viewer_right": int(np.count_nonzero(mask[:, split:])),
    }


def structural_checks(result: InspectionResult) -> dict:
    geometry, masks = result.geometry, result.masks
    assert geometry is not None and masks is not None
    lip = masks.outer_lips >= 0.5
    mouth = masks.inner_mouth_exclusion >= 0.5
    y, x = np.nonzero(lip)
    iod = geometry.interocular_distance
    face_x, _, face_w, _ = geometry.bbox
    lip_centroid = np.array([x.mean(), y.mean()]) if x.size else None
    report = {
        "lip_pixels": int(x.size),
        "inner_mouth_exclusion_pixels": int(np.count_nonzero(mouth)),
        "lip_pixels_overlapping_inner_mouth_exclusion": int(np.count_nonzero(lip & mouth)),
        "maximum_lip_weight_on_inner_mouth_core": float(masks.outer_lips[mouth].max())
        if np.any(mouth)
        else None,
        "hair_pixels_by_predicted_face_center": hair_counts(
            masks.hair >= 0.5, round(face_x + face_w / 2)
        ),
        "hair_confidence_heuristic": masks.metadata["hair_confidence"],
        "landmark_sources": geometry.landmark_sources,
        "warnings": masks.metadata["warnings"],
    }
    if lip_centroid is not None and iod > 0:
        report["lip_centroid_distance_from_predicted_mouth_iod"] = float(
            np.linalg.norm(lip_centroid - geometry.landmarks["mouth_center"]) / iod
        )
        report["lip_centroid_above_predicted_chin_iod"] = float(
            (geometry.landmarks["chin"][1] - lip_centroid[1]) / iod
        )
    return report


def evaluate_references(result: InspectionResult, manifest: Path) -> dict:
    annotation = json.loads(manifest.read_text(encoding="utf-8"))
    geometry, masks = result.geometry, result.masks
    assert geometry is not None and masks is not None
    if annotation["image_shape_hw"] != list(geometry.image_shape) or not annotation["provenance"]:
        raise ValueError(
            "The manifest must give annotation provenance and matching image dimensions."
        )

    def load_masks(group: str) -> dict[str, np.ndarray]:
        return {
            name: read_reference_mask(manifest.parent / filename, geometry.image_shape)
            for name, filename in annotation.get(group, {}).items()
        }

    references = load_masks("masks")
    allowed = load_masks("allowed_regions")
    auxiliary = load_masks("auxiliary_masks")
    predicted = masks.as_dict()
    scores = {
        name: asdict(
            evaluate_mask_against_reference(predicted[name], mask, allowed_region=allowed.get(name))
        )
        for name, mask in references.items()
    }
    report: dict = {"provenance": annotation["provenance"], "regions": scores}
    background = auxiliary.get("background")
    foreground = auxiliary.get("subject_foreground") if background is None else 1.0 - background
    if foreground is not None:
        report["annotated_background_leakage"] = {
            name: background_leakage_ratio(predicted[name], foreground) for name in references
        }
    lip = masks.outer_lips >= 0.5
    for key in ("chin", "inner_mouth"):
        if key in auxiliary:
            overlap = int(np.count_nonzero(lip & (auxiliary[key] >= 0.5)))
            report[f"lip_on_annotated_{key}"] = {
                "pixels": overlap,
                "fraction_of_predicted_lip": overlap / max(int(np.count_nonzero(lip)), 1),
            }

    landmarks = annotation.get("landmarks", {})
    eyes = [landmarks.get(name) for name in ("left_eye_center", "right_eye_center")]
    if all(eye is not None for eye in eyes):
        left_eye, right_eye = np.asarray(eyes, dtype=np.float64)
        reference_iod = float(np.linalg.norm(left_eye - right_eye))
        if not np.isfinite(reference_iod) or reference_iod <= 0:
            raise ValueError("Independent eye centers must be finite and distinct.")
        report["landmark_error"] = {
            "reference_interocular_pixels": reference_iod,
            "normalized_error": normalized_landmark_error(
                geometry.landmarks, landmarks, reference_iod
            ),
            "matched_names": sorted(geometry.landmarks.keys() & landmarks.keys()),
        }
        if "hair" in references:
            split = round((left_eye[0] + right_eye[0]) / 2)
            reference_hair = references["hair"] >= 0.5
            predicted_hair = masks.hair >= 0.5
            true_positives = hair_counts(reference_hair & predicted_hair, split)
            totals = hair_counts(reference_hair, split)
            report["hair_by_annotated_eye_midpoint"] = {
                side: {
                    "reference_pixels": totals[side],
                    "recall": true_positives[side] / totals[side] if totals[side] else None,
                }
                for side in totals
            }
    return report


def to_rgb8(image: np.ndarray) -> np.ndarray:
    return np.rint(np.clip(image, 0.0, 1.0) * 255).astype(np.uint8)


def grid_row(result: InspectionResult, provider_label: str) -> np.ndarray:
    geometry, masks = result.geometry, result.masks
    assert geometry is not None and masks is not None
    image = result.original
    bare_geometry = render_inspection_overlay(image, geometry, None)
    combined = render_inspection_overlay(
        image, geometry, masks, show_bbox=False, show_landmarks=False, show_contours=False
    )
    oral_overlay = image.copy()
    for alpha, color in (
        (masks.outer_lips * 0.65, (1.0, 0.08, 0.25)),
        (masks.inner_mouth_exclusion * 0.75, (0.10, 0.95, 0.35)),
    ):
        oral_overlay = (
            oral_overlay * (1 - alpha[:, :, None]) + np.float32(color) * alpha[:, :, None]
        )
    mouth_x, mouth_y = geometry.landmarks["mouth_center"]
    radius = max(12.0, 0.85 * geometry.interocular_distance)
    height, width = image.shape[:2]
    x1, x2 = max(0, int(mouth_x - radius)), min(width, int(mouth_x + radius) + 1)
    y1, y2 = max(0, int(mouth_y - radius)), min(height, int(mouth_y + radius) + 1)
    hair_view = np.repeat(masks.hair[:, :, None], 3, axis=2)
    panels = (
        ("Geometry and landmark provenance", bare_geometry),
        ("Combined classical masks", combined),
        ("Hair mask", hair_view),
        ("Lip (red), mouth exclusion (green)", oral_overlay[y1:y2, x1:x2]),
    )
    panel_width, panel_height, header = 380, 380, 42
    row = np.full((panel_height + 2 * header, panel_width * len(panels), 3), 25, dtype=np.uint8)
    cv2.putText(
        row,
        provider_label,
        (16, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )
    for index, (label, panel) in enumerate(panels):
        h, w = panel.shape[:2]
        scale = min(panel_width / w, panel_height / h)
        size = (round(w * scale), round(h * scale))
        x = index * panel_width + (panel_width - size[0]) // 2
        y = header + (panel_height - size[1]) // 2
        row[y : y + size[1], x : x + size[0]] = cv2.resize(
            to_rgb8(panel), size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        )
        cv2.putText(
            row,
            label,
            (index * panel_width + 12, header + panel_height + 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=Path("sample.jpg"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/phase2-visual"))
    parser.add_argument("--max-dimension", type=int, default=800)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--enable-onnx", action="store_true")
    parser.add_argument("--manual-box", nargs=4, metavar=("X", "Y", "W", "H"), type=float)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("Select a new output directory to preserve existing results.")
    if not args.image.is_file():
        parser.error(f"Image does not exist: {args.image}")
    if args.annotations:
        annotation = json.loads(args.annotations.read_text(encoding="utf-8"))
        reference_digest = annotation.get("image_sha256")
        if reference_digest:
            with args.image.open("rb") as handle:
                digest = hashlib.file_digest(handle, "sha256").hexdigest()
            if reference_digest != digest:
                parser.error("The annotations were made on a different source image.")
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    engine = GeometryInspectorEngine(
        args.image, max_dimension=args.max_dimension, enable_onnx=args.enable_onnx
    )
    report = {
        "image": str(args.image),
        "image_shape_hwc": list(engine.original_image.shape),
        "threshold": 0.5,
        "independent_annotation_manifest": str(args.annotations) if args.annotations else None,
        "providers": {},
    }
    choices = [("classical_haar", "Classical Haar", None)]
    if args.enable_onnx:
        choices.append(("onnx_landmarker", "YuNet + ONNX Face Landmarker", None))
    if args.manual_box:
        choices.append(("manual", "Manual geometry", tuple(args.manual_box)))
    rows = []
    try:
        for provider, label, box in choices:
            result = engine.inspect(provider=provider, manual_box=box)
            if result.provider_warning:
                raise RuntimeError(result.provider_warning)
            if result.geometry is None or result.masks is None:
                raise RuntimeError(f"No face available for {provider}.")
            rows.append(grid_row(result, label))
            report["providers"][provider] = {
                "structural_checks": structural_checks(result),
                "independent_reference_scores": evaluate_references(result, args.annotations)
                if args.annotations
                else None,
            }
    finally:
        engine.close()

    grid = np.vstack(rows)
    success, encoded = cv2.imencode(".png", cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    if not success:
        raise RuntimeError("OpenCV could not encode the comparison grid.")
    args.output_dir.mkdir(parents=True)
    (args.output_dir / "geometry-and-masks.png").write_bytes(encoded.tobytes())
    (args.output_dir / "validation.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(f"Saved local validation results to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
