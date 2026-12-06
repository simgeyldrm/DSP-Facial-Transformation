"""Local Phase 4B.1–4B.2 visual, offscreen Qt and CPU evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from dsp_facial_studio.app import create_main_window, default_sample_path
from dsp_facial_studio.core.image_io import load_image
from dsp_facial_studio.effects import LipstickParams, render_lipstick
from dsp_facial_studio.vision.classical import (
    ClassicalHaarGeometryProvider,
    ManualGeometryProvider,
    build_anatomical_geometry,
)
from dsp_facial_studio.vision.facial_parts import localize_mouth, localize_nose
from dsp_facial_studio.vision.inspector import draw_legacy_overlay, render_inspection_overlay
from dsp_facial_studio.vision.legacy_landmarks import LEGACY_NAMES, geometry_reference
from dsp_facial_studio.vision.segmentation import ClassicalSegmentationProvider


def write_json(path, record):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")


def write_png(path, rgb):
    image = np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    if path.exists() or not cv2.imwrite(str(path), image[:, :, ::-1]):
        raise RuntimeError(f"Unable to save new image: {path}")


def annotate_diagnostics(image, geometry, *, title):
    overlay = render_inspection_overlay(image, geometry, None, mask_selection="none")
    overlay = draw_legacy_overlay(overlay, geometry_reference(geometry))
    canvas = np.rint(255 * overlay).astype(np.uint8)
    x, y, w, h = geometry.bbox
    regions = [
        (x, y + 0.16 * h, 0.52 * w, 0.42 * h),
        (x + 0.48 * w, y + 0.16 * h, 0.52 * w, 0.42 * h),
    ]
    for part in geometry.parts:
        if part.search:
            regions.append(part.search)
        for bx, by, bw, bh in part.candidates:
            if part.box != (bx, by, bw, bh):
                cv2.rectangle(
                    canvas,
                    (round(bx), round(by)),
                    (round(bx + bw), round(by + bh)),
                    (255, 80, 75),
                    1,
                )
    for x, y, w, h in regions:
        cv2.rectangle(
            canvas, (round(x), round(y)), (round(x + w), round(y + h)), (110, 210, 255), 1
        )
    band = np.zeros((43, canvas.shape[1], 3), dtype=np.uint8)
    cv2.putText(band, title, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (245, 245, 245), 1)
    cv2.putText(
        band,
        "Cyan: search   Red: unused components",
        (6, 33),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.39,
        (245, 245, 245),
        1,
    )
    return np.vstack((band, canvas)).astype(np.float32) / 255


def synthetic_examples(output):
    face, left, right = (40.0, 24.0, 180.0, 150.0), (94.0, 80.0), (166.0, 80.0)
    image = np.full((190, 270, 3), 0.62, np.float32)
    cv2.circle(image, (121, 120), 4, (0.17,) * 3, -1)
    cv2.circle(image, (139, 120), 4, (0.17,) * 3, -1)
    cv2.ellipse(image, (130, 141), (26, 6), 0, 0, 360, (0.73, 0.29, 0.32), -1)
    ambiguous = np.full_like(image, 0.62)
    cv2.circle(ambiguous, (121, 120), 4, (0.17,) * 3, -1)
    for row in (129, 151):
        cv2.ellipse(ambiguous, (130, row), (24, 4), 0, 0, 360, (0.73, 0.29, 0.32), -1)
    partial = image[:, :143].copy()
    manual = ManualGeometryProvider(face, {"nose_tip": (130, 120), "mouth_center": (130, 141)})
    write_png(
        output / "manual-fallback.png",
        annotate_diagnostics(image, manual.detect(image), title="Synthetic manual nose and mouth"),
    )
    records = {}
    for name, patch, box, eyes in (
        ("synthetic-evidence", image, face, (left, right)),
        ("ambiguous", ambiguous, face, (left, right)),
        ("partial-visibility", partial, (40.0, 24.0, 103.0, 150.0), None),
    ):
        parts = localize_nose(patch, box, eyes), localize_mouth(patch, box, eyes)
        geometry = build_anatomical_geometry(
            image_shape=patch.shape[:2],
            bbox=box,
            all_bboxes=(box,),
            left_eye_center=eyes[0] if eyes else None,
            right_eye_center=eyes[1] if eyes else None,
            eyes_detected=eyes is not None,
            provider_name="synthetic",
            confidence=1,
            parts=parts,
        )
        write_png(output / f"{name}.png", annotate_diagnostics(patch, geometry, title=name))
        records[name] = [asdict(part) for part in parts]
    return records


def visual_evidence(output, source):
    image = load_image(source, max_dimension=800)
    before = ClassicalHaarGeometryProvider().detect(image)
    after = ClassicalHaarGeometryProvider(localize_parts=True).detect(image)
    if before is None or after is None:
        raise RuntimeError("Bundled portrait must have a face to render the comparison.")
    baseline = annotate_diagnostics(image, before, title="Baseline Haar and legacy references")
    enhanced = annotate_diagnostics(image, after, title="Haar + image parts and legacy references")
    write_png(output / "baseline.png", baseline)
    write_png(output / "image-parts.png", enhanced)
    write_png(output / "before-after.png", np.hstack((baseline, enhanced)))
    segmenter = ClassicalSegmentationProvider()
    cv2.setRNGSeed(0)
    old_masks = segmenter.segment(image, before)
    cv2.setRNGSeed(0)
    new_masks = segmenter.segment(image, after)
    param = LipstickParams((0.72, 0.10, 0.15), 0.65)
    original, revised = (render_lipstick(image, m, param).image for m in (old_masks, new_masks))
    write_png(output / "lipstick-before-after.png", np.hstack((original, revised)))
    write_json(
        output / "localization.json",
        {
            "shape_hw": image.shape[:2],
            "face_box_unchanged": before.bbox == after.bbox,
            "anchor_displacements_px": {
                k: float(np.linalg.norm(np.subtract(after.landmarks[k], v)))
                for k, v in before.landmarks.items()
            },
            "image_parts": [asdict(p) for p in after.parts],
            "changed_pixels_by_mask": {
                k: int(np.count_nonzero(getattr(old_masks, k) != m))
                for k, m in new_masks.as_dict().items()
            },
            "lipstick_pixels_differing_between_providers": int(
                np.any(original != revised, axis=2).sum()
            ),
            "synthetic": synthetic_examples(output),
        },
    )
    blank = {
        "image_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "shape_hw": image.shape[:2],
        "max_dimension": 800,
        "coordinate_convention": "working raster, zero-based x,y pixel centers; box x,y,w,h",
        "reviewer": None,
        "permission_reference": None,
        "review_date": None,
        "boxes": {key: None for key in ("nose", "mouth")},
        "landmarks": dict.fromkeys(LEGACY_NAMES),
        "visibility_notes": {},
    }
    write_json(output / "reference-blank.json", blank)
    write_png(output / "annotation-image.png", image)


def offscreen_gui(output, source):
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PySide6.QtCore import QEventLoop, QTimer
    from PySide6.QtWidgets import QApplication

    def forbid_camera(*args, **kwargs):
        raise RuntimeError("Physical camera forbidden in this probe")

    def wait_for(predicate):
        if predicate():
            return
        loop = QEventLoop()
        timer = QTimer(interval=4)
        timer.timeout.connect(lambda: loop.quit() if predicate() else None)
        timeout = QTimer(singleShot=True, interval=12_000)
        timeout.timeout.connect(loop.quit)
        timer.start()
        timeout.start()
        loop.exec()
        if not predicate():
            raise RuntimeError("Qt request did not finish")

    cv2.VideoCapture = forbid_camera
    app = QApplication([])
    window = create_main_window(initial_still_path=source)
    window.resize(1280, 800)
    window.show()
    try:
        studio = window.still
        wait_for(lambda: studio.export_ready)
        studio.categories.setCurrentRow(studio.pages.count() - 1)
        studio.geometry.overlay.setChecked(True)
        times = {name: [] for name in ("classical_haar", "classical_parts")}
        for name in ("classical_haar", "classical_parts") * 5:
            combo = studio.geometry.provider
            combo.setCurrentIndex(combo.findData(name))
            studio.apply_geometry()
            wait_for(
                lambda selected=name: studio.export_ready and studio.latest.provider == selected
            )
            times[name].append(studio.request_to_result_ms)
        if not window.grab().save(str(output / "still-studio.png"), "PNG"):
            raise RuntimeError("Could not save Still Studio screenshot")
        window.tabs.setCurrentIndex(3)
        window.provider_combo.setCurrentIndex(window.provider_combo.findData("classical_parts"))
        window.legacy_cb.setChecked(True)
        wait_for(
            lambda: (
                window._last_inspection is not None
                and window._last_inspection.provider_name == "classical_parts"
            )
        )
        if not window.grab().save(str(output / "geometry-inspector.png"), "PNG"):
            raise RuntimeError("Could not save Inspector screenshot")
        write_json(
            output / "gui-latency.json",
            {
                "platform": app.platformName(),
                "camera_opened": False,
                "still_working_shape_hw": studio.latest.original.hw,
                "dsp_inspector_shape_hw": window._last_inspection.original.shape[:2],
                "provider_switch_request_to_result": {
                    name: summarize(v) for name, v in times.items()
                },
            },
        )
    finally:
        window.close()
        wait_for(lambda: not window.isVisible())


def summarize(samples):
    return {
        "n": len(samples),
        "median_ms": float(np.median(samples)),
        "p95_ms": float(np.percentile(samples, 95)),
        "samples_ms": samples,
    }


def cpu_benchmark(output, source, iterations):
    image = load_image(source, max_dimension=480)
    base = ClassicalHaarGeometryProvider()
    enhanced = ClassicalHaarGeometryProvider(localize_parts=True)
    segmenter = ClassicalSegmentationProvider()
    before, after = base.detect(image), enhanced.detect(image)
    if before is None or after is None:
        raise RuntimeError("No face detected in CPU fixture.")
    eyes = tuple(before.landmarks[key] for key in ("left_eye_center", "right_eye_center"))
    jobs = {
        "baseline_geometry": lambda: base.detect(image),
        "nose_roi": lambda: localize_nose(image, before.bbox, eyes),
        "mouth_roi": lambda: localize_mouth(image, before.bbox, eyes),
        "legacy_mapping": lambda: geometry_reference(after),
        "enhanced_geometry": lambda: enhanced.detect(image),
        "baseline_segmentation": lambda: segmenter.segment(image, before),
        "enhanced_segmentation": lambda: segmenter.segment(image, after),
    }
    summaries = {}
    for name, task in jobs.items():
        for _ in range(5):
            task()
        samples = []
        for _ in range(iterations):
            start = perf_counter_ns()
            task()
            samples.append((perf_counter_ns() - start) / 1e6)
        summaries[name] = summarize(samples)
        print(name, summaries[name]["median_ms"], summaries[name]["p95_ms"], flush=True)
    write_json(
        output / "cpu-benchmark.json",
        {
            "shape_hw": image.shape[:2],
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "opencv": cv2.__version__,
            "opencv_threads": cv2.getNumThreads(),
            "math_threads": {
                k: os.environ.get(k)
                for k in (
                    "OMP_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS",
                )
            },
            "warmups": 5,
            "stage_samples": summaries,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--image", type=Path, default=default_sample_path())
    parser.add_argument("--mode", choices=("visual", "gui", "benchmark"), required=True)
    parser.add_argument("--iterations", type=int, default=100)
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("Positive iterations required.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    if args.mode == "visual":
        visual_evidence(args.output_dir, args.image)
    elif args.mode == "gui":
        offscreen_gui(args.output_dir, args.image)
    else:
        cpu_benchmark(args.output_dir, args.image, args.iterations)


if __name__ == "__main__":
    main()
