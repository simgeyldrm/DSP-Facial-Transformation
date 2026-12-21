"""Compare CPU procedural and GPU asset eyewear on the approved local portraits."""

from __future__ import annotations

import argparse
import json
from functools import partial
from statistics import median
from time import perf_counter_ns

import cv2
import numpy as np
from PySide6.QtGui import QGuiApplication
from review_advanced_hair import image_cell
from review_hair_correction import source_image

from dsp_facial_studio.core.image_io import fit_image_dimensions
from dsp_facial_studio.effects.gl_eyewear import EyewearPlacementError, OpenGLEyewear, make_surface
from dsp_facial_studio.effects.glasses import GlassesSettings
from dsp_facial_studio.effects.pose_glasses import render_pose_glasses
from dsp_facial_studio.vision import OnnxFaceLandmarkerProvider
from dsp_facial_studio.vision.head_pose import HeadPose, fit_geometry_pose
from dsp_facial_studio.vision.selfie_segmentation import HybridHairSegmentationProvider

STYLES = ("glasses.black-frame", "glasses.gold-frame")


def timed(renderer, image, pose, frames):
    settings = [GlassesSettings(style) for style in STYLES]
    for style in settings:
        renderer(image, pose, style)
    durations = []
    for i in range(frames):
        start = perf_counter_ns()
        renderer(image, pose, settings[i % 2])
        durations.append((perf_counter_ns() - start) / 1e6)
    return {
        "median_ms": median(durations),
        "p95_ms": float(np.percentile(durations, 95)),
        "samples_ms": durations,
    }


def comparison_row(renderer, image, pose: HeadPose | None, label, matte):
    row = [image_cell(image, label)]
    statuses = {}
    for title, style in zip(("Acetate", "Metal"), STYLES, strict=True):
        settings = GlassesSettings(style)
        before = render_pose_glasses(image, pose, settings)
        chosen = before
        status = "Pose rejected"
        if pose is not None:
            try:
                chosen = renderer.render(image, pose, settings, hair_alpha=matte)
            except EyewearPlacementError as exc:
                status = str(exc)
            else:
                second = renderer.render(image, pose, settings, hair_alpha=matte)
                np.testing.assert_array_equal(chosen.image, second.image)
                np.testing.assert_array_equal(chosen.alpha, second.alpha)
                outside = chosen.alpha == 0
                np.testing.assert_array_equal(chosen.image[outside], image[outside])
                status = "OpenGL, deterministic, bitwise off-support"
        row.append(image_cell(before.image, f"CPU {title}"))
        row.append(
            image_cell(chosen.image, f"GPU {title}" if chosen is not before else "CPU / no fit")
        )
        statuses[title] = status
    return np.hstack(row), statuses


def main():
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/phase4f6d"))
    parser.add_argument("--fixtures", type=Path, default=Path("results/phase4f6"))
    parser.add_argument("--samples", type=int, default=40)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    app = QGuiApplication([])
    surface = make_surface()
    if surface is None:
        raise RuntimeError("No native Qt OpenGL surface.")
    start = perf_counter_ns()
    renderer = OpenGLEyewear(surface)
    setup_ms = (perf_counter_ns() - start) / 1e6
    metrics = {"renderer": renderer.renderer, "gl_context_and_static_upload_ms": setup_ms}
    sample = source_image(Path("sample.png"))
    provider = OnnxFaceLandmarkerProvider()
    segmenter = HybridHairSegmentationProvider()
    try:
        benchmarks = {}
        for side in (480, 640):
            raster = fit_image_dimensions(sample, side)
            geometry = provider.detect(raster)
            assert geometry is not None
            pose, problem = fit_geometry_pose(geometry)
            assert pose is not None, problem
            matte = segmenter.hair_coverage(raster, geometry).alpha
            benchmarks[side] = {
                "working_shape": raster.shape,
                "cpu_procedural": timed(render_pose_glasses, raster, pose, args.samples),
                "gpu_asset_total": timed(
                    partial(renderer.render, hair_alpha=matte), raster, pose, args.samples
                ),
            }
        metrics["benchmarks"] = benchmarks
        metrics["cases"] = {}
        rows = []
        for path in [Path("sample.png"), *sorted((args.fixtures / "hair-set").glob("*.jpg"))]:
            image = source_image(path)
            geometry = provider.detect(image)
            pose = fit_geometry_pose(geometry)[0] if geometry is not None else None
            matte = segmenter.hair_coverage(image, geometry).alpha if pose is not None else None
            row, status = comparison_row(renderer, image, pose, path.stem, matte)
            rows.append(row)
            metrics["cases"][path.stem] = status
        assert cv2.imwrite(str(args.output / "eyewear-comparison.jpg"), np.vstack(rows))
    finally:
        provider.close()
        segmenter.close()
        renderer.close()
        assert not renderer.buffers and renderer.supersampled is None and renderer.ctx is None
        surface.destroy()
        app.processEvents()
    metrics["gl_resources_retired"] = True
    (args.output / "performance.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    for size, numbers in benchmarks.items():
        for method in ("cpu_procedural", "gpu_asset_total"):
            row = numbers[method]
            print(size, method, f"{row['median_ms']:.2f} / {row['p95_ms']:.2f} ms")
    print(metrics["cases"])


if __name__ == "__main__":
    main()
