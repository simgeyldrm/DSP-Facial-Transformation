"""Offline FR13 visual, numerical, throughput and sustained-memory evidence."""

from __future__ import annotations

import argparse
import json
import os
import platform
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np
from benchmark_phase2 import THREAD_ENV, windows_memory_reader
from demo_lipstick import rgb8, write_png

from dsp_facial_studio.camera import LiveFrame, SourceProperties
from dsp_facial_studio.core.image_io import load_image
from dsp_facial_studio.effects.glasses import GlassesSettings
from dsp_facial_studio.live_analysis import LiveAnalyzer, TemporalPolicy, project_analysis
from dsp_facial_studio.live_session import LiveRecipe, LiveRenderer, LiveSession, LiveState

GLASSES = GlassesSettings("glasses.black-frame", allow_estimated=True)
COMBINED = LiveRecipe.from_presets("lipstick.coral", intensity=0.72, glasses=GLASSES)
POLICY = TemporalPolicy()


def snapshot(rgb, index, stamp_seconds, origin_ns=1_000_000_000):
    return LiveFrame(1, index + 1, origin_ns + round(stamp_seconds * 1e9), rgb.shape[:2], rgb)


def affine(image, *, shift=(0, 0), angle=0, scale=1):
    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((0.5 * w, 0.5 * h), angle, scale)
    matrix[:, 2] += shift
    moved = cv2.warpAffine(image, matrix, (w, h), borderMode=cv2.BORDER_REFLECT)
    moved.setflags(write=False)
    return moved, matrix


def write_visuals(folder, rgb):
    renderer = LiveRenderer()
    analyzer = LiveAnalyzer()
    origin = snapshot(rgb, 0, 0)
    try:
        key = analyzer.analyze(origin, True)
        if key.geometry is None or key.lips is None:
            raise RuntimeError("The bundled portrait must have Haar geometry and a lip mask.")
        white = np.full_like(rgb, 0.91)
        no_face = analyzer.analyze(snapshot(white, 7, 0.22), True)
        fresh = snapshot(rgb, 10, 0.66)
        newer = analyzer.analyze(fresh, True)
        ident = np.eye(2, 3)
        cases = (
            ("stationary", rgb, ident, key, 0.04, 1, True),
            ("translated", *affine(rgb, shift=(6, -4)), key, 0.07, 2, True),
            ("rotated", *affine(rgb, angle=5), key, 0.10, 3, True),
            ("scaled", *affine(rgb, scale=1.05), key, 0.13, 4, True),
            ("scene-transition", white, ident, key, 0.19, 5, False),
            ("no-face", white, ident, no_face, 0.25, 8, False),
            ("expired", rgb, ident, key, 0.62, 9, False),
            (
                "tracking-failure",
                rgb,
                ident,
                replace(key, features=key.features[:0]),
                0.26,
                8,
                False,
            ),
            ("recovered", rgb, ident, newer, 0.69, 11, True),
        )
        report = {}
        write_png(folder / "original.png", rgb8(rgb))
        for name, current, transform, reference, timestamp, index, expect_effect in cases:
            frame = snapshot(current, index, timestamp)
            projection = project_analysis(reference, frame, POLICY)
            image, support, warnings, applied = renderer.render(frame, COMBINED, projection)
            if bool(applied) != expect_effect:
                raise RuntimeError(f"Unexpected render result for {name}: {warnings}")
            write_png(folder / f"{name}.png", rgb8(np.hstack((current, image))))
            write_png(folder / f"{name}-support.png", support.astype(np.uint8) * 255)
            row = {
                "analysis_sequence": reference.sequence,
                "sequence": frame.sequence,
                "accepted": projection.valid,
                "tracked_features": projection.tracked_features,
                "outside_support_exact": bool(np.array_equal(image[~support], current[~support])),
                "applied": applied,
                "warnings": warnings,
            }
            if projection.valid and reference.lips is not None and projection.lips is not None:
                keys = ("left_eye_center", "right_eye_center", "mouth_center")
                anchors = np.array([reference.geometry.landmarks[k] for k in keys])
                expected = anchors @ transform[:, :2].T + transform[:, 2]
                observed = np.array(
                    (projection.eyes.left, projection.eyes.right, projection.mouth_center)
                )
                row["max_anchor_error_px"] = float(
                    np.linalg.norm(observed - expected, axis=1).max()
                )
                h, w = rgb.shape[:2]
                ious = []
                for old, transported in zip(reference.lips, projection.lips, strict=True):
                    oracle = cv2.warpAffine(old, transform, (w, h)) >= 0.35
                    actual = transported >= 0.35
                    union = np.count_nonzero(oracle | actual)
                    ious.append(float(np.count_nonzero(oracle & actual) / union) if union else None)
                row["lip_and_inner_mouth_transport_iou_at_0_35"] = ious
            report[name] = row
        return report
    finally:
        analyzer.close()


def describe(rows, keys):
    return {
        key: {
            "median_ms": float(np.median([row[key] for row in rows])),
            "p95_ms": float(np.percentile([row[key] for row in rows], 95)),
        }
        for key in keys
    }


def frames_for(rgb):
    return tuple(affine(rgb, shift=(0.7 * i, 0.2 * i), angle=0.3 * i)[0] for i in range(9))


def serial_benchmarks(rgb, count):
    moving = frames_for(rgb)
    cases = {
        "full_analysis_every_frame": (COMBINED, "every"),
        "fixed_analysis_stationary": (COMBINED, "fixed"),
        "adaptive_lipstick": (replace(COMBINED, glasses=None), "adaptive"),
        "adaptive_glasses": (LiveRecipe(glasses=GLASSES), "adaptive"),
        "adaptive_combined": (COMBINED, "adaptive"),
        "no_effect": (LiveRecipe(), "off"),
    }
    output = {}
    for name, (recipe, mode) in cases.items():
        renderer = LiveRenderer()
        analyzer = LiveAnalyzer()
        if mode == "fixed":
            frame = snapshot(rgb, 0, 0)
            key = analyzer.analyze(frame, recipe.needs_lips)
            fixed = project_analysis(key, frame, POLICY)
        rows = []
        key = None
        try:
            for i in range(count + 5):
                frame = snapshot(rgb if mode == "fixed" else moving[i % len(moving)], i, i / 30)
                detection = lips = analysis = tracking = 0.0
                start = perf_counter_ns()
                if mode == "fixed":
                    projection = fixed
                elif mode == "off":
                    projection = None
                elif mode == "every":
                    key = analyzer.analyze(frame, recipe.needs_lips)
                    analysis, detection, lips = key.total_ms, key.detection_ms, key.lip_ms
                    projection = project_analysis(key, frame, POLICY)
                else:
                    t = perf_counter_ns()
                    projection = project_analysis(key, frame, POLICY) if key is not None else None
                    tracking = (perf_counter_ns() - t) / 1e6
                    refresh = (
                        not projection
                        or not projection.valid
                        or frame.captured_ns - key.captured_ns >= POLICY.refresh_seconds * 1e9
                    )
                    if refresh:
                        key = analyzer.analyze(frame, recipe.needs_lips)
                        analysis, detection, lips = key.total_ms, key.detection_ms, key.lip_ms
                        projection = project_analysis(key, frame, POLICY)
                t = perf_counter_ns()
                _, _, _, applied = renderer.render(frame, recipe, projection)
                end = perf_counter_ns()
                if i >= 5:
                    rows.append(
                        {
                            "sequence": frame.sequence,
                            "processing": (end - start) / 1e6,
                            "analysis": analysis,
                            "geometry": detection,
                            "lip_masks": lips,
                            "tracking": tracking,
                            "render": (end - t) / 1e6,
                            "refresh": analysis > 0,
                            "applied": applied,
                            "reused": mode == "fixed"
                            or (mode == "adaptive" and analysis == 0 and projection.valid),
                        }
                    )
        finally:
            analyzer.close()
        output[name] = {
            "samples": rows,
            "summary_ms": describe(rows, ("processing", "analysis", "tracking", "render")),
            "refresh_count": sum(row["refresh"] for row in rows),
            "reuse_count": sum(row["reused"] for row in rows),
            "fallback_count": sum(recipe.active and not row["applied"] for row in rows),
        }
    return output


class PacedFixture:
    """Bounded bank of local synthetic frames with a monotonic 30 Hz source schedule."""

    def __init__(self, bank, count, fps=30):
        self.bank, self.count, self.fps = bank, count, fps
        self.arrivals = []
        self.closed = False
        self.start = 0

    def open(self):
        self.start = perf_counter_ns()
        h, w = self.bank[0].shape[:2]
        return SourceProperties(w, h, self.fps, "offline-paced-fixture")

    def read(self, cancel):
        index = len(self.arrivals)
        if index == self.count:
            return None
        deadline = self.start + round(index * 1e9 / self.fps)
        if cancel.wait(max(0.0, (deadline - perf_counter_ns()) / 1e9)):
            return None
        self.arrivals.append(perf_counter_ns())
        if index % 150 in (80, 81, 82, 83):
            return np.full_like(self.bank[0], 236)
        return self.bank[index % len(self.bank)]

    def close(self):
        self.closed = True


def async_benchmark(rgb, count, memory):
    bgr = [cv2.cvtColor(rgb8(item), cv2.COLOR_RGB2BGR) for item in frames_for(rgb)]
    source = PacedFixture(bgr, count)
    analysis_rows = []

    class RecordedAnalysis(LiveAnalyzer):
        def analyze(self, frame, needs_lips):
            result = super().analyze(frame, needs_lips)
            analysis_rows.append(
                {
                    "sequence": frame.sequence,
                    "analysis_ms": result.total_ms,
                    "geometry_ms": result.detection_ms,
                    "lip_ms": result.lip_ms,
                }
            )
            return result

    checkpoints = [{"observed": 0, "memory": memory()}]
    with LiveSession(
        lambda: source,
        preview_longest_side=max(rgb.shape[:2]),
        recipe=COMBINED,
        analyzer_factory=RecordedAnalysis,
    ) as session:
        start = perf_counter_ns()
        session.start()
        after = 0
        rows = []
        while True:
            result = session.wait_result(after=after, timeout=2)
            if result is None:
                status = session.stats()
                if status.error:
                    raise RuntimeError(status.error)
                if status.state == LiveState.STOPPED:
                    break
                if (perf_counter_ns() - start) / 1e9 > count / source.fps + 6:
                    raise RuntimeError("Offline source exceeded its completion budget.")
                continue
            after = result.sequence
            rows.append(
                {
                    "sequence": after,
                    "capture_ns": result.captured_ns,
                    "publication_ns": result.published_ns,
                    "processing": result.processing_ms,
                    "tracking": result.tracking_ms,
                    "render": result.render_ms,
                    "frame_age": result.frame_age_ms,
                    "state": result.state,
                    "analysis_sequence": result.analysis_sequence,
                    "applied": result.applied,
                    "warnings": result.warnings,
                }
            )
            if len(rows) % 100 == 0:
                checkpoints.append({"observed": len(rows), "memory": memory()})
        stop = perf_counter_ns()
        final = session.stats()
        if not session.stop() or not source.closed or not rows or final.frames_captured != count:
            raise RuntimeError("Offline session did not close cleanly.")
    duration = (stop - start) / 1e9
    published_interval = (rows[-1]["publication_ns"] - rows[0]["publication_ns"]) / 1e9
    source_interval = (source.arrivals[-1] - source.arrivals[0]) / 1e9
    checkpoints.append({"observed": len(rows), "memory_after_stop": memory()})
    return {
        "stats_before_stop": asdict(final),
        "unique_results_seen_by_probe_consumer": len(rows),
        "published_unobserved_by_consumer": final.frames_published - len(rows),
        "measured_fixture_source_fps": (len(source.arrivals) - 1) / source_interval,
        "processed_frames_per_wall_second": final.frames_processed / duration,
        "published_frames_per_wall_second": final.frames_published / duration,
        "observed_publication_interarrival_fps": (len(rows) - 1) / published_interval,
        "capture_to_processing_skips": final.frames_captured - final.frames_processed,
        "processing_to_publication_skips": final.frames_processed - final.frames_published,
        "analysis_completions_per_wall_second": final.analysis_completed / duration,
        "reuse_fraction_of_published": final.accepted_reuse / final.frames_published,
        "fallback_fraction_of_published": final.fallback_frames / final.frames_published,
        "summary_ms": describe(rows, ("processing", "tracking", "render", "frame_age")),
        "raw_source_arrivals_ns": source.arrivals,
        "raw_samples": rows,
        "raw_analyses": analysis_rows,
        "memory_checkpoints": checkpoints,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--sustained-frames", type=int, default=600)
    args = parser.parse_args()
    if args.output_dir.exists() or args.iterations < 100 or args.sustained_frames < 300:
        parser.error("Use a new output directory, at least 100 renders and 300 sustained frames.")
    args.output_dir.mkdir(parents=True)
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    memory = windows_memory_reader() if os.name == "nt" else lambda: None
    report = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "python": platform.python_version(),
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "opencv_threads": cv2.getNumThreads(),
        "threads": {key: os.environ.get(key) for key in THREAD_ENV},
        "camera_opened": False,
        "displayed_fps_measured": False,
        "source": "bundled portrait with synthetic transforms and cuts",
        "temporal_policy": asdict(POLICY),
        "cases": {},
    }
    for limit in (480, 640):
        rgb = load_image("sample.png", max_dimension=limit)
        rgb.setflags(write=False)
        if limit == 480:
            report["visuals"] = write_visuals(args.output_dir, rgb)
        report["cases"][str(limit)] = {
            "shape_hw": rgb.shape[:2],
            "serial": serial_benchmarks(rgb, args.iterations),
            "async": async_benchmark(rgb, args.sustained_frames if limit == 480 else 150, memory),
        }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(f"Saved local Batch 6 evidence to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
