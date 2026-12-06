"""Reproduce the Phase 2 CPU benchmark without fetching models or installing packages."""

from __future__ import annotations

import argparse
import cProfile
import ctypes
import json
import math
import os
import pstats
import subprocess
import sys
import tracemalloc
from collections import defaultdict
from collections.abc import Callable
from contextlib import ExitStack
from ctypes import wintypes
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import cv2
import numpy as np

from dsp_facial_studio.core.image_io import load_image
from dsp_facial_studio.core.spatial_dsp import gaussian_blur
from dsp_facial_studio.vision import (
    ClassicalHaarGeometryProvider,
    ClassicalSegmentationProvider,
    OnnxFaceLandmarkerProvider,
    classical,
    inspector,
    segmentation,
)
from dsp_facial_studio.vision.inspector import render_inspection_overlay

PROVIDERS = ("classical_haar", "onnx_landmarker")
WORKERS = ("latency", "profile", "allocations")
THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


class ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def windows_memory_reader() -> Callable[[], dict[str, int]]:
    """Validate and read the current Windows process's resident memory and high-water mark."""
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    current_process = kernel.GetCurrentProcess
    current_process.argtypes = []
    current_process.restype = wintypes.HANDLE
    memory_info = psapi.GetProcessMemoryInfo
    memory_info.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessMemoryCounters), wintypes.DWORD]
    memory_info.restype = wintypes.BOOL
    handle = current_process()

    def read() -> dict[str, int]:
        counters = ProcessMemoryCounters(cb=ctypes.sizeof(ProcessMemoryCounters))
        if not memory_info(handle, ctypes.byref(counters), counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        working, peak = counters.WorkingSetSize, counters.PeakWorkingSetSize
        if not 0 < working <= peak:
            raise RuntimeError(f"Invalid working set from Windows: current={working}, peak={peak}.")
        return {"working_set_bytes": working, "peak_working_set_bytes": peak}

    return read


class OperationTimer:
    """Instrument selected Python call boundaries without changing their outputs."""

    def __init__(self) -> None:
        self.elapsed_ns: dict[str, int] = defaultdict(int)
        self.calls: dict[str, int] = defaultdict(int)

    def measure(self, stack: ExitStack, target: object, attribute: str, label: str) -> None:
        original = getattr(target, attribute)

        def timed(*args, **kwargs):
            start = perf_counter_ns()
            try:
                return original(*args, **kwargs)
            finally:
                self.elapsed_ns[label] += perf_counter_ns() - start
                self.calls[label] += 1

        stack.enter_context(patch.object(target, attribute, new=timed))

    def reset(self) -> None:
        self.elapsed_ns.clear()
        self.calls.clear()

    def sample(self) -> dict[str, float]:
        return {f"{name}_ms": elapsed / 1e6 for name, elapsed in self.elapsed_ns.items()}


def summarize(samples: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    names = sorted({name for sample in samples for name in sample})
    summary = {}
    for name in names:
        values = [row.get(name, 0.0) for row in samples]
        summary[name] = {
            "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95)),
        }
    return summary


def run_latency(image, provider, segmenter, read_memory, warm_count: int) -> dict:
    timer = OperationTimer()

    def one_pass() -> dict[str, float]:
        timer.reset()
        start = perf_counter_ns()
        geometry = provider.detect(image)
        detected = perf_counter_ns()
        if geometry is None:
            raise RuntimeError("No face in benchmark image.")
        segmenter.segment(image, geometry)
        segmented = perf_counter_ns()
        geometry_ms = (detected - start) / 1e6
        stages = timer.sample()
        face_ms = stages["face_detection_ms"]
        landmark_ms = stages["landmark_estimation_ms"]
        return {
            "face_detection_ms": face_ms,
            "landmark_estimation_ms": landmark_ms,
            "geometry_overhead_ms": geometry_ms - face_ms - landmark_ms,
            "geometry_total_ms": geometry_ms,
            "segmentation_ms": (segmented - detected) / 1e6,
            "total_ms": (segmented - start) / 1e6,
        }

    with ExitStack() as stack:
        if isinstance(provider, ClassicalHaarGeometryProvider):
            timer.measure(stack, provider, "_detect_face_boxes", "face_detection")
            timer.measure(stack, provider, "_detect_eye_in_roi", "landmark_estimation")
            timer.measure(stack, classical, "build_anatomical_geometry", "landmark_estimation")
        else:
            timer.measure(stack, provider, "_detect_with_yunet", "face_detection")
            timer.measure(stack, provider, "_estimate_landmarks", "landmark_estimation")
        cold = one_pass()
        after_cold = read_memory()
        discarded_warmups = [one_pass() for _ in range(5)]
        samples = [one_pass() for _ in range(warm_count)]
    return {
        "cold_ms": cold,
        "memory_after_cold": after_cold,
        "memory_after_warm": read_memory(),
        "discarded_warmup_samples_ms": discarded_warmups,
        "warm_samples_ms": samples,
        "warm_summary_ms": summarize(samples),
    }


def grabcut_resolution_probe(grabcut_input: tuple, iterations: int = 12) -> dict:
    """Compare kernel resolutions on the captured inputs, without modifying the segmenter."""
    color, initial, grabcut_iterations = grabcut_input
    height, width = initial.shape
    options = []
    baseline = None
    for cap in (max(height, width), 192, 160):
        scale = min(1.0, cap / max(height, width))
        size = (round(width * scale), round(height * scale))
        resized = cv2.resize(color, size, interpolation=cv2.INTER_AREA)
        seed = cv2.resize(initial, size, interpolation=cv2.INTER_NEAREST)
        elapsed = []
        for repeat in range(iterations):
            mask = seed.copy()
            bg = np.zeros((1, 65), dtype=np.float64)
            fg = np.zeros((1, 65), dtype=np.float64)
            cv2.setRNGSeed(repeat)
            start = perf_counter_ns()
            cv2.grabCut(resized, mask, None, bg, fg, grabcut_iterations, cv2.GC_INIT_WITH_MASK)
            elapsed.append((perf_counter_ns() - start) / 1e6)
        restored = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
        foreground = (restored == cv2.GC_FGD) | (restored == cv2.GC_PR_FGD)
        if baseline is None:
            baseline = foreground
        intersection = int(np.count_nonzero(baseline & foreground))
        union = int(np.count_nonzero(baseline | foreground))
        options.append(
            {
                "input_size_wh": list(size),
                "kernel_samples_ms": elapsed,
                "kernel_median_ms": float(np.median(elapsed)),
                "kernel_p95_ms": float(np.percentile(elapsed, 95)),
                "foreground_iou_vs_current_resolution": intersection / union if union else 1.0,
            }
        )
    return {"source_mask_shape_hw": [height, width], "variants": options}


def optimization_probes(image, geometry, segmenter, count: int) -> dict:
    """Test isolated alternatives against the existing pipeline on one portrait."""
    shape = image.shape[:2]
    face = geometry.contours["face_oval"]
    raster = segmentation._rasterize_polygon(shape, face)
    sigma = max(1.5, 0.035 * max(12.0, geometry.interocular_distance))
    pad = math.ceil(3.0 * sigma)
    x, y, w, h = cv2.boundingRect(np.rint(face).astype(np.int32))
    x1, y1 = max(0, x - pad), max(0, y - pad)
    x2, y2 = min(shape[1], x + w + pad), min(shape[0], y + h + pad)
    masks = segmenter.segment(image, geometry)
    clipped_rgb = np.clip(image, 0.0, 1.0).astype(np.float32, copy=False)

    samples = []
    for _ in range(count):
        start = perf_counter_ns()
        full = gaussian_blur(raster, sigma)
        after_full = perf_counter_ns()
        roi = segmentation._feather_mask(raster, sigma)
        after_roi = perf_counter_ns()
        samples.append(
            {
                "full_gaussian_ms": (after_full - start) / 1e6,
                "roi_gaussian_with_restore_ms": (after_roi - after_full) / 1e6,
            }
        )

    conversion_overlay = []
    for _ in range(count):
        start = perf_counter_ns()
        original_conversion = np.clip(clipped_rgb * 255.0, 0.0, 255.0).astype(np.uint8)
        after_original = perf_counter_ns()
        simplified_conversion = (clipped_rgb * 255.0).astype(np.uint8)
        after_simplified = perf_counter_ns()
        render_inspection_overlay(image, geometry, masks)
        after_render = perf_counter_ns()
        conversion_overlay.append(
            {
                "rgb_to_uint8_with_second_clip_ms": (after_original - start) / 1e6,
                "rgb_to_uint8_after_initial_clamp_ms": (after_simplified - after_original) / 1e6,
                "overlay_using_existing_combined_masks_ms": (after_render - after_simplified) / 1e6,
            }
        )
    return {
        "roi_gaussian_shape_hw": [y2 - y1, x2 - x1],
        "roi_gaussian_halo_pixels": pad,
        "roi_gaussian_bitwise_equal": bool(np.array_equal(full, roi)),
        "roi_gaussian_max_abs_error": float(np.max(np.abs(full - roi))),
        "roi_gaussian_samples_ms": samples,
        "roi_gaussian_summary_ms": summarize(samples),
        "rgb_conversion_bitwise_equal": bool(
            np.array_equal(original_conversion, simplified_conversion)
        ),
        "conversion_overlay_samples_ms": conversion_overlay,
        "conversion_overlay_summary_ms": summarize(conversion_overlay),
        "combined_compositor": profile_compositor(image, geometry, masks, count),
    }


def profile_compositor(image, geometry, masks, count: int) -> dict:
    """Time the old and new layer blends with identical cached masks and overlays."""

    def full_frame_layer(canvas, mask, opacity, color):
        weight = (mask * opacity)[:, :, None]
        return canvas * (1.0 - weight) + np.array(color, dtype=np.float32) * weight

    reference = render = None
    comparison = {}
    for label, layer in (
        ("full_frame_reference", full_frame_layer),
        ("bounded_compositor", inspector._blend_mask_layer),
    ):
        timer = OperationTimer()
        samples = []
        with patch.object(inspector, "_blend_mask_layer", new=layer), ExitStack() as stack:
            timer.measure(stack, inspector, "_blend_mask_layer", "blend")
            render_inspection_overlay(image, geometry, masks)
            for _ in range(count):
                timer.reset()
                start = perf_counter_ns()
                render = render_inspection_overlay(image, geometry, masks)
                total_ms = (perf_counter_ns() - start) / 1e6
                samples.append({"total_ms": total_ms, **timer.sample()})
        if reference is None:
            reference = render
        comparison[label] = {"samples_ms": samples, "summary_ms": summarize(samples)}
    if not np.array_equal(reference, render):
        raise RuntimeError("Combined compositor output differs from the full-frame reference.")
    return comparison | {"bitwise_equal": True}


def run_profile(image, geometry, segmenter, count: int) -> dict:
    timer = OperationTimer()
    samples = []
    captured = []
    native_grabcut = cv2.grabCut

    def capture_grabcut(color, mask, rect, bg, fg, iterations, mode):
        if not captured:
            captured.append((color.copy(), mask.copy(), iterations))
        return native_grabcut(color, mask, rect, bg, fg, iterations, mode)

    with patch.object(cv2, "grabCut", new=capture_grabcut):
        segmenter.segment(image, geometry)

    with ExitStack() as stack:
        for target, name, label in (
            (segmenter, "_segment_hair", "hair_inclusive"),
            (segmenter, "_segment_skin", "adaptive_skin_inclusive"),
            (segmenter, "_segment_lips_and_mouth", "lips_inclusive"),
            (segmentation, "gaussian_blur", "gaussian_feathering"),
            (segmentation, "_feather_mask", "bounded_feathering_inclusive"),
            (segmentation, "_rasterize_polygon", "contour_rasterization"),
            (cv2, "grabCut", "grabcut"),
            (cv2, "morphologyEx", "morphology"),
            (cv2, "connectedComponentsWithStats", "connected_components"),
            (cv2, "resize", "resize"),
            (np, "zeros", "explicit_array_construction"),
            (np, "empty", "explicit_array_construction"),
            (np, "full", "explicit_array_construction"),
            (np, "stack", "explicit_array_construction"),
            (np, "vstack", "explicit_array_construction"),
            (np, "ascontiguousarray", "contiguous_conversion"),
        ):
            timer.measure(stack, target, name, label)
        for _ in range(count):
            timer.reset()
            start = perf_counter_ns()
            segmenter.segment(image, geometry)
            stages = timer.sample()
            stages["total_segmentation_ms"] = (perf_counter_ns() - start) / 1e6
            stages["hair_excluding_grabcut_ms"] = stages["hair_inclusive_ms"] - stages.get(
                "grabcut_ms", 0.0
            )
            samples.append(stages)
    return {
        "profile_samples_ms": samples,
        "profile_summary_ms": summarize(samples),
        "calls_last_sample": dict(timer.calls),
        "grabcut_resolution_probe": grabcut_resolution_probe(captured[0]) if captured else None,
        "isolated_optimization_probes": optimization_probes(image, geometry, segmenter, count),
    }


def run_allocations(image, geometry, segmenter, count: int, read_memory) -> dict:
    """Collect Python-traced memory and copy/conversion timings outside the latency runs."""
    segmenter.segment(image, geometry)
    memory_before = read_memory()
    traced = []
    for _ in range(count):
        tracemalloc.start()
        try:
            masks = segmenter.segment(image, geometry)
            current, peak = tracemalloc.get_traced_memory()
            traced.append({"retained_bytes": current, "peak_bytes": peak})
            del masks
        finally:
            tracemalloc.stop()
    memory_after = read_memory()

    with cProfile.Profile() as profiler:
        for _ in range(count):
            segmenter.segment(image, geometry)
    conversion_stats = [
        {"operation": fn[2], "calls": calls, "own_ms": own * 1000, "inclusive_ms": total * 1000}
        for fn, (_, calls, own, total, _) in pstats.Stats(profiler).stats.items()
        if "numpy.ndarray" in fn[2] and any(f"'{name}'" in fn[2] for name in ("astype", "copy"))
    ]
    return {
        "python_traced_samples": traced,
        "memory_before_tracing": memory_before,
        "memory_after_tracing": memory_after,
        "copy_and_cast_calls_from_cprofile": conversion_stats,
    }


def run_worker(args: argparse.Namespace) -> dict:
    cv2.setNumThreads(args.opencv_threads)
    cv2.setRNGSeed(0)
    image = load_image(args.image, max_dimension=args.max_dimension)
    segmenter = ClassicalSegmentationProvider()
    read_memory = windows_memory_reader()
    baseline = read_memory()
    start = perf_counter_ns()
    if args.provider == "classical_haar":
        provider = ClassicalHaarGeometryProvider()
    else:
        provider = OnnxFaceLandmarkerProvider(allow_download=False)
    initialization_ms = (perf_counter_ns() - start) / 1e6
    with provider:
        metadata = {
            "pid": os.getpid(),
            "provider": args.provider,
            "mode": args.worker,
            "image_shape_hwc": list(image.shape),
            "python": sys.version.split()[0],
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "logical_processors": os.cpu_count(),
            "opencv_threads": cv2.getNumThreads(),
            "thread_environment": {key: os.environ.get(key) for key in THREAD_ENV},
            "initialization_ms": initialization_ms,
            "memory_before_provider": baseline,
            "memory_after_provider": read_memory(),
        }
        if isinstance(provider, OnnxFaceLandmarkerProvider):
            session = provider._session
            assert session is not None
            options = session.get_session_options()
            metadata["onnx_configuration"] = {
                "providers": session.get_providers(),
                "intra_op_threads": options.intra_op_num_threads,
                "inter_op_threads": options.inter_op_num_threads,
                "execution_mode": str(options.execution_mode),
            }
        if args.worker == "latency":
            result = run_latency(image, provider, segmenter, read_memory, args.warm)
        else:
            geometry = provider.detect(image)
            if geometry is None:
                raise RuntimeError("No face in profiling image.")
            if args.worker == "profile":
                result = run_profile(image, geometry, segmenter, args.profile_samples)
            else:
                result = run_allocations(
                    image, geometry, segmenter, args.profile_samples, read_memory
                )
    return metadata | result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=Path("sample.jpg"))
    parser.add_argument("--output", type=Path, default=Path("results/phase2-benchmark.json"))
    parser.add_argument("--max-dimension", type=int, default=800)
    parser.add_argument("--opencv-threads", type=int, default=1)
    parser.add_argument("--warm", type=int, default=100)
    parser.add_argument("--profile-samples", type=int, default=12)
    parser.add_argument("--worker", choices=WORKERS, help=argparse.SUPPRESS)
    parser.add_argument("--provider", choices=PROVIDERS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.max_dimension, args.opencv_threads, args.profile_samples) <= 0 or args.warm < 100:
        parser.error(
            "Dimensions, threads and profile samples must be positive. Use 100+ warm runs."
        )
    if args.worker:
        if args.provider is None:
            parser.error("--worker requires --provider.")
        print(json.dumps(run_worker(args), allow_nan=False))
        return 0
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}. Use a new path.")

    report = {
        "image": str(args.image),
        "config": {
            "warm_iterations": args.warm,
            "discarded_warmups_after_first_pass": 5,
            "profile_samples": args.profile_samples,
            "max_dimension": args.max_dimension,
        },
        "latency_boundary": "Preloaded RGB image to geometry and nine masks; no overlay or GUI.",
        "landmark_boundary": {
            "classical_haar": "Haar eye searches plus anatomical landmark/contour construction.",
            "onnx_landmarker": "ROI crop, ONNX run, inverse mapping and geometry construction.",
        },
        "runs": [],
    }
    for worker in WORKERS:
        for provider in PROVIDERS:
            print(f"Running {worker} for {provider} in a fresh process...", flush=True)
            child = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(Path(__file__).resolve()),
                    "--image",
                    str(args.image),
                    "--max-dimension",
                    str(args.max_dimension),
                    "--opencv-threads",
                    str(args.opencv_threads),
                    "--warm",
                    str(args.warm),
                    "--profile-samples",
                    str(args.profile_samples),
                    "--worker",
                    worker,
                    "--provider",
                    provider,
                ],
                env=os.environ | dict.fromkeys(THREAD_ENV, "1"),
                capture_output=True,
                text=True,
                check=False,
            )
            if child.returncode:
                raise RuntimeError(f"{worker}/{provider} failed.\n{child.stderr}\n{child.stdout}")
            report["runs"].append(json.loads(child.stdout))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
    print(f"Saved raw samples and measurements to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
