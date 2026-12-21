"""Matched offline CPU/CUDA model, Still Studio and Live Try-On workloads."""

from __future__ import annotations

import argparse
import json
import subprocess
from collections import Counter
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np
import onnxruntime as ort
from benchmark_phase2 import windows_memory_reader
from demo_live import COMBINED, affine, snapshot
from replay_motion_tracking import Sample, replay

from dsp_facial_studio.core.image_io import load_image
from dsp_facial_studio.effects.composition import EffectRecipe, TintPresetRef
from dsp_facial_studio.live_analysis import hybrid_live_analyzer
from dsp_facial_studio.live_tracking import HybridMotionTracker
from dsp_facial_studio.still_session import StillImageSession
from dsp_facial_studio.vision.compute import CUDA, ComputeConfig, ModelSession
from dsp_facial_studio.vision.model_registry import ensure_model_file, verify_model_file
from dsp_facial_studio.vision.selfie_segmentation import EXPORT, model_input


def measure(fn, count=30):
    samples = []
    for i in range(count + 4):
        start = perf_counter_ns()
        result = fn()
        if i >= 4:
            samples.append((perf_counter_ns() - start) / 1e6)
    return {"median": float(np.median(samples)), "p95": float(np.percentile(samples, 95))}, result


def vram():
    result = subprocess.run(
        ["nvidia-smi", "-i", "0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
        timeout=5,
    )
    return int(result.stdout.strip())


def model(path, tensor, compute, folder):
    options = ort.SessionOptions()
    options.log_severity_level = 3
    if path.name == EXPORT.filename:
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
    session = ModelSession(path, options, compute)
    feeds = {session.session.get_inputs()[0].name: tensor}
    latency, outputs = measure(lambda: session.run(None, feeds))
    details = {"providers": session.providers, "inference_ms": latency, "board_vram_mib": vram()}
    if compute.mode == "cuda":
        if CUDA not in session.providers:
            raise RuntimeError(f"CUDA comparison unavailable: {session.fallback_reason}")
        upload, device_input = measure(lambda: ort.OrtValue.ortvalue_from_numpy(tensor, "cuda", 0))
        binding = session.session.io_binding()
        binding.bind_ortvalue_input(next(iter(feeds)), device_input)
        for out in session.session.get_outputs():
            binding.bind_output(out.name, "cuda")
        kernel, _ = measure(lambda: session.session.run_with_iobinding(binding))
        download, _ = measure(binding.copy_outputs_to_cpu)
        details.update(upload_ms=upload, device_bound_run_ms=kernel, download_ms=download)
        del binding, device_input
    session = None
    options.enable_profiling = True
    options.profile_file_prefix = str(folder / path.stem)
    profiled = ModelSession(path, options, compute)
    profiled.run(None, feeds)
    profile = json.loads(Path(profiled.session.end_profiling()).read_text(encoding="utf-8"))
    nodes = [
        row["args"] for row in profile if row.get("cat") == "Node" and "provider" in row["args"]
    ]
    details["node_placement"] = dict(Counter(node["provider"] for node in nodes))
    details["cpu_ops"] = sorted({n["op_name"] for n in nodes if n["provider"] != CUDA})
    if compute.mode == "cuda" and not details["node_placement"].get(CUDA, 0):
        raise RuntimeError("CUDA registered but no profiled nodes executed on CUDA.")
    return details, outputs


def live(image, compute):
    samples = []
    for index in range(24):
        raster, _ = affine(
            image, shift=(11 * np.sin(index * 0.25), 1), angle=2 * np.sin(index * 0.15)
        )
        if 10 <= index < 14:
            raster = np.full_like(image, 0.93)
        samples.append(
            Sample(
                "motion" if index not in range(10, 14) else "cut",
                raster,
                hard_loss=index in range(10, 14),
            )
        )
    with_analyzer = hybrid_live_analyzer(compute)
    analyses = []

    def infer(i):
        key = with_analyzer.analyze(snapshot(samples[i].image, i, i / 30), True)
        analyses.append(key.total_ms)
        return key

    try:
        infer(0)  # warm the persistent model
        analyses.clear()
        rows, _ = replay("benchmark", samples, HybridMotionTracker(), infer, None)
        durations = [r["processing_ms"] for r in rows]
        return {
            "serialized_fps": len(rows) * 1000 / (sum(durations) + sum(analyses)),
            "analysis_median_ms": float(np.median(analyses)),
            "tracking_median_ms": float(np.median([r["tracking_ms"] for r in rows])),
            "tracking_render_median_ms": float(np.median(durations)),
            "tracking_render_p95_ms": float(np.percentile(durations, 95)),
            "fallback": sum(not r["effects"] for r in rows),
            "stale": sum(r["stale"] for r in rows),
            "effects": [r["effects"] for r in rows],
            "anchors": [r["eyes"] for r in rows],
        }
    finally:
        with_analyzer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("cpu", "cuda"))
    parser.add_argument("--output", type=Path, default=Path("results/phase4f4"))
    args = parser.parse_args()
    folder = args.output / args.mode
    folder.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    compute = ComputeConfig(args.mode, report=True)
    memory = windows_memory_reader()
    image = load_image("sample.png", max_dimension=640)
    report = {"ort": ort.__version__, "vram_before_mib": vram(), "ram_before": memory()}
    models = Path("models")
    segmentation = models / EXPORT.filename
    verify_model_file(segmentation, EXPORT)
    # Use the real portrait as the model tensor and preserve both input layouts.
    face = cv2.resize(image[160:445, 165:415], (256, 256)).transpose(2, 0, 1)[None].copy()
    report["landmarks"], landmark = model(
        ensure_model_file("face_landmarker"), face, compute, folder
    )
    report["segmentation"], masks = model(segmentation, model_input(image), compute, folder)
    recipe = EffectRecipe(
        hair_tint=TintPresetRef("hair.honey-blonde"),
        lipstick=COMBINED.lipstick,
        glasses=COMBINED.glasses,
    )
    with StillImageSession(enable_onnx=True, hybrid_quality=True, compute=compute) as session:

        def still():
            session.load_rgb(image)
            return session.render(recipe, use_cache=False)

        report["still_pipeline_ms"], rendered = measure(still, count=15)
        report["still_stage_ms_last"] = rendered.timings_ms
        if rendered.glasses_fit is None:
            raise RuntimeError(f"Still workload lost glasses: {rendered.warnings}")
        report["still_ram"] = memory()
        report["still_board_vram_mib"] = vram()
    report["live"] = {
        str(n): live(load_image("sample.png", max_dimension=n), compute) for n in (480, 640)
    }
    report["ram_final"] = memory()
    np.savez_compressed(
        folder / "parity.npz",
        landmarks=landmark[0],
        presence=landmark[1],
        logits=masks[0],
        rendered=rendered.image,
        support=rendered.effective_support,
    )
    (folder / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
