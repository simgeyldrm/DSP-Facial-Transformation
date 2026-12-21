"""Deterministic 30 Hz offline A/B replay with one bounded analysis slot."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np
from demo_live import COMBINED, affine, snapshot

from dsp_facial_studio.core.image_io import load_image
from dsp_facial_studio.live_analysis import TemporalPolicy, hybrid_live_analyzer, project_analysis
from dsp_facial_studio.live_session import LiveRenderer
from dsp_facial_studio.live_tracking import HybridMotionTracker, refresh_delay
from dsp_facial_studio.vision.model_registry import sha256_file

POLICY = TemporalPolicy()
FPS = 30
INFERENCE_MS = 55
MARKS = {("motion", 12), ("recovery", 8), ("recovery", 15), ("recovery", 23), ("recovery", 30)}
PRIOR_TRACKING_SHA256 = "473067387235512288fdbd870b5ea275b527dc453d30236be6b260ead0bbb8c6"


@dataclass
class Sample:
    label: str
    image: np.ndarray
    target: np.ndarray | None = None
    truth: np.ndarray | None = None
    hard_loss: bool = False


def anchors(eyes):
    return np.asarray((eyes.left, eyes.right)) if eyes is not None else None


def scenes(image, origins, mouth):
    rng = np.random.default_rng(488)
    still = [
        Sample(
            "Sensor noise",
            np.clip(image + rng.normal(0, 0.004, image.shape).astype(np.float32), 0, 1),
            origins,
        )
        for _ in range(21)
    ]
    motion = []
    for i in range(36):
        p = 2 * np.pi * 1.15 * i / FPS
        raster, m = affine(
            image,
            shift=(16.5 * np.sin(p), 5 * np.sin(0.75 * p)),
            angle=5.4 * np.sin(0.72 * p),
            scale=1 + 0.04 * np.sin(0.57 * p),
        )
        gain = 0.57 if 9 <= i < 20 else 1.0
        motion.append(
            Sample(
                "Move + dim" if gain < 1 else "Translate / roll / scale",
                raster * gain,
                origins @ m[:, :2].T + m[:, 2],
                m,
            )
        )

    x, y = map(round, mouth)
    mask = image.copy()
    mask[y - 17 : y + 17, x - 35 : x + 35] = (0.28, 0.29, 0.30)
    blur = cv2.GaussianBlur(image, (0, 0), 5.6)
    blank = np.full_like(image, 0.93)
    recovery = []
    for i in range(38):
        if 6 <= i < 11:
            recovery.append(Sample("Mouth covered", mask))
        elif 13 <= i < 18:
            recovery.append(Sample("Heavy blur", blur, hard_loss=True))
        elif 21 <= i < 27:
            recovery.append(Sample("Scene cut", blank, hard_loss=True))
        else:
            recovery.append(Sample("Face returned" if i >= 27 else "Clear face", image, origins))

    h, w = image.shape[:2]
    corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    ys, xs = np.indices((h, w), dtype=np.float32)
    mouth_weight = np.exp(-0.5 * (((xs - x) / 23) ** 2 + ((ys - y) / 13) ** 2))
    deformation = []
    for i in range(30):
        strength = np.sin(np.pi * (i % 10) / 10)
        if i < 20:
            offsets = (
                [[29, 10], [-24, -14], [-23, 17], [29, -9]]
                if i < 10
                else [[-17, 27], [17, 27], [-7, -12], [7, -12]]
            )
            matrix = cv2.getPerspectiveTransform(
                corners, corners + np.asarray(offsets, dtype=np.float32) * np.float32(strength)
            )
            raster = cv2.warpPerspective(image, matrix, (w, h), borderMode=cv2.BORDER_REFLECT)
            label = "Yaw proxy" if i < 10 else "Pitch proxy"
        else:
            raster = cv2.remap(
                image,
                xs + np.float32(3 * strength) * mouth_weight,
                ys + np.float32(11 * strength) * mouth_weight,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT,
            )
            label = "Expression proxy"
        deformation.append(Sample(label, raster))
    return {"stationary": still, "motion": motion, "recovery": recovery, "deformation": deformation}


def overlap(projected, nominal, matrix, shape):
    if projected is None or nominal is None or matrix is None:
        return None
    output = []
    for after, before in zip(projected, nominal, strict=True):
        expected = cv2.warpAffine(before, matrix, shape[::-1], borderMode=cv2.BORDER_CONSTANT)
        a, b = after >= 0.35, expected >= 0.35
        union = np.count_nonzero(a | b)
        output.append(float(np.count_nonzero(a & b) / union) if union else None)
    return output


def replay(name, samples, tracker, analysis_for, reference_lips):
    renderer = LiveRenderer()
    key = pending = last_attempt = None
    floor = 0
    records, selected = [], {}
    for i, sample in enumerate(samples):
        current_ms = i * 1000 / FPS
        current = snapshot(sample.image, i, i / FPS)
        if pending is not None and current_ms >= pending[0]:
            if pending[1].sequence >= floor:
                key = pending[1]
            pending = None
        start = perf_counter_ns()
        if tracker is None:
            projection = project_analysis(key, current, POLICY) if key is not None else None
        else:
            decision = tracker.update(key, current, POLICY)
            projection = decision.projection
            if decision.retire_keyframe:
                floor = current.sequence
                key = last_attempt = None
        tracked = perf_counter_ns()
        delay = refresh_delay(
            key,
            projection,
            current.captured_ns,
            POLICY,
            needs_lips=True,
            needs_glasses=True,
            adaptive=tracker is not None,
        )
        requested = (
            pending is None
            and delay is not None
            and (last_attempt is None or current_ms - last_attempt >= 1000 * delay)
        )
        output, support, _, effects = renderer.render(current, COMBINED, projection)
        rendered = perf_counter_ns()
        if requested:
            last_attempt = current_ms
            pending = (current_ms + INFERENCE_MS, analysis_for(i))
        if not np.array_equal(output[~support], current.rgb[~support]):
            raise AssertionError("Rendered pixels escaped current-frame support.")
        if not effects and not np.array_equal(output, current.rgb):
            raise AssertionError("A fallback frame differs from its current input.")
        if (name, i) in MARKS:
            selected[i] = (output, tuple(effects))
        observed = (
            anchors(projection.eyes) if projection is not None and "glasses" in effects else None
        )
        target = sample.target
        records.append(
            {
                "ms": current_ms,
                "label": sample.label,
                "effects": effects,
                "requested": requested,
                "source_key_sequence": key.sequence if key else None,
                "stale": bool(
                    effects and (sample.hard_loss or key is None or key.sequence < floor)
                ),
                "exact_fallback": True if not effects else None,
                "tracking_ms": (tracked - start) / 1e6,
                "processing_ms": (rendered - start) / 1e6,
                "eyes": observed.tolist() if observed is not None else None,
                "target": target.tolist() if target is not None else None,
                "anchor_error_px": float(np.linalg.norm(observed - target, axis=1).mean())
                if observed is not None and target is not None
                else None,
                "lip_and_inner_mouth_iou": overlap(
                    projection.lips, reference_lips, sample.truth, current.rgb.shape[:2]
                )
                if projection is not None and "lipstick" in effects
                else None,
            }
        )
    return records, selected


def stats(values):
    return (
        {"median": float(np.median(values)), "p95": float(np.percentile(values, 95))}
        if values
        else None
    )


def lag(rows, common):
    t = np.array([r["ms"] for r in rows])
    target = np.array([np.asarray(r["target"]).mean(axis=0)[0] for r in rows])
    use = [i for i in common if 3 <= i < len(rows) - 3]
    if len(use) < 8:
        return None
    measured = np.array([np.asarray(rows[i]["eyes"]).mean(axis=0)[0] for i in use])
    offsets = np.arange(-65.0, 66.0, 1.0)
    residuals = [np.std(measured - np.interp(t[use] - offset, t, target)) for offset in offsets]
    return float(offsets[int(np.argmin(residuals))])


def summarize(clips, common_motion):
    still, motion, recovery = (clips[key] for key in ("stationary", "motion", "recovery"))
    rows = [row for clip in clips.values() for row in clip]
    quiet = np.asarray([r["eyes"] for r in still[5:] if r["eyes"] is not None])
    resumed = [r["ms"] - recovery[27]["ms"] for r in recovery[27:] if len(r["effects"]) == 2]
    masks = [r["lip_and_inner_mouth_iou"] for r in motion if r["lip_and_inner_mouth_iou"]]
    return {
        "stationary_p95_jitter_px": float(
            np.percentile(np.linalg.norm(quiet - np.median(quiet, axis=0), axis=2), 95)
        )
        if quiet.size
        else None,
        "motion_anchor_error_px": stats(
            [r["anchor_error_px"] for r in motion if r["anchor_error_px"] is not None]
        ),
        "paired_motion_anchor_error_px": stats(
            [motion[i]["anchor_error_px"] for i in common_motion]
        ),
        "paired_motion_horizontal_lag_ms": lag(motion, common_motion),
        "motion_fallback_rate": sum(not r["effects"] for r in motion) / len(motion),
        "motion_both_effects_rate": sum(len(r["effects"]) == 2 for r in motion) / len(motion),
        "accepted_motion_frames": sum(bool(r["effects"]) for r in motion),
        "accepted_total_frames": sum(bool(r["effects"]) for r in rows),
        "total_frames": len(rows),
        "median_outer_lip_inner_mouth_iou": [
            float(np.median(values)) if values else None
            for values in ([v[j] for v in masks if v[j] is not None] for j in range(2))
        ],
        "post_cut_recovery_ms": resumed[0] if resumed else None,
        "stale_overlays": sum(r["stale"] for r in rows),
        "exact_fallback_count": sum(r["exact_fallback"] is True for r in rows),
        "analysis_requests": sum(r["requested"] for r in rows),
        "tracking_ms": stats([r["tracking_ms"] for r in rows]),
        "tracking_and_render_ms": stats([r["processing_ms"] for r in rows]),
    }


def save_comparison(path, images, comparison):
    rows = []
    for mode, label in comparison:
        panels = []
        for key, title in zip(
            sorted(MARKS),
            ("Motion + dim", "Mouth covered", "Heavy blur", "Scene cut", "Recovered"),
            strict=True,
        ):
            rgb, effects = images[mode][key]
            rgb = cv2.resize(rgb, (215, 165), interpolation=cv2.INTER_AREA)
            tile = cv2.copyMakeBorder(
                np.rint(rgb * 255).astype(np.uint8),
                27,
                1,
                1,
                1,
                cv2.BORDER_CONSTANT,
                value=(25, 25, 25),
            )
            letters = "+".join(e[0].upper() for e in effects) or "raw"
            cv2.putText(
                tile,
                f"{label} / {title} / {letters}",
                (7, 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.43,
                (238,) * 3,
                1,
                cv2.LINE_AA,
            )
            panels.append(tile)
        rows.append(np.hstack(panels))
    if not cv2.imwrite(str(path), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR)):
        raise OSError(f"Could not write {path}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=Path("sample.png"))
    parser.add_argument("--output", type=Path, default=Path("results/phase4f3"))
    parser.add_argument("--prior-filter", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    source = load_image(args.image, max_dimension=480)
    analyzer = hybrid_live_analyzer()
    factories = {
        "previous": lambda: None,
        "unfiltered": lambda: HybridMotionTracker(smooth=False),
        "one_euro": HybridMotionTracker,
    }
    comparison = (("previous", "Prior"), ("one_euro", "Hybrid"))
    if args.prior_filter is not None:
        if sha256_file(args.prior_filter) != PRIOR_TRACKING_SHA256:
            raise ValueError("Prior filter does not match the reviewed Phase 4F.3 source.")
        name = "_prior_live_tracking"
        spec = importlib.util.spec_from_file_location(name, args.prior_filter)
        if spec is None or spec.loader is None:
            raise ValueError("Prior filter must be a Python module.")
        prior = importlib.util.module_from_spec(spec)
        sys.modules[name] = prior
        spec.loader.exec_module(prior)
        factories.pop("previous")
        factories["filtered"] = prior.HybridMotionTracker
        comparison = (("filtered", "Filtered"), ("one_euro", "Refined"))
    modes = tuple(factories)
    rows = {mode: {} for mode in modes}
    selected = {mode: {} for mode in modes}
    times = []
    try:
        ref = analyzer.analyze(snapshot(source, 0, 0.0), True)
        if ref.geometry is None or ref.glasses_pose is None or ref.lips is None:
            raise ValueError("The local portrait must support both effects with ONNX.")
        eyes = np.array(
            [ref.geometry.landmarks[k] for k in ("left_eye_center", "right_eye_center")]
        )
        for clip, scene in scenes(source, eyes, ref.geometry.landmarks["mouth_center"]).items():
            cache = {}

            def analysis_for(index, cache=cache, scene=scene):
                if index not in cache:
                    cache[index] = analyzer.analyze(
                        snapshot(scene[index].image, index, index / FPS), True
                    )
                    times.append(cache[index].total_ms)
                return cache[index]

            for mode in modes:
                reports, frames = replay(clip, scene, factories[mode](), analysis_for, ref.lips)
                rows[mode][clip] = reports
                selected[mode].update({(clip, i): result for i, result in frames.items()})
    finally:
        analyzer.close()
    common = [
        i
        for i in range(len(rows[modes[0]]["motion"]))
        if all(rows[mode]["motion"][i]["anchor_error_px"] is not None for mode in modes)
    ]
    summary = {mode: summarize(clips, common) for mode, clips in rows.items()}
    if summary["one_euro"]["stale_overlays"]:
        raise AssertionError("Hybrid tracker displayed a stale overlay on a labelled loss frame.")
    args.output.mkdir(parents=True, exist_ok=True)
    save_comparison(args.output / "motion-comparison.png", selected, comparison)
    report = {
        "capture_hz": FPS,
        "simulated_inference_delay_ms": INFERENCE_MS,
        "paired_motion_frames": len(common),
        "source_sha256": sha256_file(args.image),
        "measured_model_and_mask_ms": stats(times),
        "summary": summary,
        "frames": rows,
    }
    (args.output / "motion-replay.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
