"""Offline bounded single-slot replay. Only aggregate errors, codes and timings leave RAM."""

import argparse
import json
from collections import Counter
from dataclasses import replace
from functools import partial
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np
from PySide6.QtWidgets import QApplication
from replay_motion_tracking import (
    COMBINED,
    FPS,
    INFERENCE_MS,
    POLICY,
    anchors,
    scenes,
    snapshot,
    stats,
)

from dsp_facial_studio.core.image_io import load_image
from dsp_facial_studio.effects.gl_eyewear import EyewearRenderer, make_surface
from dsp_facial_studio.effects.glasses import GlassesSettings
from dsp_facial_studio.live_analysis import hybrid_live_analyzer
from dsp_facial_studio.live_diagnostics import reason
from dsp_facial_studio.live_session import LiveRenderer
from dsp_facial_studio.live_tracking import HybridMotionTracker, refresh_delay
from dsp_facial_studio.vision.compute import ComputeConfig


def replay(samples, analyzer, renderer, *, direct=False, recipe=COMBINED):
    analysis_ms = []
    total_ms = []
    visible, errors, costs = [], [], []
    tracking = []
    original = 0
    losses = Counter()
    backends = Counter()
    key = pending = attempt = None
    floor = 0
    tracker = HybridMotionTracker()
    requests = 0
    lips = 0
    for i, sample in enumerate(samples):
        frame = snapshot(sample.image, i, i / FPS)
        now = 1000 * i / FPS
        if pending and pending[0] <= now:
            if pending[1].sequence >= floor:
                key = pending[1]
            pending = None
        begin = perf_counter_ns()
        if direct:
            key = analyzer.analyze(frame, recipe.needs_lips)
            analysis_ms.append(key.total_ms)
            requests += 1
        start = perf_counter_ns()
        decision = tracker.update(key, frame, POLICY)
        tracking.append((perf_counter_ns() - start) / 1e6)
        projection = decision.projection
        if decision.retire_keyframe:
            floor = frame.sequence
            key = attempt = None
        delay = refresh_delay(
            key,
            projection,
            frame.captured_ns,
            POLICY,
            needs_lips=recipe.needs_lips,
            adaptive=True,
            needs_glasses=True,
        )
        if (
            not direct
            and not pending
            and delay is not None
            and (attempt is None or now - attempt >= 1000 * delay)
        ):
            attempt = now
            pending = (now + INFERENCE_MS, analyzer.analyze(frame, recipe.needs_lips))
            requests += 1
        start = perf_counter_ns()
        rgb, support, warnings, applied = renderer.render(frame, recipe, projection)
        if direct:
            total_ms.append((perf_counter_ns() - begin) / 1e6)
        ms = (perf_counter_ns() - start) / 1e6
        if (
            (sample.hard_loss and applied)
            or (applied and (key is None or key.sequence < floor))
            or not np.array_equal(frame.rgb[~support], rgb[~support])
            or (not applied and not np.array_equal(frame.rgb, rgb))
        ):
            raise AssertionError("Stale or off-support effect")
        original += int(not applied)
        lips += int("lipstick" in applied)
        visible.append("glasses" in applied)
        if visible[-1]:
            costs.append(ms)
            backends[renderer.eyewear_renderer] += 1
            if sample.target is not None:
                errors.append(
                    float(np.linalg.norm(anchors(projection.eyes) - sample.target, axis=1).mean())
                )
        else:
            losses.update([reason(warnings[-1]) if warnings else "pending"])
    return dict(
        frames=len(samples),
        glasses=sum(visible),
        lipstick=lips,
        transitions=sum(a != b for a, b in zip(visible, visible[1:], strict=False)),
        anchor_error_px=stats(errors),
        active_render_ms=stats(costs),
        direct_analysis_ms=stats(analysis_ms),
        direct_total_ms=stats(total_ms),
        tracking_ms=stats(tracking),
        exact_original=original,
        hard_loss_frames=sum(int(sample.hard_loss) for sample in samples),
        losses=losses,
        backends=backends,
        requests=requests,
        visibility="".join("1" if v else "0" for v in visible),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direct", action="store_true")
    parser.add_argument("--gold-only", action="store_true")
    parser.add_argument("--compute", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    recipe = (
        replace(COMBINED, lipstick=None, glasses=GlassesSettings("glasses.gold-frame"))
        if args.gold_only
        else COMBINED
    )
    app = QApplication.instance() or QApplication([])
    cv2.setNumThreads(1)
    surface = make_surface()
    analyzer = hybrid_live_analyzer(ComputeConfig(args.compute))
    renderer = LiveRenderer(eyewear_factory=partial(EyewearRenderer, surface, requested="opengl"))
    try:
        output = dict(
            hz=FPS,
            simulated_analysis_ms=None if args.direct else INFERENCE_MS,
            recipe="gold" if args.gold_only else "black_and_lipstick",
        )
        for size in (480, 640):
            image = load_image(Path("sample.png"), max_dimension=size)
            current = snapshot(image, 0, 0)
            first = analyzer.analyze(current, recipe.needs_lips)
            output.setdefault("first_analysis_ms", first.total_ms)
            output["provider"] = first.inference.primary
            if first.glasses_pose is None:
                raise ValueError(first.pose_warning or "Expected hybrid geometry")
            projection = HybridMotionTracker().update(first, current, POLICY).projection
            start = perf_counter_ns()
            renderer.render(current, recipe, projection)
            output.setdefault("first_render_ms", (perf_counter_ns() - start) / 1e6)
            output["opengl_device"] = renderer.gl_device
            landmarks = first.geometry.landmarks
            origins = np.array([landmarks[k] for k in ("left_eye_center", "right_eye_center")])
            clips = scenes(image, origins, landmarks["mouth_center"])
            clips["fast"] = clips["motion"][::2] * 2
            clips["contrast"] = [
                replace(
                    sample,
                    image=(sample.image / (0.57 if sample.label == "Move + dim" else 1.0))
                    * float(0.30 + 0.09 * np.cos(i * 0.62))
                    + 0.16,
                )
                for i, sample in enumerate(clips["motion"])
            ]
            output[size] = {
                name: replay(samples, analyzer, renderer, direct=args.direct, recipe=recipe)
                for name, samples in clips.items()
            }
        print(json.dumps(output))
    finally:
        renderer.close()
        analyzer.close()
        if surface:
            surface.destroy()
        app.processEvents()


if __name__ == "__main__":
    main()
