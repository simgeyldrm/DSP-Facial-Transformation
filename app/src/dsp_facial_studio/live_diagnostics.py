"""Opt-in live session trace. Never serialize frames, landmarks or free-form errors."""

from __future__ import annotations

import json
from collections import Counter, deque
from pathlib import Path
from threading import Lock
from time import perf_counter_ns, time_ns

# Translate existing presentation warnings at one boundary. Unknown text stays private.
_REASONS = {
    "Glasses pose failed": "pose_reprojection",
    "Glasses pose needs the 478": "landmark_topology",
    "Glasses pose needs confident": "landmark_confidence",
    "Glasses pose needs separated": "eye_spacing",
    "Glasses pose could": "pose_solver",
    "Glasses pose is outside": "pose_angle",
    "Head turned": "parallax",
    "Eye alignment": "eye_registration",
    "Eye detail": "eye_detail",
    "Waiting for post-loss": "eye_reacquire",
    "Face not detected": "no_face",
    "Scene cut": "scene_cut",
    "Facial analysis expired": "expired",
    "Facial geometry confidence": "landmark_confidence",
    "Face moved": "registration",
    "Insufficient consistent": "flow",
    "Face ranking": "face_ranking",
    "Face is blurred": "blur_occlusion",
    "Waiting for fresh": "loss_fence",
    "Mouth": "mouth_change",
    "Lip": "lip_support",
    "Live ONNX": "haar_fallback",
    "Asset eyewear obstructs": "gl_pupil",
    "Asset eyewear is not visible": "gl_occluded",
    "Asset eyewear bounds": "gl_bounds",
    "Glasses would obscure": "cpu_pupil",
    "Glasses projection": "cpu_projection",
}


def reason(text):
    return next((v for k, v in _REASONS.items() if text.startswith(k)), "other")


def outcome(applied):
    return "both" if len(applied) == 2 else applied[0] if applied else "original"


class LiveTrace:
    """Shared counters with a fixed-size tail. File I/O only after worker retirement."""

    def __init__(self):
        self._start = perf_counter_ns()
        self._lock = Lock()
        self._counts = Counter()
        self._events = deque(maxlen=4096)
        self._last = {}
        self._device = None

    def mark(self, stage, sequence, *codes, device=None, render_ms=None):
        with self._lock:
            if device:
                self._device = device
            if stage in ("published", "accepted", "paint"):
                previous = self._last.get(stage)
                if previous and previous != codes[0]:
                    self._counts[f"{stage}.transition.{previous}.{codes[0]}"] += 1
                self._last[stage] = codes[0]
            self._counts[stage] += 1
            for code in set(codes):
                self._counts[f"{stage}.{code}"] += 1
            self._events.append(
                (
                    (perf_counter_ns() - self._start) // 1_000_000,
                    sequence,
                    stage,
                    codes,
                    round(render_ms, 2) if render_ms is not None else None,
                )
            )

    def recipe(self, sequence, recipe):
        self.mark(
            "recipe",
            sequence,
            "lipstick_on" if recipe.needs_lips else "lipstick_off",
            recipe.glasses.preset_id
            if recipe.glasses and recipe.glasses.opacity
            else "glasses_off",
        )

    def published(self, result, gl_failed, recipe=None):
        codes = [outcome(result.applied), result.state.value, *result.renderers]
        if recipe and recipe.glasses and recipe.glasses.opacity:
            style = recipe.glasses.preset_id + ("+lipstick" if recipe.needs_lips else "")
            codes.extend(
                (style, style + (".visible" if "glasses" in result.applied else ".hidden"))
            )
        codes.extend(reason(w) for w in result.warnings)
        if any(
            " Using procedural CPU glasses. Glasses would obscure" in w for w in result.warnings
        ):
            codes.append("cpu_pupil")
        if gl_failed:
            codes.append("gl_failure")
        self.mark(
            "published",
            result.sequence,
            *codes,
            device=result.gl_device,
            render_ms=result.render_ms,
        )

    def save(self, folder=Path("results/live")):
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"session-{time_ns()}.json"
        with self._lock:
            data = dict(
                opengl_device=self._device,
                counts=self._counts,
                fields=["elapsed_ms", "sequence", "stage", "codes", "render_ms"],
                tail=list(self._events),
            )
            with path.open("x", encoding="utf-8") as stream:
                json.dump(data, stream, ensure_ascii=True, allow_nan=False)
        return path
