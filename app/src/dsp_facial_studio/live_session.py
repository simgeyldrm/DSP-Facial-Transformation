"""Bounded asynchronous FR13 preview using local, immutable frame snapshots."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from enum import StrEnum
from threading import Condition, Event, Lock, Thread, current_thread
from time import monotonic, perf_counter_ns

import numpy as np

from dsp_facial_studio.camera import (
    CapturedRGB,
    FrameSource,
    LiveFrame,
    PushFrameSource,
    SourceProperties,
    preview_rgb,
    resize_rgb8,
)
from dsp_facial_studio.effects.catalog import get_preset
from dsp_facial_studio.effects.contracts import LipstickParams
from dsp_facial_studio.effects.glasses import EyeAnchors, GlassesSettings, render_glasses
from dsp_facial_studio.effects.makeup import render_lipstick
from dsp_facial_studio.effects.pose_glasses import render_pose_glasses
from dsp_facial_studio.live_analysis import (
    KeyframeAnalysis,
    LiveAnalyzer,
    ProjectedAnalysis,
    TemporalPolicy,
    project_analysis,
)
from dsp_facial_studio.live_diagnostics import LiveTrace, reason
from dsp_facial_studio.live_tracking import HybridMotionTracker, refresh_delay
from dsp_facial_studio.vision.compute import InferenceStatus
from dsp_facial_studio.vision.contracts import CANONICAL_MASK_NAMES, SegmentationMasks

DEFAULT_TEMPORAL_POLICY = TemporalPolicy()


class LiveState(StrEnum):
    ACQUIRING = "acquiring"
    PENDING = "analysis_pending"
    CURRENT = "current_analysis"
    REUSED = "validated_reuse"
    INVALID = "invalid_analysis"
    NO_FACE = "face_not_detected"
    BYPASS = "effects_disabled"
    CAMERA_FAILURE = "camera_failure"
    WORKER_FAILURE = "worker_failure"
    STOPPING = "stopping"
    STOPPED = "stopped"


@dataclass(frozen=True)
class LiveRecipe:
    lipstick: LipstickParams | None = None
    glasses: GlassesSettings | None = None

    def __post_init__(self) -> None:
        if self.lipstick is not None and not isinstance(self.lipstick, LipstickParams):
            raise TypeError("Expected LipstickParams.")
        if self.glasses is not None and not isinstance(self.glasses, GlassesSettings):
            raise TypeError("Expected GlassesSettings.")

    @classmethod
    def from_presets(
        cls,
        lipstick_id: str | None = None,
        *,
        intensity: float | None = None,
        glasses: GlassesSettings | None = None,
    ) -> LiveRecipe:
        tint = None
        if lipstick_id is not None:
            preset = get_preset(lipstick_id)
            if preset.effect_type != "lipstick":
                raise ValueError("Select a lipstick preset.")
            tint = preset.parameters(intensity)
        elif intensity is not None:
            raise ValueError("Lipstick intensity requires a lipstick preset.")
        return cls(tint, glasses)

    @property
    def needs_lips(self) -> bool:
        return bool(self.lipstick and self.lipstick.intensity)

    @property
    def active(self) -> bool:
        return self.needs_lips or bool(self.glasses and self.glasses.opacity)


@dataclass(frozen=True, eq=False)
class LiveResult:
    generation: int
    sequence: int
    captured_ns: int
    published_ns: int
    state: LiveState
    rgb: np.ndarray
    support: np.ndarray
    analysis_sequence: int | None
    analysis_captured_ns: int | None
    warnings: tuple[str, ...]
    applied: tuple[str, ...]
    eyes: EyeAnchors | None
    tracked_features: int
    processing_ms: float
    tracking_ms: float
    render_ms: float
    analysis_ms: float | None
    original_rgb: np.ndarray
    source_shape: tuple[int, int]
    revision: int
    face_revision: int
    geometry_provider: str | None = None
    inference: InferenceStatus | None = None
    segmentation: str | None = None
    renderers: tuple[str, ...] = ()
    gl_device: str | None = None

    @property
    def frame_age_ms(self) -> float:
        return (self.published_ns - self.captured_ns) / 1e6


@dataclass(frozen=True)
class LiveStats:
    generation: int
    state: LiveState
    frames_captured: int
    frames_processed: int
    frames_published: int
    frame_overwrites: int
    invalidated_frames: int
    stale_renders: int
    analysis_started: int
    analysis_completed: int
    stale_analyses: int
    accepted_reuse: int
    fallback_frames: int
    last_analysis_ms: float | None
    source_properties: SourceProperties | None
    source_shape: tuple[int, int] | None
    preview_shape: tuple[int, int] | None
    capture_pending: bool
    analysis_pending: bool
    error: str | None
    revision: int
    face_revision: int
    capture_ended: bool
    workers_retired: bool


class LiveRenderer:
    """One render worker; retains only a shared zero mask for the active raster size."""

    def __init__(self, *, eyewear_factory=None) -> None:
        self._zero = np.empty((0, 0), np.float32)
        self._eyewear = eyewear_factory() if eyewear_factory is not None else None
        if hasattr(self._eyewear, "live"):
            self._eyewear.live = True
        self.eyewear_renderer = None

    @property
    def gl_device(self):
        return (
            getattr(self._eyewear, "device", None)
            if self.eyewear_renderer == "Asset OpenGL glasses"
            else None
        )

    @property
    def gl_failed(self):
        return (
            self.eyewear_renderer is not None
            and getattr(self._eyewear, "failure", None) is not None
        )

    def close(self):
        if self._eyewear is not None:
            self._eyewear.close()

    def render(
        self, frame: LiveFrame, recipe: LiveRecipe, projection: ProjectedAnalysis | None
    ) -> tuple[np.ndarray, np.ndarray, tuple[str, ...], tuple[str, ...]]:
        image = frame.rgb
        support = np.zeros(image.shape[:2], dtype=bool)
        warnings, applied = [], []
        self.eyewear_renderer = None
        if projection is not None and projection.valid:
            if recipe.needs_lips:
                if projection.lips is None:
                    warnings.append(projection.lip_warning or "Lip analysis unavailable.")
                else:
                    if self._zero.shape != support.shape:
                        self._zero = np.zeros(support.shape, np.float32)
                        self._zero.setflags(write=False)
                    layers = dict.fromkeys(CANONICAL_MASK_NAMES, self._zero)
                    layers["outer_lips"], layers["inner_mouth_exclusion"] = projection.lips
                    masks = SegmentationMasks(support.shape, **layers)
                    result = render_lipstick(image, masks, recipe.lipstick)
                    image = result.image
                    support |= result.effective_mask > 0
                    if support.any():
                        applied.append("lipstick")
            if recipe.glasses and recipe.glasses.opacity:
                if projection.pose_warning:
                    warnings.append(projection.pose_warning)
                else:
                    if projection.glasses_pose is not None:
                        render_pose = self._eyewear.render if self._eyewear else render_pose_glasses
                        fitted = render_pose(
                            image,
                            projection.glasses_pose,
                            recipe.glasses,
                            screen_transform=projection.transform,
                        )
                        self.eyewear_renderer = fitted.renderer or "Pose-aware glasses (CPU)"
                    else:
                        fitted = render_glasses(image, projection.eyes, recipe.glasses)
                        self.eyewear_renderer = "Planar glasses"
                    if fitted.warning:
                        warnings.append(fitted.warning)
                    if fitted.fit is not None:
                        image = fitted.image
                        support |= fitted.alpha > 0
                        applied.append("glasses")
        elif projection is not None and projection.reason:
            warnings.append(projection.reason)
        image.setflags(write=False)
        support.setflags(write=False)
        return image, support, tuple(warnings), tuple(applied)


@dataclass
class _Run:
    generation: int
    cancel: Event = field(default_factory=Event)
    workers: tuple[Thread, ...] = ()
    state: LiveState = LiveState.ACQUIRING
    error: str | None = None
    properties: SourceProperties | None = None
    epoch: int = 0
    face_revision: int = 0
    shapes: tuple[tuple[int, int], tuple[int, int]] | None = None
    capture: LiveFrame | None = None
    analysis_request: tuple[int, LiveFrame, bool] | None = None
    analysis: KeyframeAnalysis | None = None
    analysis_floor: int = 0
    latest: LiveResult | None = None
    eof: bool = False
    analyzing: bool = False
    last_attempt_ns: int | None = None
    captured: int = 0
    processed: int = 0
    published: int = 0
    overwrites: int = 0
    invalidated: int = 0
    stale_renders: int = 0
    analysis_started: int = 0
    analysis_completed: int = 0
    analysis_stale: int = 0
    reuse: int = 0
    fallback: int = 0
    last_analysis_ms: float | None = None


class LiveSession:
    """Capture, analysis and rendering have separate owners and one slot each."""

    def __init__(
        self,
        source_factory: Callable[[], FrameSource | PushFrameSource],
        *,
        preview_longest_side: int = 480,
        recipe: LiveRecipe = LiveRecipe(),
        temporal_policy: TemporalPolicy = DEFAULT_TEMPORAL_POLICY,
        analyzer_factory: Callable[[], LiveAnalyzer] = LiveAnalyzer,
        renderer_factory: Callable[[], LiveRenderer] = LiveRenderer,
        motion_robust: bool = False,
        current_glasses: bool = False,
        trace: LiveTrace | None = None,
    ) -> None:
        if type(preview_longest_side) is not int or preview_longest_side < 2:
            raise ValueError("The longest preview side must be an integer of at least 2.")
        if not isinstance(recipe, LiveRecipe) or not isinstance(temporal_policy, TemporalPolicy):
            raise TypeError("Expected a LiveRecipe and TemporalPolicy.")
        self._source_factory, self._analyzer_factory = source_factory, analyzer_factory
        self._renderer_factory = renderer_factory
        self._motion_robust = motion_robust
        self._current_glasses = current_glasses and motion_robust
        self._trace = trace
        self._limit, self._recipe, self._policy = preview_longest_side, recipe, temporal_policy
        self._changed = Condition()
        self._lifecycle = Lock()
        self._run: _Run | None = None
        self._generation = self._sequence = 0

    def __enter__(self) -> LiveSession:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    def start(self) -> int:
        with self._lifecycle, self._changed:
            if self._run and any(worker.is_alive() for worker in self._run.workers):
                if self._run.cancel.is_set():
                    raise RuntimeError("Previous live workers are still stopping.")
                return self._run.generation
            self._generation += 1
            run = _Run(self._generation)
            self._run = run
            run.workers = tuple(
                Thread(target=target, args=(run,), name=name, daemon=True)
                for name, target in (
                    ("live-analysis", self._analyze),
                    ("live-render", self._render),
                    ("live-capture", self._capture),
                )
            )
            started = []
            try:
                for worker in run.workers:
                    worker.start()
                    started.append(worker)
            except RuntimeError as exc:
                run.workers = tuple(started)
                self._failure(run, LiveState.WORKER_FAILURE, exc)
            return run.generation

    def stop(self, timeout: float = 2.0) -> bool:
        """Cancel, hide retained frames, and join. False means a backend is blocked."""
        if not math.isfinite(timeout) or timeout < 0:
            raise ValueError("Stop timeout must be finite and nonnegative.")
        with self._lifecycle:
            with self._changed:
                run = self._run
                if run is None:
                    return True
                self._invalidate(run)
                run.state = LiveState.STOPPING
                run.cancel.set()
                self._changed.notify_all()
            deadline = monotonic() + timeout
            for worker in run.workers:
                worker.join(max(0.0, deadline - monotonic()))
            stopped = all(not worker.is_alive() for worker in run.workers)
            with self._changed:
                if stopped:
                    run.state = LiveState.STOPPED
                self._changed.notify_all()
            return stopped

    def set_recipe(self, recipe: LiveRecipe) -> None:
        if not isinstance(recipe, LiveRecipe):
            raise TypeError("Expected LiveRecipe.")
        with self._changed:
            if self._recipe == recipe:
                return
            self._recipe = recipe
            run = self._run
            if run is not None and not run.cancel.is_set():
                self._invalidate(run)
                run.state = LiveState.PENDING if recipe.active else LiveState.BYPASS
                self._changed.notify_all()

    def _invalidate(self, run: _Run) -> None:
        run.epoch += 1
        run.invalidated += int(run.capture is not None)
        run.capture = run.analysis_request = run.analysis = run.latest = None
        run.last_attempt_ns = None
        run.analysis_floor = 0

    def _failure(self, run: _Run, state: LiveState, error: Exception) -> None:
        with self._changed:
            if not run.cancel.is_set():
                self._invalidate(run)
                if self._trace:
                    # Record which worker failed, never device identifiers or
                    # arbitrary exception text from a driver or inference engine.
                    lane = current_thread().name
                    self._trace.mark(
                        "failure",
                        self._sequence,
                        state.value,
                        lane
                        if lane in {"live-render", "live-analysis", "live-capture"}
                        else "startup",
                        type(error).__name__,
                    )
                run.error = f"{type(error).__name__}: {error}"
                run.state = state
                run.cancel.set()
            self._changed.notify_all()

    def stats(self) -> LiveStats:
        with self._changed:
            run = self._run if self._run is not None else _Run(0, state=LiveState.STOPPED)
            shapes = run.shapes or (None, None)
            return LiveStats(
                run.generation,
                run.state,
                run.captured,
                run.processed,
                run.published,
                run.overwrites,
                run.invalidated,
                run.stale_renders,
                run.analysis_started,
                run.analysis_completed,
                run.analysis_stale,
                run.reuse,
                run.fallback,
                run.last_analysis_ms,
                run.properties,
                *shapes,
                run.capture is not None,
                run.analysis_request is not None,
                run.error,
                run.epoch,
                run.face_revision,
                run.eof,
                all(not worker.is_alive() for worker in run.workers),
            )

    def poll(self, *, after: int = 0) -> tuple[LiveStats, LiveResult | None]:
        """Read counters, identity and at most one newest pair under the same lock."""
        with self._changed:
            return self.stats(), self.wait_result(after=after, timeout=0)

    def wait_result(self, *, after: int = 0, timeout: float | None = None) -> LiveResult | None:
        """Read the latest result with a newer sequence. Stop invalidates held slots."""
        with self._changed:
            run = self._run
            if run is None:
                return None
            self._changed.wait_for(
                lambda: (
                    run.cancel.is_set() or (run.latest is not None and run.latest.sequence > after)
                ),
                timeout=timeout,
            )
            result = run.latest
            if self._run is not run or result is None or result.sequence <= after:
                return None
            original = result.original_rgb.view()
            return replace(
                result,
                rgb=original if result.rgb is result.original_rgb else result.rgb.view(),
                original_rgb=original,
                support=result.support.view(),
            )

    def _opened(self, run: _Run, properties: SourceProperties) -> None:
        with self._changed:
            if not run.cancel.is_set():
                run.properties = properties
                run.state = LiveState.PENDING if self._recipe.active else LiveState.BYPASS
                self._changed.notify_all()

    def _publish_frame(
        self, run: _Run, rgb: np.ndarray, captured_ns: int, source_shape: tuple[int, int]
    ) -> None:
        with self._changed:
            if run.cancel.is_set():
                return
            shapes = (source_shape, rgb.shape[:2])
            if run.shapes != shapes:
                self._invalidate(run)
                run.shapes = shapes
            self._sequence += 1
            run.captured += 1
            run.overwrites += int(run.capture is not None)
            if self._trace:
                self._trace.mark(
                    "capture", self._sequence, "overwrite" if run.capture is not None else "ready"
                )
            run.capture = LiveFrame(run.generation, self._sequence, captured_ns, source_shape, rgb)
            self._changed.notify_all()

    def _capture(self, run: _Run) -> None:
        try:
            if run.cancel.is_set():
                return
            source = self._source_factory()
            if isinstance(source, PushFrameSource):

                def publish(frame: CapturedRGB) -> None:
                    if not run.cancel.is_set():
                        rgb = resize_rgb8(frame.rgb, self._limit)
                        self._publish_frame(run, rgb, frame.captured_ns, frame.source_shape)

                source.stream(
                    run.cancel,
                    lambda props: self._opened(run, props),
                    publish,
                    lambda error: self._failure(run, LiveState.CAMERA_FAILURE, error),
                )
            else:
                self._pull_frames(run, source)
        except Exception as exc:
            self._failure(run, LiveState.CAMERA_FAILURE, exc)
        finally:
            with self._changed:
                run.eof = True
                self._changed.notify_all()

    def _pull_frames(self, run: _Run, source: FrameSource) -> None:
        try:
            if run.cancel.is_set():
                return
            self._opened(run, source.open())
            while not run.cancel.is_set():
                bgr = source.read(run.cancel)
                captured_ns = perf_counter_ns()
                if bgr is None:
                    break
                rgb = preview_rgb(bgr, self._limit)
                self._publish_frame(run, rgb, captured_ns, bgr.shape[:2])
        except Exception as exc:
            # Notify the GUI before closing a backend that may block.
            self._failure(run, LiveState.CAMERA_FAILURE, exc)
        finally:
            source.close()

    def _analyze(self, run: _Run) -> None:
        analyzer = None
        try:
            while True:
                with self._changed:
                    self._changed.wait_for(
                        lambda: run.cancel.is_set() or run.analysis_request is not None
                    )
                    if run.cancel.is_set():
                        return
                    assert run.analysis_request is not None
                    epoch, frame, needs_lips = run.analysis_request
                    run.analysis_request = None
                    run.analyzing = True
                    run.analysis_started += 1
                if analyzer is None:
                    analyzer = self._analyzer_factory()
                result = analyzer.analyze(frame, needs_lips)
                with self._changed:
                    run.analyzing = False
                    run.analysis_completed += 1
                    run.last_analysis_ms = result.total_ms
                    if (
                        run.cancel.is_set()
                        or run.epoch != epoch
                        or result.sequence < run.analysis_floor
                        or (
                            result.generation,
                            result.sequence,
                            result.captured_ns,
                            result.source_shape,
                        )
                        != (frame.generation, frame.sequence, frame.captured_ns, frame.source_shape)
                    ):
                        run.analysis_stale += 1
                        if self._trace:
                            self._trace.mark("rejected", frame.sequence, "stale_analysis")
                    else:
                        if self._trace:
                            codes = []
                            if result.retried:
                                codes.append("crop_recovered" if result.geometry else "crop_failed")
                            if result.geometry_warning:
                                codes.append("haar_fallback")
                            if result.inference:
                                codes.append(result.inference.primary)
                                if result.inference.fallback:
                                    codes.append("compute_fallback")
                            if result.geometry is None:
                                codes.append(result.detection_rejection or "no_face")
                            elif result.pose_warning:
                                codes.append(reason(result.pose_warning))
                            elif result.glasses_pose:
                                codes.append("pose_valid")
                            self._trace.mark("analysis", frame.sequence, *codes)
                        if _selected_face_changed(run.analysis, result):
                            if self._trace:
                                self._trace.mark("invalidated", frame.sequence, "face_revision")
                            run.latest = None
                            run.face_revision += 1
                            run.state = LiveState.PENDING if result.geometry else LiveState.NO_FACE
                        run.analysis = result
                    self._changed.notify_all()
        except Exception as exc:
            self._failure(run, LiveState.WORKER_FAILURE, exc)
        finally:
            if analyzer is not None:
                try:
                    analyzer.close()
                except Exception as exc:
                    self._failure(run, LiveState.WORKER_FAILURE, exc)

    def _queue_analysis(
        self,
        run: _Run,
        epoch: int,
        frame: LiveFrame,
        recipe: LiveRecipe,
        key: KeyframeAnalysis | None,
        projection: ProjectedAnalysis | None,
    ) -> None:
        delay = refresh_delay(
            key,
            projection,
            frame.captured_ns,
            self._policy,
            needs_lips=recipe.needs_lips,
            needs_glasses=bool(recipe.glasses and recipe.glasses.opacity),
            adaptive=self._motion_robust
            and (
                key is None
                or key.geometry is None
                or key.geometry.provider_name == "onnx_landmarker"
            ),
        )
        if delay is None:
            return
        with self._changed:
            if (
                run.epoch != epoch
                or run.cancel.is_set()
                or run.eof
                or run.analysis is not key
                or run.analyzing
                or run.analysis_request is not None
            ):
                return
            if run.last_attempt_ns is not None and (
                frame.captured_ns - run.last_attempt_ns < delay * 1e9
            ):
                return
            run.last_attempt_ns = frame.captured_ns
            run.analysis_request = (epoch, frame, recipe.needs_lips)
            self._changed.notify_all()

    def _retire_analysis(self, run: _Run, epoch: int, sequence: int) -> KeyframeAnalysis | None:
        """Reject pending results from before the first frame of a confirmed loss."""
        with self._changed:
            if run.cancel.is_set() or run.epoch != epoch:
                return None
            if self._trace:
                self._trace.mark("invalidated", sequence, "hard_loss")
            run.analysis_floor = max(run.analysis_floor, sequence)
            if run.analysis is not None and run.analysis.sequence < sequence:
                run.analysis = None
            if run.analysis_request is not None and run.analysis_request[1].sequence < sequence:
                run.analysis_request = None
            run.latest = None
            run.face_revision += 1
            run.last_attempt_ns = None
            self._changed.notify_all()
            return run.analysis

    def _current_analysis(self, run, frame, recipe, epoch):
        """Called with the condition held. Release it while waiting for this exact frame.

        Capture keeps a single latest frame. An overdue analysis cannot be rendered
        on a different frame. Stop, format changes and recipe edits cancel this wait.
        """
        if run.analyzing or run.analysis_request is not None:
            if self._trace:
                self._trace.mark("current", frame.sequence, "busy")
            return None
        run.analysis_request = (epoch, frame, recipe.needs_lips)
        run.last_attempt_ns = frame.captured_ns
        self._changed.notify_all()
        ready = self._changed.wait_for(
            lambda: (
                run.cancel.is_set()
                or run.epoch != epoch
                or (run.analysis is not None and run.analysis.sequence == frame.sequence)
            ),
            timeout=min(0.075, self._policy.max_age_seconds),
        )
        if self._trace:
            self._trace.mark(
                "current",
                frame.sequence,
                "deadline"
                if not ready
                else "cancelled"
                if run.cancel.is_set() or run.epoch != epoch
                else "matched",
            )
        return run.analysis if ready and not run.cancel.is_set() and run.epoch == epoch else None

    def _render(self, run: _Run) -> None:
        renderer = None
        try:
            renderer = self._renderer_factory()
            motion = HybridMotionTracker() if self._motion_robust else None
            while True:
                with self._changed:
                    self._changed.wait_for(
                        lambda: run.cancel.is_set() or run.eof or run.capture is not None
                    )
                    if run.cancel.is_set():
                        return
                    frame, run.capture = run.capture, None
                    if frame is None:
                        # Clean fixture EOF leaves its own final result visible.
                        run.cancel.set()
                        run.analysis = run.analysis_request = None
                        run.state = LiveState.STOPPED
                        self._changed.notify_all()
                        return
                    epoch, recipe = run.epoch, self._recipe
                    start = perf_counter_ns()
                    key = run.analysis if recipe.active else None
                    direct = bool(
                        self._current_glasses
                        and recipe.active
                        and (key is None or not key.geometry_warning)
                    )
                    if direct:
                        key = self._current_analysis(run, frame, recipe, epoch)
                        if run.cancel.is_set() or run.epoch != epoch:
                            run.stale_renders += 1
                            if self._trace:
                                self._trace.mark("rejected", frame.sequence, "stale_render")
                            continue
                    revision = (epoch, run.face_revision)
                tracking_start = perf_counter_ns()
                if motion is not None and recipe.active:
                    decision = motion.update(
                        key,
                        frame,
                        self._policy,
                        revision=revision,
                        eyewear=bool(recipe.glasses and recipe.glasses.opacity),
                    )
                    projection = decision.projection
                    if self._trace and direct:
                        self._trace.mark(
                            "continuity", frame.sequence, motion.state.value, motion.evidence
                        )
                    if decision.retire_keyframe:
                        key = self._retire_analysis(run, epoch, frame.sequence)
                else:
                    projection = project_analysis(key, frame, self._policy) if key else None
                tracked = perf_counter_ns()
                if recipe.active and not direct:
                    self._queue_analysis(run, epoch, frame, recipe, key, projection)
                rgb, support, warnings, applied = renderer.render(frame, recipe, projection)
                if recipe.active and key is not None and key.geometry_warning:
                    warnings = (key.geometry_warning, *warnings)
                current_geometry = key.geometry if key and projection and projection.valid else None
                renderers = ("Lipstick DSP",) if "lipstick" in applied else ()
                if "glasses" in applied:
                    renderers += (
                        getattr(renderer, "eyewear_renderer", None)
                        or (
                            "Pose-aware glasses (CPU)"
                            if projection.glasses_pose
                            else "Planar glasses"
                        ),
                    )
                end = perf_counter_ns()
                state = _frame_state(recipe, key, frame, projection)
                with self._changed:
                    run.processed += 1
                    if (
                        run.cancel.is_set()
                        or run.epoch != epoch
                        or (
                            recipe.active
                            and not (direct and key is None and not applied)
                            and _selected_face_changed(key, run.analysis)
                        )
                    ):
                        run.stale_renders += 1
                        if self._trace:
                            self._trace.mark("rejected", frame.sequence, "stale_render")
                        continue
                    stamp = perf_counter_ns()
                    run.latest = LiveResult(
                        frame.generation,
                        frame.sequence,
                        frame.captured_ns,
                        stamp,
                        state,
                        rgb,
                        support,
                        key.sequence if key else None,
                        key.captured_ns if key else None,
                        warnings,
                        applied,
                        projection.eyes if projection else None,
                        projection.tracked_features if projection else 0,
                        (end - start) / 1e6,
                        (tracked - tracking_start) / 1e6,
                        (end - tracked) / 1e6,
                        key.total_ms if key else None,
                        frame.rgb,
                        frame.source_shape,
                        epoch,
                        run.face_revision,
                        geometry_provider=current_geometry.provider_name
                        if current_geometry
                        else None,
                        inference=key.inference if key and recipe.active else None,
                        segmentation=(
                            "Classical lip mask"
                            if projection
                            and projection.valid
                            and projection.lips
                            and recipe.needs_lips
                            else None
                        ),
                        renderers=renderers,
                        gl_device=getattr(renderer, "gl_device", None),
                    )
                    if self._trace:
                        self._trace.published(
                            run.latest, getattr(renderer, "gl_failed", False), recipe
                        )
                    run.state = state
                    run.published += 1
                    run.reuse += int(state == LiveState.REUSED)
                    run.fallback += int(recipe.active and not applied)
                    self._changed.notify_all()
        except Exception as exc:
            self._failure(run, LiveState.WORKER_FAILURE, exc)
        finally:
            if close := getattr(renderer, "close", None):
                try:
                    close()
                except Exception as exc:
                    self._failure(run, LiveState.WORKER_FAILURE, exc)


def _selected_face_changed(before: KeyframeAnalysis | None, after: KeyframeAnalysis | None) -> bool:
    if before is after:
        return False
    a = before.geometry if before else None
    b = after.geometry if after else None
    if a is None or b is None:
        return a is not b
    if a.provider_name != b.provider_name:
        return True
    x, y, w, h = a.bbox
    u, v, bw, bh = b.bbox
    intersection = max(0, min(x + w, u + bw) - max(x, u)) * max(0, min(y + h, v + bh) - max(y, v))
    union = w * h + bw * bh - intersection
    return len(a.all_bboxes) != len(b.all_bboxes) or intersection < 0.50 * union


def _frame_state(recipe, key, frame, projection) -> LiveState:
    if not recipe.active:
        return LiveState.BYPASS
    if key is None:
        return (
            LiveState.INVALID
            if projection is not None and not projection.valid
            else LiveState.PENDING
        )
    if key.geometry is None and projection.reason == "Face not detected.":
        return LiveState.NO_FACE
    if not projection.valid:
        return LiveState.INVALID
    return LiveState.CURRENT if frame.sequence == key.sequence else LiveState.REUSED
