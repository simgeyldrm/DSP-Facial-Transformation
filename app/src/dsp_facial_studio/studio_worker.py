"""Single-threaded Qt owner for the still session, with a replaceable pending request."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from PySide6.QtCore import QObject, QThread, QTimer, Signal, Slot

from dsp_facial_studio.effects.composition import CacheInfo, EffectRecipe, RenderResult
from dsp_facial_studio.effects.metrics import QualityMeasurements
from dsp_facial_studio.scientific_lab import StillSnapshot
from dsp_facial_studio.still_session import AnalysisCalls, StillImageSession
from dsp_facial_studio.vision.compute import ExecutionSummary
from dsp_facial_studio.vision.contracts import PartLocation
from dsp_facial_studio.vision.legacy_landmarks import LegacyReference, geometry_reference

Point = tuple[float, float]
Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class GeometryChoice:
    provider: str = "classical_haar"
    box: Box | None = None
    points: tuple[tuple[str, Point], ...] = ()


@dataclass(frozen=True)
class StillRequest:
    source_id: int
    revision: int
    path: Path | None
    recipe: EffectRecipe
    geometry: GeometryChoice
    submitted_ns: int
    inspect: bool = False
    export_to: Path | None = None
    allow_working_resolution: bool = False
    calculate_metrics: bool = False
    metrics_to: Path | None = None
    source_rgb: np.ndarray | None = field(default=None, compare=False, repr=False)
    scientific_transfer: bool = False

    @property
    def render_key(self) -> tuple[int, int, EffectRecipe, GeometryChoice]:
        return (self.source_id, self.revision, self.recipe, self.geometry)

    @property
    def source_name(self) -> str:
        return self.path.name if self.path is not None else "Camera snapshot"


@dataclass(frozen=True, eq=False)
class DisplayFrame:
    """Owned RGB8 bytes. The GUI constructs its own QImage from this raster."""

    hw: tuple[int, int]
    pixels: bytes

    @classmethod
    def from_rgb(cls, image: np.ndarray) -> DisplayFrame:
        return cls(image.shape[:2], np.rint(image * 255).astype(np.uint8).tobytes())


@dataclass(frozen=True, eq=False)
class StudioResult:
    request: StillRequest
    stage: str
    error: str | None = None
    original: DisplayFrame | None = None
    processed: DisplayFrame | None = None
    native_hw: tuple[int, int] | None = None
    provider: str | None = None
    analyzed: bool = False
    box: Box | None = None
    landmarks: tuple[tuple[str, Point, str], ...] = ()
    warnings: tuple[str, ...] = ()
    timings_ms: tuple[tuple[str, float], ...] = ()
    cache: CacheInfo | None = None
    cache_hits: tuple[str, ...] = ()
    calls: AnalysisCalls | None = None
    legacy: LegacyReference | None = None
    parts: tuple[PartLocation, ...] = ()
    measurements: QualityMeasurements | None = None
    scientific_snapshot: StillSnapshot | None = None
    execution: ExecutionSummary | None = None


class StillWorker(QObject):
    phase = Signal(object, str)
    completed = Signal(object)
    retired = Signal(str)

    def __init__(self, make_session: Callable[[], StillImageSession]) -> None:
        super().__init__()
        self._make_session = make_session
        self._session: StillImageSession | None = None
        self._original: DisplayFrame | None = None
        self._source_id: int | None = None
        self._rendered: tuple[int, int, EffectRecipe, GeometryChoice] | None = None
        self._rendered_result: RenderResult | None = None
        self._measurements: QualityMeasurements | None = None

    @Slot(object)
    def run(self, request: StillRequest) -> None:
        stage = "Initializing"
        start = perf_counter_ns()
        try:
            if self._session is None:
                self._session = self._make_session()
            session = self._session
            key = request.render_key
            if request.scientific_transfer:
                stage = "Transferring scientific snapshot"
                if key != self._rendered or self._rendered_result is None:
                    raise ValueError("The selected revision has no current render.")
                snapshot = session.scientific_snapshot(
                    self._rendered_result,
                    source_id=request.source_id,
                    revision=request.revision,
                    name=request.source_name,
                )
                self.completed.emit(
                    StudioResult(request, stage, calls=session.calls, scientific_snapshot=snapshot)
                )
                return
            if request.calculate_metrics or request.metrics_to is not None:
                stage = "Calculating metrics" if request.calculate_metrics else "Exporting metrics"
                self.phase.emit(request, stage)
                if key != self._rendered or self._rendered_result is None:
                    raise ValueError("The selected revision has no current render.")
                if request.metrics_to is not None:
                    if self._measurements is None:
                        raise ValueError("Calculate metrics for the current revision first.")
                    session.export_measurements(
                        request.metrics_to,
                        self._measurements,
                        source_id=request.source_id,
                        revision=request.revision,
                    )
                    self.completed.emit(StudioResult(request, stage))
                else:
                    self._measurements = None
                    self._measurements = session.measure_render(self._rendered_result.image)
                    self.completed.emit(
                        StudioResult(
                            request,
                            stage,
                            calls=session.calls,
                            measurements=self._measurements,
                        )
                    )
                return
            if request.export_to is not None:
                stage = "Exporting"
                self.phase.emit(request, stage)
                if key != self._rendered:
                    raise ValueError("The selected recipe has no current render.")
                session.export(
                    request.export_to,
                    allow_working_resolution=request.allow_working_resolution,
                )
                self.completed.emit(StudioResult(request, stage))
                return

            timings = {}
            self._rendered = self._rendered_result = self._measurements = None
            if request.source_id != self._source_id:
                stage = "Loading"
                self.phase.emit(request, stage)
                if request.source_rgb is not None:
                    session.load_rgb(request.source_rgb)
                    request = replace(request, source_rgb=None)
                elif request.path is not None:
                    session.load(request.path)
                else:
                    raise ValueError("No still image was supplied for this source.")
                self._original = DisplayFrame.from_rgb(session.original())
                self._source_id = request.source_id
                timings["load_and_preview"] = (perf_counter_ns() - start) / 1e6

            stage = "Geometry analysis"
            selection = request.geometry
            session.configure_provider(
                selection.provider, manual_box=selection.box, manual_points=dict(selection.points)
            )
            if request.inspect or request.recipe.needs_geometry:
                self.phase.emit(request, stage)
                if request.inspect:
                    timings.update(session.prepare_geometry())
                timings.update(session.prepare(request.recipe))

            stage = "Rendering"
            self.phase.emit(request, stage)
            result = session.render(request.recipe)
            timings.update(result.timings_ms)
            analyzed, geometry, analysis_warnings = session.geometry_status
            if not request.inspect and not request.recipe.needs_geometry:
                analysis_warnings = ()
            points = (
                tuple(
                    (name, xy, geometry.landmark_sources[name])
                    for name, xy in geometry.landmarks.items()
                )
                if geometry
                else ()
            )
            processed = (
                DisplayFrame.from_rgb(result.image)
                if result.changed_pixels.any()
                else self._original
            )
            timings["worker_total"] = (perf_counter_ns() - start) / 1e6
            result.image.setflags(write=False)
            result.effective_support.setflags(write=False)
            result.changed_pixels.setflags(write=False)
            self._rendered_result = result
            self._rendered = key
            self.completed.emit(
                StudioResult(
                    request,
                    "Ready",
                    original=self._original,
                    processed=processed,
                    native_hw=session.native_shape,
                    provider=geometry.provider_name if geometry else None,
                    analyzed=analyzed,
                    box=geometry.bbox if geometry else None,
                    landmarks=points,
                    warnings=tuple(dict.fromkeys((*analysis_warnings, *result.warnings))),
                    timings_ms=tuple(timings.items()),
                    cache=session.cache_info,
                    cache_hits=result.cache_hits,
                    calls=session.calls,
                    legacy=geometry_reference(geometry) if geometry else None,
                    parts=geometry.parts if geometry else (),
                    execution=session.execution_summary(
                        request.recipe, result, inspect=request.inspect
                    ),
                )
            )
        except Exception as exc:
            self.completed.emit(StudioResult(request, stage, f"{type(exc).__name__}: {exc}"))

    @Slot()
    def retire(self) -> None:
        problem = ""
        try:
            if self._session is not None:
                self._session.close()
        except Exception as exc:
            problem = f"{type(exc).__name__}: {exc}"
        finally:
            self._session = self._original = self._rendered = None
            self._rendered_result = self._measurements = None
            self.retired.emit(problem)
            QThread.currentThread().quit()


class StillDispatcher(QObject):
    """GUI-thread scheduler. One active request and one replaceable pending request."""

    dispatched = Signal(object)
    phase = Signal(object, str)
    completed = Signal(object)
    stopped = Signal()
    shutdown_error = Signal(str)
    _run = Signal(object)
    _retire = Signal()

    def __init__(self, parent: QObject, make_session: Callable[[], StillImageSession]) -> None:
        super().__init__(parent)
        self._make_session = make_session
        self._thread: QThread | None = None
        self._worker: StillWorker | None = None
        self._closing = False
        self._pending: StillRequest | None = None
        self._active = False
        self.replaced = 0
        self.peak_pending = 0
        self._flush_timer = QTimer(self, singleShot=True, interval=0)
        self._flush_timer.timeout.connect(self._dispatch)

    @property
    def pending_count(self) -> int:
        return int(self._pending is not None)

    @property
    def busy(self) -> bool:
        return self._active or self._pending is not None

    def submit(self, request: StillRequest) -> None:
        if self._closing:
            return
        self.replaced += self.pending_count
        self._pending = request
        self.peak_pending = 1
        if not self._active and not self._flush_timer.isActive():
            self._flush_timer.start()

    @Slot()
    def _dispatch(self) -> None:
        if self._active or self._closing or self._pending is None:
            return
        if self._thread is None:
            self._thread = QThread(self)
            self._worker = StillWorker(self._make_session)
            self._worker.moveToThread(self._thread)
            self._run.connect(self._worker.run)
            self._retire.connect(self._worker.retire)
            self._worker.phase.connect(self._relay_phase)
            self._worker.completed.connect(self._done)
            self._worker.retired.connect(self._relay_shutdown_error)
            self._thread.finished.connect(self._worker.deleteLater)
            self._thread.finished.connect(self.stopped)
            self._thread.start()
        request, self._pending = self._pending, None
        self._active = True
        self.dispatched.emit(request)
        self._run.emit(request)

    @Slot(object, str)
    def _relay_phase(self, request: StillRequest, phase: str) -> None:
        if not self._closing:
            self.phase.emit(request, phase)

    @Slot(str)
    def _relay_shutdown_error(self, message: str) -> None:
        if message:
            self.shutdown_error.emit(message)

    @Slot(object)
    def _done(self, result: StudioResult) -> None:
        self._active = False
        if not self._closing:
            self.completed.emit(result)
            self._dispatch()

    def shutdown(self) -> bool:
        """Discard queued work and retire after the active backend call returns."""
        if not self._closing:
            self._closing = True
            self._pending = None
            self._flush_timer.stop()
            if self._thread is not None:
                self._retire.emit()
        return self._thread is None or self._thread.isFinished()
