"""Qt presentation and lifecycle for the bounded, classical LiveSession."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from time import perf_counter_ns

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from dsp_facial_studio.camera import (
    CameraSettings,
    FrameSource,
    OpenCVCameraSource,
    PushFrameSource,
)
from dsp_facial_studio.camera_devices import CameraDeviceCatalogue, CameraSelector
from dsp_facial_studio.effects.composition import TintPresetRef
from dsp_facial_studio.effects.glasses import GlassesSettings
from dsp_facial_studio.live_diagnostics import LiveTrace, outcome
from dsp_facial_studio.live_session import LiveRecipe, LiveResult, LiveSession, LiveState, LiveStats
from dsp_facial_studio.studio_controls import PresetCard, combo, note, show_execution
from dsp_facial_studio.studio_view import ComparisonView
from dsp_facial_studio.studio_worker import DisplayFrame
from dsp_facial_studio.vision.compute import ExecutionSummary


class CameraLifecycle(StrEnum):
    INACTIVE = "Inactive"
    STARTING = "Starting"
    RUNNING = "Running"
    STOPPING = "Stopping"
    FAILED = "Failed"


_FRAME_STATUS = {
    LiveState.CURRENT: "Current geometry",
    LiveState.REUSED: "Validated tracking",
    LiveState.NO_FACE: "No face · showing original",
    LiveState.INVALID: "Tracking unavailable · showing original",
    LiveState.PENDING: "Waiting for geometry · showing original",
    LiveState.BYPASS: "Effects off · showing original",
}


@dataclass(frozen=True, eq=False)
class CapturedStill:
    rgb: np.ndarray
    lipstick: TintPresetRef | None
    glasses: GlassesSettings | None
    sequence: int
    source_identity: int | bytes
    revision: int


class _LiveComparison(ComparisonView):
    """Record actual Qt paint calls separately from accepted worker results."""

    trace: LiveTrace | None = None
    sequence = 0
    content = "blank"

    def source_only(self):
        # Revoke both geometry and snapshot eligibility between face revisions.
        # The last displayed source can stay visible, never its obsolete overlay.
        if self._source is not None:
            self.set_frames(self._source, self._source)
            self.content = "source_only"

    def paintEvent(self, event):  # noqa: N802
        super().paintEvent(event)
        if self.trace:
            self.trace.mark("paint", self.sequence, self.content if self._source else "blank")

    def resizeEvent(self, event):  # noqa: N802
        super().resizeEvent(event)
        if self.trace:
            self.trace.mark("view", self.sequence, "resize")


class LiveWorkspace(QWidget):
    snapshot_requested = Signal()
    frame_accepted = Signal(object)
    shutdown_finished = Signal()

    def __init__(
        self,
        source_factory: Callable[[CameraSettings], FrameSource] | None = None,
        session_factory: Callable[..., LiveSession] = LiveSession,
        *,
        device_catalogue: CameraDeviceCatalogue | None = None,
        named_source_factory: Callable[[bytes, CameraSettings], PushFrameSource] | None = None,
        requested_geometry: str = "classical_haar",
        requested_compute: str = "cpu",
        requested_eyewear: str = "cpu",
        live_diagnostics: bool = False,
    ) -> None:
        super().__init__()
        self._live_diagnostics = live_diagnostics
        self._requested_geometry = requested_geometry
        self._requested_compute = requested_compute
        self._requested_eyewear = requested_eyewear
        self._source_factory = source_factory or self._camera_source
        self._named_source_factory = named_source_factory
        if source_factory is None and named_source_factory is None:
            self._named_source_factory = self._qt_source
        self._session_factory = session_factory
        self._synthetic = source_factory is not None or named_source_factory is not None
        self._session: LiveSession | None = None
        self._generation = self._backend_generation = self._last_sequence = 0
        self._active = self._closing = self._restart = self._awaiting_close = False
        self._configuration = LiveRecipe()
        self._requested: CameraSettings | None = None
        self._source_identity: int | bytes = 0
        self._source_title = ""
        self._started_ns = self._next_details_ns = 0
        self._error = ""
        self.state = CameraLifecycle.INACTIVE
        self.latest: LiveResult | None = None
        self.stats: LiveStats | None = None
        self.accepted_count = self.invalidated_pairs = self.rejected_pairs = 0
        self.last_acceptance_ns: int | None = None
        self._timer = QTimer(self, interval=16)
        self._timer.timeout.connect(self._poll)

        if device_catalogue is None and not self._synthetic:
            device_catalogue = CameraDeviceCatalogue()
        self.camera_selector = CameraSelector(
            device_catalogue, named_capture=self._named_source_factory is not None
        )
        self.device = self.camera_selector.manual_index
        self.resolution = combo((("480 pixels", 480), ("640 pixels", 640)))
        self.start_button = QPushButton("Start camera")
        self.start_button.setProperty("accent", True)
        self.stop_button = QPushButton("Stop")
        self.restart_button = QPushButton("Restart")
        self.snapshot_button = QPushButton("Capture to Still Studio")
        self.status = QLabel()
        self.status.setObjectName("studioStatus")
        self.frame_status = note("")
        self.dimensions = note("")
        self.frame_status.setTextFormat(Qt.TextFormat.PlainText)
        self.dimensions.setTextFormat(Qt.TextFormat.PlainText)
        self.diagnostics = note("")
        self.lipstick = PresetCard("Lipstick", "lipstick")
        self.glasses = PresetCard("Glasses", "glasses")
        self.compare = _LiveComparison()
        self.compare.setAccessibleName("Synchronized original and live try-on previews")
        self.start_button.clicked.connect(self.start)
        self.stop_button.clicked.connect(self.stop)
        self.restart_button.clicked.connect(self.restart)
        self.snapshot_button.clicked.connect(self.snapshot_requested)
        self.lipstick.changed.connect(self._change_recipe)
        self.glasses.changed.connect(self._change_recipe)
        self._build_layout()
        self.camera_selector.changed.connect(self._source_settings_changed)
        self.camera_selector.availability_changed.connect(self._refresh_controls)
        self.device.valueChanged.connect(self._source_settings_changed)
        self._refresh_controls()

    @staticmethod
    def _camera_source(settings: CameraSettings) -> FrameSource:
        return OpenCVCameraSource(settings, authorize_hardware=True)

    @staticmethod
    def _qt_source(identity: bytes, settings: CameraSettings) -> PushFrameSource:
        from dsp_facial_studio.qt_camera import QtCameraSource

        return QtCameraSource(identity, settings, authorize_hardware=True)

    def _build_layout(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 10)
        heading = QHBoxLayout()
        label = QLabel("Live Try-On")
        label.setProperty("role", "heading")
        heading.addWidget(label)
        heading.addWidget(self.status, 1)
        for button in (self.start_button, self.stop_button, self.restart_button):
            heading.addWidget(button)
        root.addLayout(heading)
        body = QHBoxLayout()
        images = QVBoxLayout()
        labels = QHBoxLayout()
        for title in ("Original", "Try-on"):
            name = QLabel(title)
            name.setProperty("role", "section")
            name.setAlignment(Qt.AlignmentFlag.AlignCenter)
            labels.addWidget(name, 1)
        images.addLayout(labels)
        images.addWidget(self.compare, 1)
        images.addWidget(self.frame_status)
        self.execution_label = note("")
        self.execution_label.setAccessibleName("Live processing backend")
        images.addWidget(self.execution_label)
        # Wrapping backend and rejection text used to resize both fitted images
        # every time tracking changed. Reserve a stable, font-relative area.
        for item, lines in (
            (self.frame_status, 2),
            (self.execution_label, 3),
            (self.diagnostics, 2),
        ):
            item.setFixedHeight(lines * item.fontMetrics().lineSpacing() + 6)
        body.addLayout(images, 1)
        camera = self.camera_selector
        camera.add("Preview long side", self.resolution)
        camera.add("", self.snapshot_button)
        camera.add("", note("Capture transfers the original preview to Still Studio."))
        panel = QWidget()
        side = QVBoxLayout(panel)
        side.setContentsMargins(0, 0, 5, 0)
        for item in (camera, self.lipstick, self.glasses):
            side.addWidget(item)
        side.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(240)
        scroll.setMaximumWidth(315)
        scroll.setWidget(panel)
        body.addWidget(scroll)
        root.addLayout(body, 1)
        root.addWidget(self.dimensions)
        root.addWidget(self.diagnostics)

    def activate(self, active: bool) -> None:
        self._active = active
        if not active:
            self.stop()
        self._refresh_controls()

    def _source_settings_changed(self) -> None:
        self._restart = False
        if self._session is not None:
            self._begin_stop()
        self._refresh_controls()

    def _change_recipe(self) -> None:
        lipstick = self.lipstick.value()
        glasses = self.glasses.value()
        configured = LiveRecipe.from_presets(
            lipstick.identifier if lipstick else None,
            intensity=lipstick.intensity if lipstick else None,
            glasses=glasses,
        )
        if configured != self._configuration:
            self._configuration = configured
            self._clear_pair()
            if self._session is not None and self.state in (
                CameraLifecycle.RUNNING,
                CameraLifecycle.STARTING,
            ):
                self._session.set_recipe(configured)
                if self.compare.trace:
                    self.compare.trace.recipe(self._last_sequence, configured)
                self.frame_status.setText("Waiting for a frame with the current settings.")
            self._refresh_controls()

    def start(self) -> bool:
        if (
            not self._active
            or self._closing
            or self._session is not None
            or not self.camera_selector.can_start
        ):
            return False
        camera = CameraSettings(device=self.device.value())
        identity = self.camera_selector.identity
        named_factory = self._named_source_factory
        self._source_identity = camera.device if identity is None else identity
        self._source_title = (
            f"OpenCV index {camera.device}"
            if identity is None
            else f"Qt Multimedia · {self.camera_selector.names.currentText()}"
        )

        def make_source():
            if identity is not None:
                assert named_factory is not None
                return named_factory(identity, camera)
            return self._source_factory(camera)

        try:
            trace = LiveTrace() if self._live_diagnostics else None
            if trace:
                trace.mark(
                    "start",
                    0,
                    "synthetic"
                    if self._synthetic
                    else ("qt" if identity is not None else "opencv"),
                    f"preview_{self.resolution.currentData()}",
                    self._requested_compute,
                    self._requested_eyewear,
                )
                trace.recipe(0, self._configuration)
            session = self._session_factory(
                make_source,
                preview_longest_side=int(self.resolution.currentData()),
                recipe=self._configuration,
                **({"trace": trace} if trace else {}),
            )
            self._requested = camera
            self._started_ns = perf_counter_ns()
            self._backend_generation = session.start()
        except Exception as exc:
            self._error = str(exc)
            self.state = CameraLifecycle.FAILED
            self._refresh_controls()
            return False
        self._session = session
        self.compare.trace = trace
        self.compare.sequence = 0
        self._generation += 1
        self._last_sequence = self.accepted_count = self.invalidated_pairs = self.rejected_pairs = 0
        self._next_details_ns = 0
        self.last_acceptance_ns = None
        self.stats = None
        self._error = ""
        self.state = CameraLifecycle.STARTING
        self.frame_status.setText("Waiting for the first frame…")
        self.diagnostics.clear()
        self._show_dimensions()
        self._refresh_controls()
        self._timer.start()
        return True

    def restart(self) -> None:
        if self.state is CameraLifecycle.RUNNING:
            self._restart = True
            self._begin_stop()

    def stop(self) -> None:
        self._restart = False
        self._begin_stop()

    def _begin_stop(self) -> None:
        if self._session is None or self.state is CameraLifecycle.STOPPING:
            return
        if self.compare.trace:
            self.compare.trace.mark("stop", self._last_sequence)
        self._clear_pair()
        self.state = CameraLifecycle.STOPPING
        self.frame_status.setText(
            "Waiting for capture and processing workers to release the source."
        )
        finished = self._session.stop(timeout=0)
        self._refresh_controls()
        if finished:
            self._retire()

    def shutdown(self) -> bool:
        self._closing = True
        self.stop()
        self._refresh_controls()
        self._awaiting_close = self._session is not None
        return not self._awaiting_close

    def _retire(self) -> None:
        assert self._session is not None
        self.stats = self._session.stats()
        self._session = None
        self._timer.stop()
        if self.state is not CameraLifecycle.FAILED:
            self.state = CameraLifecycle.INACTIVE
        self._show_details(perf_counter_ns())
        trace, self.compare.trace = self.compare.trace, None
        if trace:
            try:
                path = trace.save()
            except OSError:
                self.diagnostics.setText("Live diagnostics could not be saved.")
            else:
                self.diagnostics.setText(f"Live diagnostics saved to {path}")
        self._refresh_controls()
        if self._awaiting_close:
            self._awaiting_close = False
            self.shutdown_finished.emit()
        elif self._restart:
            self._restart = False
            self.start()

    def _clear_pair(self) -> None:
        show_execution(self.execution_label, None)
        if self.latest is not None:
            self.invalidated_pairs += 1
            self.latest = None
        self.compare.clear()

    def _poll(self) -> None:
        assert self._session is not None
        stats, result = self._session.poll(after=self._last_sequence)
        self.stats = stats
        if self.state is CameraLifecycle.STOPPING:
            if stats.workers_retired:
                self._retire()
            return
        if stats.error or stats.capture_ended:
            self._error = stats.error or "The source ended unexpectedly."
            if (
                stats.state is LiveState.CAMERA_FAILURE
                and stats.source_properties is None
                and isinstance(self._source_identity, int)
            ):
                self._error += (
                    " Check the manual OpenCV index, Windows camera permissions and other apps."
                )
            self.state = CameraLifecycle.FAILED
            self._clear_pair()
            self.frame_status.setText(self._error)
            self._refresh_controls()
            if stats.workers_retired:
                self._retire()
            return
        trace = self.compare.trace
        if self.latest and not self._matches(self.latest, stats):
            if self.latest.face_revision != stats.face_revision and self._matches(
                self.latest, stats, ignore_face=True
            ):
                if trace:
                    trace.mark("view", self.latest.sequence, "face_revision")
                self.latest = None
                self.invalidated_pairs += 1
                self.compare.source_only()
                show_execution(self.execution_label, None)
                self._refresh_controls()
            else:
                self._clear_pair()
            self.frame_status.setText("Waiting for a frame with validated geometry.")
        if result is not None:
            self._last_sequence = result.sequence
            if self._active and self._matches(result, stats):
                self._accept_pair(result)
            else:
                self.rejected_pairs += 1
                if trace:
                    trace.mark(
                        "rejected",
                        result.sequence,
                        "inactive" if not self._active else "pair_mismatch",
                    )
        if perf_counter_ns() >= self._next_details_ns:
            self._show_details(perf_counter_ns())

    def _matches(self, result: LiveResult, stats: LiveStats, *, ignore_face=False) -> bool:
        return (
            (result.generation, result.revision) == (self._backend_generation, stats.revision)
            and (ignore_face or result.face_revision == stats.face_revision)
            and result.generation == stats.generation
            and result.original_rgb.shape == result.rgb.shape
            and result.rgb.shape[:2] == stats.preview_shape
            and result.source_shape == stats.source_shape
        )

    def _accept_pair(self, result: LiveResult) -> None:
        original = DisplayFrame.from_rgb(result.original_rgb)
        edited = (
            original if result.rgb is result.original_rgb else DisplayFrame.from_rgb(result.rgb)
        )
        self.compare.sequence = result.sequence
        self.compare.content = outcome(result.applied)
        if self.compare.trace:
            self.compare.trace.mark("accepted", result.sequence, self.compare.content)
        self.compare.set_frames(original, edited)
        self.last_acceptance_ns = perf_counter_ns()
        self.latest = result
        self.accepted_count += 1
        self.state = CameraLifecycle.RUNNING
        label = _FRAME_STATUS[result.state]
        if result.state in (LiveState.CURRENT, LiveState.REUSED):
            if not result.applied:
                label = f"{label} · showing original"
            if result.warnings:
                label = f"{label} · {result.warnings[0]}"
        self.frame_status.setText(label)
        self.frame_status.setToolTip("\n".join(dict.fromkeys((label, *result.warnings))))
        show_execution(
            self.execution_label,
            ExecutionSummary(
                self._requested_compute,
                self._requested_geometry,
                result.geometry_provider,
                result.segmentation,
                result.renderers,
                (result.inference,) if result.inference else (),
                result.warnings,
                self._requested_eyewear,
                result.gl_device,
            ),
        )
        self._refresh_controls()
        self.frame_accepted.emit(result)

    def snapshot_context(self) -> tuple[int, int, int] | None:
        if self._session is None or not self._active or self.state is not CameraLifecycle.RUNNING:
            return None
        stats, published = self._session.poll()
        if (
            self.latest is None
            or published is None
            or stats.error
            or stats.capture_ended
            or not self._matches(self.latest, stats)
        ):
            return None
        return self._generation, stats.revision, stats.face_revision

    def take_snapshot(self, context: tuple[int, int, int]) -> CapturedStill | None:
        current = self.snapshot_context()
        if current is None or current != context or self.latest is None:
            return None
        rgb = self.latest.original_rgb.copy(order="C")
        rgb.setflags(write=False)
        return CapturedStill(
            rgb.view(),
            self.lipstick.value(),
            self.glasses.value(),
            self.latest.sequence,
            self._source_identity,
            self.latest.revision,
        )

    def _refresh_controls(self) -> None:
        suffix = " · Synthetic source" if self._synthetic else ""
        self.status.setText(f"{self.state}{suffix}")
        vacant = self._session is None
        usable = self._active and not self._closing
        self.camera_selector.set_selectable(usable and vacant)
        self.resolution.setEnabled(usable and vacant)
        self.start_button.setEnabled(usable and vacant and self.camera_selector.can_start)
        self.stop_button.setEnabled(
            usable and not vacant and self.state is not CameraLifecycle.STOPPING
        )
        self.restart_button.setEnabled(usable and self.state is CameraLifecycle.RUNNING)
        self.snapshot_button.setEnabled(usable and self.latest is not None)
        self.lipstick.setEnabled(usable)
        self.glasses.setEnabled(usable)
        if self.state is CameraLifecycle.INACTIVE:
            self.frame_status.setText("The camera stays closed until you choose Start camera.")
        elif self.state is CameraLifecycle.FAILED:
            self.frame_status.setText(self._error)

    def _show_dimensions(self) -> None:
        if self._requested is None:
            self.dimensions.setText("Device discovery does not open a stream.")
            return
        settings, stats = self._requested, self.stats

        def wh(shape: tuple[int, int] | None) -> str:
            return f"{shape[1]} × {shape[0]}" if shape else "—"

        acquired = wh(stats.source_shape if stats else None)
        fitted = wh(stats.preview_shape if stats else None)
        properties = stats.source_properties if stats else None
        actual_backend = (
            f" ({properties.backend})"
            if properties and properties.backend and isinstance(self._source_identity, int)
            else ""
        )
        self.dimensions.setText(
            f"{self._source_title}{actual_backend} · Requested "
            f"{settings.width} × {settings.height} at {settings.fps:g} fps"
            f"   ·   Acquired {acquired}   ·   Working {fitted}"
        )

    def _show_details(self, now: int) -> None:
        self._next_details_ns = now + 250_000_000
        self._show_dimensions()
        if self.stats is None:
            return
        s = self.stats
        elapsed = max(0.001, (now - self._started_ns) / 1e9)
        self.diagnostics.setText(
            f"Pairs accepted {self.accepted_count / elapsed:.1f}/s"
            f"   ·   Captured {s.frames_captured / elapsed:.1f}/s"
            f"   ·   Published {s.frames_published / elapsed:.1f}/s"
            f"   ·   Overwritten {s.frame_overwrites}   ·   Fallback {s.fallback_frames}"
        )
        latency = f"{self.latest.frame_age_ms:.1f} ms" if self.latest else "—"
        ingress = "Read return" if isinstance(self._source_identity, int) else "Qt ingress"
        self.diagnostics.setToolTip(
            f"Since Start ({elapsed:.1f} s). GUI acceptance is not physical display FPS.\n"
            f"Most recent accepted sequence {self._last_sequence}.\n"
            f"Rendered {s.frames_processed / elapsed:.1f}/s · "
            f"Analyzed {s.analysis_completed / elapsed:.1f}/s.\n"
            f"{ingress} to publication "
            f"{latency} · Refresh starts {s.analysis_started} · "
            f"Validated reuse {s.accepted_reuse}.\n"
            f"Stale renders {s.stale_renders} · Stale analyses {s.stale_analyses} · "
            f"GUI invalidations {self.invalidated_pairs} · GUI rejections {self.rejected_pairs}."
        )
