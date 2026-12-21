"""Window-level Still Studio integration for local images and accepted effects."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import partial
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from PySide6.QtCore import QSignalBlocker, Qt, Signal, Slot
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from dsp_facial_studio.effects.composition import EffectRecipe, TintPresetRef
from dsp_facial_studio.effects.glasses import GlassesSettings
from dsp_facial_studio.still_session import StillImageSession
from dsp_facial_studio.studio_controls import (
    PROVIDER_LABELS,
    EffectControls,
    GeometryCard,
    QualityCard,
    note,
    show_execution,
)
from dsp_facial_studio.studio_view import ComparisonView
from dsp_facial_studio.studio_worker import (
    GeometryChoice,
    StillDispatcher,
    StillRequest,
    StudioResult,
)

WORKING_LIMIT = 1200
IMAGE_FILTER = "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp)"
PNG_FILTER = "PNG image (*.png)"
JPEG_FILTER = "JPEG image (*.jpg *.jpeg)"


class StillStudio(QWidget):
    accepted = Signal(object)
    exported = Signal(object)
    metrics_finished = Signal(object)
    scientific_snapshot_finished = Signal(object)
    revision_changed = Signal()
    shutdown_finished = Signal()

    def __init__(
        self,
        sample: Path,
        *,
        enable_onnx: bool,
        prefer_onnx: bool = False,
        make_session: Callable[[], StillImageSession] | None = None,
    ) -> None:
        super().__init__()
        self._sample = sample
        self._path: Path | None = None
        self._source_rgb: np.ndarray | None = None
        self._source_id = self._revision = 0
        self._recipe = EffectRecipe()
        self._default_geometry = (
            GeometryChoice("onnx_landmarker") if enable_onnx and prefer_onnx else GeometryChoice()
        )
        self._geometry = self._default_geometry
        self._saving = self._closing = False
        self.stale_results = 0
        self.latest: StudioResult | None = None
        self.metrics_result: StudioResult | None = None
        self.metrics_request_ms: float | None = None
        self._measuring = False
        self._scientific_pending = False
        self.request_to_result_ms: float | None = None
        self.dispatcher = StillDispatcher(
            self,
            make_session
            or partial(StillImageSession, enable_onnx=enable_onnx, max_dimension=WORKING_LIMIT),
        )
        self.dispatcher.phase.connect(self._phase)
        self.dispatcher.completed.connect(self._receive)
        self.dispatcher.stopped.connect(self.shutdown_finished)
        self.dispatcher.shutdown_error.connect(self._shutdown_error)

        self.controls = EffectControls()
        self.quality = QualityCard()
        self.quality.calculate.clicked.connect(self.calculate_metrics)
        self.quality.export.clicked.connect(self.export_metrics_dialog)
        self.geometry = GeometryCard(enable_onnx=enable_onnx)
        self.geometry.provider.setCurrentIndex(
            self.geometry.provider.findData(self._default_geometry.provider)
        )
        self.geometry.apply_requested.connect(self.apply_geometry)
        self.compare = ComparisonView()
        self.geometry.overlay_changed.connect(self.compare.show_geometry)
        self.geometry.picking_changed.connect(self.compare.set_picking)
        self.geometry.corner_changed.connect(self.compare.set_first_box_corner)
        self.compare.point_picked.connect(self.geometry.picked)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 10)
        root.setSpacing(10)
        self.open_button = QPushButton("Open image…")
        self.open_button.setProperty("accent", True)
        self.open_button.clicked.connect(self.open_dialog)
        self.sample_button = QPushButton("Load sample")
        samples = sample.parent
        if sample.name == "sample.jpg" and (samples / "app" / "signal-chart.png").is_file():
            samples = samples / "app"
        chart = samples / "signal-chart.png"
        if chart.is_file() and (samples / "portrait.jpg").is_file():
            self._sample = samples / "portrait.jpg"
            menu = QMenu(self.sample_button)
            for title, filename in (
                ("Portrait 01 \u2014 Natural", "portrait.jpg"),
                ("Portrait 03 \u2014 Curly Hair", "curly.jpg"),
                ("Portrait 07 \u2014 Dark Hair", "dark.jpg"),
                ("Signal Chart", "signal-chart.png"),
            ):
                path = samples / filename
                if path.is_file():
                    action = menu.addAction(title)
                    action.triggered.connect(lambda checked=False, p=path: self.load_path(p))
            menu.setDefaultAction(menu.actions()[0])
            self.sample_button.setMenu(menu)
        else:
            self.sample_button.clicked.connect(self.load_sample)
        self.reset_button = QPushButton("Reset all effects")
        self.reset_button.clicked.connect(self.reset_all)
        self.export_button = QPushButton("Export…")
        self.export_button.clicked.connect(self.export_dialog)
        self.source_label = note("No source selected")
        self.source_label.setWordWrap(False)
        self.source_label.setMinimumWidth(0)
        self.source_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        source_bar = QHBoxLayout()
        for button in (self.open_button, self.sample_button):
            source_bar.addWidget(button)
        source_bar.addWidget(self.source_label, 1)
        source_bar.addWidget(self.reset_button)
        source_bar.addWidget(self.export_button)
        root.addLayout(source_bar)

        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setChildrenCollapsible(False)
        self.categories = QListWidget()
        self.categories.setAccessibleName("Effect categories")
        self.categories.setMinimumWidth(145)
        self.categories.setMaximumWidth(280)
        self.compact_categories = QComboBox()
        self.compact_categories.setAccessibleName("Effect categories")
        self.compact_categories.hide()
        self._compact = False
        self.pages = QStackedWidget()
        for category, cards in (
            *self.controls.pages,
            ("Quality metrics", (self.quality,)),
            ("Geometry source", (self.geometry,)),
        ):
            self.categories.addItem(category)
            self.compact_categories.addItem(category)
            container = QWidget()
            contents = QVBoxLayout(container)
            contents.setContentsMargins(0, 0, 7, 0)
            contents.setSpacing(9)
            for card in cards:
                contents.addWidget(card)
                if card not in (self.geometry, self.quality):
                    card.changed.connect(self._recipe_changed)
            contents.addStretch()
            scroll = QScrollArea()
            scroll.setFrameShape(QFrame.Shape.NoFrame)
            scroll.setWidgetResizable(True)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            scroll.setWidget(container)
            self.pages.addWidget(scroll)
        self.categories.currentRowChanged.connect(self._select_page)
        self.compact_categories.currentIndexChanged.connect(self._select_page)
        self.categories.setCurrentRow(0)
        control_pane = QWidget()
        control_pane.setMinimumWidth(245)
        control_pane.setMaximumWidth(510)
        control_layout = QVBoxLayout(control_pane)
        control_layout.setContentsMargins(0, 0, 0, 0)
        control_layout.addWidget(self.compact_categories)
        control_layout.addWidget(self.pages, 1)

        center = QWidget()
        center_box = QVBoxLayout(center)
        center_box.setContentsMargins(0, 0, 0, 0)
        center_box.setSpacing(8)
        self.zoom = QLabel("—")
        self.fit_button = QPushButton("Fit / reset view")
        self.fit_button.clicked.connect(self.compare.fit)
        self.actual_button = QPushButton("100%")
        self.actual_button.setToolTip("One working-image pixel per device pixel")
        self.actual_button.clicked.connect(self.compare.actual_pixels)
        self.compare.zoom_changed.connect(self._update_zoom)
        tools = QHBoxLayout()
        tools.addStretch()
        tools.addWidget(self.fit_button)
        tools.addWidget(self.actual_button)
        tools.addWidget(self.zoom)
        center_box.addLayout(tools)
        labels = QHBoxLayout()
        for title in ("Original", "Edited"):
            label = QLabel(title)
            label.setProperty("role", "section")
            label.setAlignment(Qt.AlignmentFlag.AlignHCenter)
            labels.addWidget(label, 1)
        center_box.addLayout(labels)
        center_box.addWidget(self.compare, 1)
        for pane in (self.categories, center, control_pane):
            self.splitter.addWidget(pane)
        for index, stretch in enumerate((0, 1, 0)):
            self.splitter.setStretchFactor(index, stretch)
        self.splitter.setSizes([148, 744, 308])
        root.addWidget(self.splitter, 1)

        self.status_label = QLabel()
        self.status_label.setObjectName("studioStatus")
        self.status_label.setTextFormat(Qt.TextFormat.PlainText)
        self.status_label.setWordWrap(True)
        self.status_label.setAccessibleName("Still Studio status")
        self.detail_label = note("")
        self.detail_label.setTextFormat(Qt.TextFormat.PlainText)
        self.detail_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.size_label = note("")
        self.size_label.setWordWrap(False)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)
        self.progress.setFixedSize(72, 7)
        self.progress.setAccessibleName("Still Studio processing")
        footer = QHBoxLayout()
        footer.addWidget(self.status_label, 1)
        footer.addWidget(self.progress)
        footer.addWidget(self.size_label)
        root.addLayout(footer)
        root.addWidget(self.detail_label)
        self.execution_label = note("")
        self.execution_label.setAccessibleName("Still processing backend")
        root.addWidget(self.execution_label)
        self._status("No image loaded", "Open a local image or load the bundled portrait.")
        self._update_controls()

    @property
    def recipe(self) -> EffectRecipe:
        return self._recipe

    @property
    def source_revision(self) -> tuple[int, int]:
        return self._source_id, self._revision

    @property
    def has_edits(self) -> bool:
        return self._recipe != EffectRecipe() or self._geometry != self._default_geometry

    @property
    def export_ready(self) -> bool:
        return bool(
            self.latest
            and self._is_current(self.latest.request)
            and not self._saving
            and not self._scientific_pending
            and not self._closing
        )

    @property
    def metrics_ready(self) -> bool:
        return bool(
            self.export_ready
            and not self._measuring
            and self.metrics_result
            and self.metrics_result.measurements
            and self._is_current(self.metrics_result.request)
        )

    def _is_current(self, request: StillRequest) -> bool:
        return (self._source_id, self._revision) == (request.source_id, request.revision)

    def _update_zoom(self, value: float) -> None:
        self.zoom.setText(f"{value:.0f}%" if self.latest else "—")

    def _select_page(self, row: int) -> None:
        self.pages.setCurrentIndex(row)
        with QSignalBlocker(self.categories), QSignalBlocker(self.compact_categories):
            self.categories.setCurrentRow(row)
            self.compact_categories.setCurrentIndex(row)
        if row != self.pages.count() - 1:
            self.geometry.cancel_picking()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        compact = event.size().width() < 760
        if compact != self._compact:
            self._compact = compact
            self.categories.setVisible(not compact)
            self.compact_categories.setVisible(compact)
            center = max(230, event.size().width() - (285 if compact else 435))
            self.splitter.setSizes([0 if compact else 148, center, 270 if compact else 308])

    def _status(self, state: str, detail: str = "", *, error: bool = False) -> None:
        self.status_label.setText(state)
        self.progress.setVisible(
            state
            in {
                "Loading",
                "Geometry analysis",
                "Rendering",
                "Waiting to render",
                "Waiting for geometry analysis",
                "Exporting",
                "Calculating metrics",
                "Exporting metrics",
                "Closing",
            }
        )
        self.status_label.setProperty("error", error)
        self.status_label.style().unpolish(self.status_label)
        self.status_label.style().polish(self.status_label)
        self.detail_label.setToolTip(detail)
        self.detail_label.setText(detail)

    def _update_controls(self) -> None:
        editable = not self._saving and not self._closing
        loaded = self.latest is not None
        self.open_button.setEnabled(editable)
        self.sample_button.setEnabled(editable)
        self.pages.setEnabled(editable and loaded)
        self.reset_button.setEnabled(editable and loaded)
        self.fit_button.setEnabled(loaded)
        self.actual_button.setEnabled(loaded)
        self.export_button.setEnabled(self.export_ready and not self._measuring)
        self.quality.calculate.setEnabled(self.export_ready and not self._measuring)
        self.quality.export.setEnabled(self.metrics_ready)

    @Slot()
    def open_dialog(self) -> None:
        if self._saving or self._closing:
            return
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "Open local image",
            str(self._path.parent if self._path else self._sample.parent),
            IMAGE_FILTER,
        )
        if selected:
            self.load_path(Path(selected))

    @Slot()
    def load_sample(self) -> None:
        self.load_path(self._sample)

    def load_path(self, path: Path) -> None:
        if self._saving or self._closing:
            return
        self._load_source(Path(path))

    def load_snapshot(
        self, rgb: np.ndarray, lipstick: TintPresetRef | None, glasses: GlassesSettings | None
    ) -> bool:
        if self._saving or self._closing:
            return False
        if rgb.flags.writeable:
            rgb = rgb.copy(order="C")
            rgb.setflags(write=False)
        self._load_source(None, rgb=rgb, lipstick=lipstick, glasses=glasses)
        return True

    def _load_source(
        self,
        path: Path | None,
        *,
        rgb: np.ndarray | None = None,
        lipstick: TintPresetRef | None = None,
        glasses: GlassesSettings | None = None,
    ) -> None:
        self._source_id += 1
        self._path, self._source_rgb = path, rgb
        self.latest = None
        self.controls.reset()
        if lipstick is not None:
            self.controls.lipstick.apply_value(lipstick)
        if glasses is not None:
            self.controls.glasses.apply_value(glasses)
        self.geometry.reset()
        self.geometry.provider.setCurrentIndex(
            self.geometry.provider.findData(self._default_geometry.provider)
        )
        self.provenance_reset()
        self._recipe, self._geometry = self.controls.recipe(), self._default_geometry
        self.compare.clear()
        self.size_label.clear()
        name = path.name if path is not None else "Camera snapshot"
        self.source_label.setText(name)
        self.source_label.setToolTip(str(path) if path is not None else name)
        self._status("Loading", name)
        self._queue()

    def provenance_reset(self) -> None:
        self.geometry.provenance.setToolTip("")
        self.geometry.provenance.setText("Detected · blue    Estimated · amber    Manual · mint")

    @Slot()
    def reset_all(self) -> None:
        if not self._saving and not self._closing and self.latest:
            revision = self._revision
            self.controls.reset()
            self._recipe_changed()
            if revision == self._revision and (self._measuring or self.metrics_result):
                self._queue()

    @Slot()
    def _recipe_changed(self) -> None:
        if self._saving or self._closing or self.latest is None:
            return
        try:
            recipe = self.controls.recipe()
        except (ValueError, TypeError) as exc:
            self._status("Invalid effect parameters", str(exc), error=True)
            return
        if recipe != self._recipe:
            self._recipe = recipe
            self._status("Waiting to render")
            self._queue()

    @Slot()
    def apply_geometry(self) -> None:
        if self._saving or self._closing or self.latest is None or self.latest.original is None:
            return
        try:
            self._geometry = self.geometry.choice(self.latest.original.hw)
        except ValueError as exc:
            self._status("Invalid manual geometry", str(exc), error=True)
            return
        self.geometry.overlay.setChecked(True)
        self._status("Waiting for geometry analysis")
        self._queue(inspect=True)

    def _queue(self, *, inspect: bool = False) -> None:
        show_execution(self.execution_label, None)
        self._revision += 1
        self._scientific_pending = False
        self.metrics_result = self.metrics_request_ms = None
        self._measuring = False
        self.quality.show_metrics(None)
        self.dispatcher.submit(
            StillRequest(
                self._source_id,
                self._revision,
                self._path,
                self._recipe,
                self._geometry,
                perf_counter_ns(),
                inspect=inspect,
                source_rgb=self._source_rgb,
            )
        )
        self._update_controls()
        self.revision_changed.emit()

    @Slot(object, str)
    def _phase(self, request: StillRequest, stage: str) -> None:
        if not self._closing and self._is_current(request):
            self._status(stage)

    @Slot(object)
    def _receive(self, result: StudioResult) -> None:
        if self._closing:
            return
        if not self._is_current(result.request):
            self.stale_results += 1
            return
        if result.request.scientific_transfer:
            self._scientific_pending = False
            self._update_controls()
            self.scientific_snapshot_finished.emit(result)
            return
        if result.request.calculate_metrics:
            self._measuring = False
            if result.error:
                self.quality.show_metrics(None, "Calculation failed. See the status below.")
                self._status("Metric calculation failed", result.error, error=True)
            else:
                self.metrics_result = result
                self.quality.show_metrics(result.measurements, "Measured current working render.")
                self._status("Ready", "Quality metrics calculated for the current comparison.")
                self.metrics_request_ms = (perf_counter_ns() - result.request.submitted_ns) / 1e6
            self._update_controls()
            self.metrics_finished.emit(result)
            return
        if result.request.export_to is not None or result.request.metrics_to is not None:
            self._saving = False
            if result.error:
                self._status("Export failed", result.error, error=True)
            else:
                self._status(
                    "Export saved", str(result.request.export_to or result.request.metrics_to)
                )
            self._update_controls()
            self.exported.emit(result)
            return
        if result.error:
            if result.stage == "Loading":
                self._status(
                    "Loading failed",
                    f"Could not open {result.request.path.name}. Choose a readable image."
                    if result.request.path is not None
                    else "Could not load the camera snapshot. Capture another frame.",
                    error=True,
                )
                self.detail_label.setToolTip(result.error)
            else:
                self._status(f"{result.stage} failed", result.error, error=True)
            self._update_controls()
            self.accepted.emit(result)
            return

        assert result.original and result.processed and result.native_hw
        self._source_rgb = None
        self.latest = result
        self.compare.set_frames(result.original, result.processed)
        self.compare.set_geometry(result.box, result.landmarks)
        h, w = result.original.hw
        native_h, native_w = result.native_hw
        detail = f"Source {native_w} × {native_h}   ·   Working {w} × {h}"
        self.source_label.setText(result.request.source_name)
        self.size_label.setText(detail)
        label = result.request.path or result.request.source_name
        self.source_label.setToolTip(f"{label}\n{detail}")
        provider = PROVIDER_LABELS.get(
            result.request.geometry.provider, result.request.geometry.provider
        )
        if result.provider:
            provider = f"{PROVIDER_LABELS.get(result.provider, result.provider)}"
        elif not result.analyzed:
            provider += " (analysis on demand)"
        provider_detail = f"Provider: {provider}"
        if result.landmarks:
            sources = [source for _, _, source in result.landmarks]
            summary = " · ".join(
                f"{sources.count(name)} {name}"
                for name in ("detected", "heuristic", "estimated", "manual", "unavailable")
                if name in sources
            )
            provider_detail += f"   ·   {summary}"
            anchors = {name: source for name, _, source in result.landmarks}
            nose = anchors.get("nose_tip", "unavailable")
            mouth = anchors.get("mouth_center", "unavailable")
            part_status = f"Nose: {nose} · Mouth: {mouth}"
            diagnostics = [
                f"{name.replace('_', ' ')} ({xy[0]:.1f}, {xy[1]:.1f}) · {source}"
                for name, xy, source in result.landmarks
            ]
            diagnostics.extend(
                f"{part.name}: {part.reason}" for part in result.parts if part.reason
            )
            if result.legacy:
                diagnostics.extend(("", result.legacy.describe()))
            self.geometry.provenance.setToolTip("\n".join(diagnostics))
            self.geometry.provenance.setText(
                f"{summary}\n{part_status}\n"
                "Detected · blue    Heuristic · violet    Estimated · amber    Manual · mint"
            )
        else:
            self.provenance_reset()
        elapsed = dict(result.timings_ms)["worker_total"]
        cache = (
            f"   ·   Cache {result.cache.retained_array_bytes / 2**20:.1f} MiB"
            if result.cache
            else ""
        )
        detail = f"{provider_detail}   ·   Worker {elapsed:.0f} ms{cache}"
        needs_face = result.request.inspect or result.request.recipe.needs_geometry
        if needs_face and result.analyzed and not result.landmarks:
            state = "Manual geometry required"
            detail += "   ·   Enter a face box in Geometry source."
        elif result.warnings:
            unavailable = (
                result.request.recipe.needs_geometry and result.processed is result.original
            )
            state = "Effect unavailable" if unavailable else "Ready with diagnostics"
        else:
            state = "Ready"
        self._status(state, detail)
        show_execution(self.execution_label, result.execution)
        if result.warnings:
            self.detail_label.setText(f"{detail}\n{result.warnings[0]}")
            self.detail_label.setToolTip("\n".join((detail, *result.warnings)))
        self.request_to_result_ms = (perf_counter_ns() - result.request.submitted_ns) / 1e6
        self._update_controls()
        self.accepted.emit(result)

    def _suggested_export(self, suffix: str) -> Path:
        source = self._path or (self._sample.parent / "camera-snapshot")
        return source.with_name(f"{source.stem}{suffix}")

    @Slot()
    def export_dialog(self) -> None:
        if not self.export_ready or self._measuring or self.latest is None:
            return
        current = self.latest
        assert current.original and current.native_hw
        h, w = current.original.hw
        reduced = current.native_hw != current.original.hw
        if reduced:
            yes = QMessageBox.question(
                self,
                "Working-resolution export",
                f"Export the current edit at {w} × {h} working pixels?",
            )
            if yes != QMessageBox.StandardButton.Yes:
                return
        target, selected_format = QFileDialog.getSaveFileName(
            self,
            f"Export current edit · {w} × {h}",
            str(self._suggested_export("-edited.png")),
            f"{PNG_FILTER};;{JPEG_FILTER}",
            PNG_FILTER,
            QFileDialog.Option.DontConfirmOverwrite,
        )
        if target:
            if self.latest is not current or not self.export_ready:
                return
            path = Path(target)
            extensions = (".jpg", ".jpeg") if selected_format == JPEG_FILTER else (".png",)
            if path.suffix.lower() not in extensions:
                path = path.with_suffix(extensions[0])
            self.export_current(path, allow_working_resolution=reduced)

    def export_current(self, path: Path, *, allow_working_resolution: bool = False) -> bool:
        if not self.export_ready or self._measuring or self.latest is None:
            return False
        self._saving = True
        self._status("Exporting")
        self.dispatcher.submit(
            StillRequest(
                self._source_id,
                self._revision,
                self._path,
                self._recipe,
                self._geometry,
                perf_counter_ns(),
                export_to=Path(path),
                allow_working_resolution=allow_working_resolution,
            )
        )
        self._update_controls()
        return True

    @Slot()
    def calculate_metrics(self) -> bool:
        if not self.export_ready or self._measuring or self.latest is None:
            return False
        self._measuring = True
        self.metrics_result = self.metrics_request_ms = None
        self.quality.show_metrics(None, "Calculating…")
        self.dispatcher.submit(
            replace(self.latest.request, submitted_ns=perf_counter_ns(), calculate_metrics=True)
        )
        self._update_controls()
        return True

    def request_scientific_snapshot(self) -> bool:
        if not self.export_ready or self._measuring or self.latest is None:
            return False
        self._scientific_pending = True
        self.dispatcher.submit(
            replace(self.latest.request, scientific_transfer=True, submitted_ns=perf_counter_ns())
        )
        self._update_controls()
        return True

    @Slot()
    def export_metrics_dialog(self) -> None:
        if not self.metrics_ready:
            return
        current = self.metrics_result
        target, _ = QFileDialog.getSaveFileName(
            self,
            "Save scientific metrics",
            str(self._suggested_export("-metrics.json")),
            "JSON report (*.json)",
            options=QFileDialog.Option.DontConfirmOverwrite,
        )
        if target and self.metrics_result is current:
            path = Path(target)
            self.export_current_metrics(
                path if path.suffix.lower() == ".json" else path.with_suffix(".json")
            )

    def export_current_metrics(self, path: Path) -> bool:
        if not self.metrics_ready or self.latest is None:
            return False
        self._saving = True
        self._status("Exporting metrics")
        self.dispatcher.submit(
            replace(self.latest.request, submitted_ns=perf_counter_ns(), metrics_to=Path(path))
        )
        self._update_controls()
        return True

    @Slot(str)
    def _shutdown_error(self, detail: str) -> None:
        self._status("Worker cleanup error", detail, error=True)

    def shutdown(self) -> bool:
        self._closing = True
        self._update_controls()
        stopped = self.dispatcher.shutdown()
        if not stopped:
            self._status("Closing", "Finishing the active still-image operation.")
        return stopped
