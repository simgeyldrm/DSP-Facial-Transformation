"""DSP Facial Studio desktop application and headless DSP diagnostics."""

from __future__ import annotations

import argparse
import math
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
from scipy.fft import fft2, fftshift

from dsp_facial_studio.core.image_io import load_image, to_luma_raw
from dsp_facial_studio.core.spatial_dsp import (
    gaussian_blur,
    high_boost_filter,
    high_pass_residual,
)
from dsp_facial_studio.core.spectral import (
    SpectralEnergyReport,
    comparable_log_spectra,
    compute_fft2,
    spectral_energy_metrics,
)
from dsp_facial_studio.vision.inspector import (
    GeometryInspectorEngine,
    InspectionResult,
    MaskSelection,
    ProviderChoice,
    draw_legacy_overlay,
    render_inspection_overlay,
)

if TYPE_CHECKING:
    from dsp_facial_studio.camera import CameraSettings, FrameSource
    from dsp_facial_studio.live_session import LiveSession
    from dsp_facial_studio.still_session import StillImageSession

FilterMode = Literal["gaussian", "high_pass", "high_boost"]


def default_sample_path() -> Path:
    """Locate the bundled sample.jpg relative to the repository root."""
    repo_root = Path(__file__).resolve().parents[2]
    return repo_root / "sample.jpg"


@dataclass(frozen=True)
class VerticalSliceResult:
    """Outputs from one non-destructive Phase 1 vertical slice evaluation."""

    original: np.ndarray
    processed: np.ndarray
    display_processed: np.ndarray
    original_spectrum_log: np.ndarray
    processed_spectrum_log: np.ndarray
    shared_log_max: float
    energy_report: SpectralEnergyReport
    elapsed_ms: float
    mode: FilterMode
    sigma: float
    boost_gain: float


class VerticalSliceEngine:
    """Headless scientific controller for the Phase 1 vertical slice."""

    def __init__(
        self,
        image_path: str | Path | None = None,
        *,
        max_dimension: int = 800,
        cutoff_ratio: float = 0.15,
    ) -> None:
        self.max_dimension = max_dimension
        self.cutoff_ratio = cutoff_ratio
        self._image_path: Path | None = None
        self._original: np.ndarray | None = None
        self._original_fft: np.ndarray | None = None

        target = Path(image_path) if image_path is not None else default_sample_path()
        if target.is_file():
            self.load(target)

    @property
    def image_path(self) -> Path | None:
        return self._image_path

    @property
    def original_image(self) -> np.ndarray:
        if self._original is None:
            raise RuntimeError("No image loaded.")
        return self._original

    def load(self, image_path: str | Path) -> np.ndarray:
        """Load and cache the original image and its 2D FFT spectrum."""
        path = Path(image_path)
        img = load_image(path, max_dimension=self.max_dimension)
        self._image_path = path
        self._original = img
        self._original_fft = compute_fft2(img)
        return img

    def process(
        self,
        *,
        sigma: float = 2.0,
        mode: FilterMode = "gaussian",
        boost_gain: float = 1.0,
    ) -> VerticalSliceResult:
        """Run DSP filtering and spectral comparison without mutating the original."""
        if self._original is None or self._original_fft is None:
            raise RuntimeError("No image loaded.")

        t0 = time.perf_counter()
        if mode == "gaussian":
            processed = gaussian_blur(self._original, sigma=sigma)
            display_processed = processed
        elif mode == "high_pass":
            processed = high_pass_residual(self._original, sigma=sigma)
            # Shift signed residual by +0.5 only for human visualization; metrics use signed array.
            display_processed = np.clip(processed + 0.5, 0.0, 1.0).astype(np.float32)
        elif mode == "high_boost":
            processed = high_boost_filter(
                self._original, sigma=sigma, boost_gain=boost_gain, clip=True
            )
            display_processed = processed
        else:
            raise ValueError(f"Unsupported filter mode: {mode}")

        # Compute processed spectrum on signed/raw filtered luminance (before +0.5 display shift).
        if mode == "high_pass":
            luma_hp = to_luma_raw(processed)
            proc_fft = fftshift(fft2(luma_hp))
        else:
            proc_fft = compute_fft2(processed)

        orig_log, proc_log, shared_max = comparable_log_spectra(self._original_fft, proc_fft)
        energy = spectral_energy_metrics(
            self._original_fft, proc_fft, cutoff_ratio=self.cutoff_ratio
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return VerticalSliceResult(
            original=self._original,
            processed=processed,
            display_processed=display_processed,
            original_spectrum_log=orig_log,
            processed_spectrum_log=proc_log,
            shared_log_max=shared_max,
            energy_report=energy,
            elapsed_ms=elapsed_ms,
            mode=mode,
            sigma=float(sigma),
            boost_gain=float(boost_gain),
        )


def _fmt_pct(value: float) -> str:
    return "N/A" if math.isnan(value) else f"{100.0 * value:6.2f}%"


def _fmt_db(value: float) -> str:
    return "N/A" if math.isnan(value) else f"{value:+.2f} dB"


def create_main_window(
    engine: VerticalSliceEngine | None = None,
    inspector_engine: GeometryInspectorEngine | None = None,
    *,
    enable_onnx: bool = False,
    initial_still_path: Path | None = None,
    still_session_factory: Callable[[], StillImageSession] | None = None,
    live_source_factory: Callable[[CameraSettings], FrameSource] | None = None,
    live_session_factory: Callable[..., LiveSession] | None = None,
):
    """Build the shared desktop window while retaining the existing scientific workspaces."""
    import pyqtgraph as pg
    from PySide6.QtCore import Qt, QTimer
    from PySide6.QtWidgets import (
        QComboBox,
        QFileDialog,
        QHBoxLayout,
        QLabel,
        QLineEdit,
        QMainWindow,
        QMessageBox,
        QPlainTextEdit,
        QPushButton,
        QSlider,
        QTabWidget,
        QVBoxLayout,
        QWidget,
    )

    from dsp_facial_studio.live_session import LiveSession
    from dsp_facial_studio.live_workspace import LiveWorkspace
    from dsp_facial_studio.studio_science import ScienceLane, ScienceRequest
    from dsp_facial_studio.studio_theme import (
        STUDIO_STYLE,
        StudioCheckBox,
        configure_offscreen_fonts,
    )
    from dsp_facial_studio.studio_workspace import StillStudio

    configure_offscreen_fonts()
    pg.setConfigOptions(imageAxisOrder="row-major", antialias=True)

    sample = default_sample_path()
    initial_source = initial_still_path or (engine.image_path if engine else None) or sample
    inspector_source = (inspector_engine.image_path if inspector_engine else None) or initial_source
    inspector_providers = (
        inspector_engine.available_providers
        if inspector_engine is not None
        else ("classical_haar", "manual", "onnx_landmarker", "classical_parts")
        if enable_onnx
        else ("classical_haar", "manual", "classical_parts")
    )
    inspector_title = "Geometry and Segmentation Inspector"

    class StudioMainWindow(QMainWindow):
        def __init__(self) -> None:
            super().__init__()
            self._dsp_source = (initial_source, 0)
            self._inspect_source = (inspector_source, 0)
            self._dsp_request_id = self._inspect_request_id = 0
            self._overlay_revision = 0
            self._dsp_lane = ScienceLane(self, VerticalSliceEngine, engine)
            self._inspector_lane = ScienceLane(
                self, partial(GeometryInspectorEngine, enable_onnx=enable_onnx), inspector_engine
            )
            self._dsp_lane.completed.connect(self._dsp_completed)
            self._inspector_lane.completed.connect(self._on_inspection_completed)
            self._dsp_lane.stopped.connect(self.close)
            self._inspector_lane.stopped.connect(self.close)
            self._closing = False
            self._snapshot_in_progress = False
            self._last_inspection: InspectionResult | None = None
            self._science_views = {}
            self._science_dirty = set()
            self._science_shapes = {}

            self.setWindowTitle("DSP Facial Studio")
            self.setStyleSheet(STUDIO_STYLE)
            self.resize(1280, 760)

            self.tabs = QTabWidget()
            self.tabs.setAccessibleName("Workspaces")
            self.tabs.setDocumentMode(True)
            self.setCentralWidget(self.tabs)

            self.still = StillStudio(
                default_sample_path(), enable_onnx=enable_onnx, make_session=still_session_factory
            )
            self.still.shutdown_finished.connect(self.close)
            self.live = LiveWorkspace(live_source_factory, live_session_factory or LiveSession)
            self.live.snapshot_requested.connect(self._capture_live_snapshot)
            self.live.shutdown_finished.connect(self.close)
            self.tabs.addTab(self.still, "Still Studio")
            self.tabs.addTab(self.live, "Live Try-On")
            self._build_dsp_tab()
            self._build_inspector_tab()
            self.tabs.currentChanged.connect(self._activate_workspace)
            self._install_file_shortcuts()
            self._update_workspace_titles()
            if initial_still_path is not None:
                self.still.load_path(initial_still_path)

        @property
        def _inspection_running(self) -> bool:
            return self._inspector_lane.busy

        def _activate_workspace(self) -> None:
            if self._closing:
                return
            tab = self.tabs.currentWidget()
            self.live.activate(tab is self.live)
            if tab is self._dsp_tab and not self._dsp_request_id:
                self._refresh_dsp()
            elif tab is self._inspector_tab and not self._inspect_request_id:
                self.run_inspection_async()
            self._schedule_science_fit()

        def _capture_live_snapshot(self) -> None:
            if self._closing or self._snapshot_in_progress:
                return
            context = self.live.snapshot_context()
            if context is None:
                return
            original_still = self.still.source_revision
            self._snapshot_in_progress = True
            try:
                if self.still.has_edits:
                    choice = QMessageBox.question(
                        self,
                        "Replace Still Studio image?",
                        "Replace the current Still Studio image and its edits with this capture?",
                        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                        QMessageBox.StandardButton.No,
                    )
                    if choice != QMessageBox.StandardButton.Yes:
                        return
                if self._closing or self.still.source_revision != original_still:
                    return
                snapshot = self.live.take_snapshot(context)
                if snapshot is None:
                    return
                if self.still.load_snapshot(snapshot.rgb, snapshot.lipstick, snapshot.glasses):
                    self.live.stop()
                    self.tabs.setCurrentWidget(self.still)
                else:
                    self.live.frame_status.setText(
                        "Still Studio is exporting. Try capture again afterward."
                    )
            finally:
                self._snapshot_in_progress = False

        def _update_workspace_titles(self) -> None:
            index = self.tabs.indexOf(self._inspector_tab)
            label = "Inspector" if self.width() < 760 else inspector_title
            if self.tabs.tabText(index) != label:
                self.tabs.setTabText(index, label)
            self.tabs.setTabToolTip(index, inspector_title)
            self.tabs.tabBar().setAccessibleTabName(index, inspector_title)

        def resizeEvent(self, event) -> None:  # noqa: N802
            super().resizeEvent(event)
            if hasattr(self, "_inspector_tab"):
                self._update_workspace_titles()

        def _install_file_shortcuts(self) -> None:
            from PySide6.QtGui import QKeySequence, QShortcut

            QShortcut(QKeySequence.StandardKey.Open, self, self._open_still)
            QShortcut(QKeySequence.StandardKey.SaveAs, self, self._export_still)

        def _open_still(self) -> None:
            self.tabs.setCurrentWidget(self.still)
            self.still.open_dialog()

        def _export_still(self) -> None:
            self.tabs.setCurrentWidget(self.still)
            self.still.export_dialog()

        # ---------------- Tab 1: Phase 1 DSP Laboratory ----------------
        def _build_dsp_tab(self) -> None:
            tab = QWidget()
            layout = QVBoxLayout(tab)

            controls = QHBoxLayout()
            self.load_btn = QPushButton("Load Image...")
            self.load_btn.clicked.connect(self._on_dsp_load_clicked)
            controls.addWidget(self.load_btn)

            controls.addWidget(QLabel("Filter:"))
            self.mode_combo = QComboBox()
            self.mode_combo.addItem("Gaussian LPF", "gaussian")
            self.mode_combo.addItem("High-Pass Residual", "high_pass")
            self.mode_combo.addItem("High-Boost", "high_boost")
            self.mode_combo.currentIndexChanged.connect(self._refresh_dsp)
            controls.addWidget(self.mode_combo)

            self.sigma_label = QLabel("Sigma: 2.00")
            controls.addWidget(self.sigma_label)
            self.sigma_slider = QSlider(Qt.Orientation.Horizontal)
            self.sigma_slider.setRange(0, 48)
            self.sigma_slider.setValue(8)
            self.sigma_slider.valueChanged.connect(self._refresh_dsp)
            controls.addWidget(self.sigma_slider, stretch=2)

            self.gain_label = QLabel("Boost k: 1.00")
            controls.addWidget(self.gain_label)
            self.gain_slider = QSlider(Qt.Orientation.Horizontal)
            self.gain_slider.setRange(0, 30)
            self.gain_slider.setValue(10)
            self.gain_slider.valueChanged.connect(self._refresh_dsp)
            controls.addWidget(self.gain_slider, stretch=1)

            self.reset_btn = QPushButton("Reset (Sigma=0)")
            self.reset_btn.clicked.connect(self._on_dsp_reset)
            controls.addWidget(self.reset_btn)
            layout.addLayout(controls)

            self.canvas = pg.GraphicsLayoutWidget()
            layout.addWidget(self.canvas, stretch=1)

            self.orig_img_item, self.orig_vb = self._make_image_cell(
                self.canvas, 0, 0, "Original Image"
            )
            self.proc_img_item, self.proc_vb = self._make_image_cell(
                self.canvas, 0, 1, "Processed Image"
            )
            self.orig_fft_item, original_fft_view = self._make_image_cell(
                self.canvas, 1, 0, "Original 2D FFT Log-Magnitude (Shared Scale)"
            )
            self.proc_fft_item, processed_fft_view = self._make_image_cell(
                self.canvas, 1, 1, "Processed 2D FFT Log-Magnitude (Shared Scale)"
            )
            self._link_science_views(self.orig_vb, self.proc_vb)
            self._science_views[tab] = (
                self.orig_vb,
                self.proc_vb,
                original_fft_view,
                processed_fft_view,
            )
            self._dsp_tab = tab

            cmap = pg.colormap.get("inferno")
            lut = cmap.getLookupTable(nPts=256)
            self.orig_fft_item.setLookupTable(lut)
            self.proc_fft_item.setLookupTable(lut)

            self.metrics_label = QLabel(
                "Open this workspace to load the source and compute the filter."
            )
            self.metrics_label.setWordWrap(True)
            self.metrics_label.setStyleSheet("font-family: Consolas, monospace; padding: 6px;")
            layout.addWidget(self.metrics_label)
            self.tabs.addTab(tab, "DSP Laboratory")

        # ---------------- Tab 2: Phase 2 Geometry & Segmentation Inspector ----------------
        def _build_inspector_tab(self) -> None:
            tab = QWidget()
            layout = QVBoxLayout(tab)

            row1 = QHBoxLayout()
            self.insp_load_btn = QPushButton("Load Image...")
            self.insp_load_btn.clicked.connect(self._on_insp_load_clicked)
            row1.addWidget(self.insp_load_btn)

            row1.addWidget(QLabel("Provider:"))
            self.provider_combo = QComboBox()
            provider_labels = {
                "classical_haar": "Classical Haar + Anatomical",
                "onnx_landmarker": "ONNX YuNet + 478 Landmarks (ML)",
                "manual": "Manual Bounding Box",
                "classical_parts": "Classical Haar + Image Parts",
            }
            for key in inspector_providers:
                self.provider_combo.addItem(provider_labels.get(key, key), key)
            self.provider_combo.currentIndexChanged.connect(self.run_inspection_async)
            row1.addWidget(self.provider_combo)

            row1.addWidget(QLabel("Mask:"))
            self.mask_combo = QComboBox()
            mask_choices: list[tuple[str, MaskSelection]] = [
                ("Combined Regions", "combined"),
                ("Face Oval", "face_oval"),
                ("Skin", "skin"),
                ("Outer Lips", "outer_lips"),
                ("Inner Mouth Exclusion", "inner_mouth_exclusion"),
                ("Eyes", "eyes"),
                ("Eyelids", "eyelids"),
                ("Eyebrows", "eyebrows"),
                ("Cheeks", "cheeks"),
                ("Hair", "hair"),
                ("None (Geometry Only)", "none"),
            ]
            for label, value in mask_choices:
                self.mask_combo.addItem(label, value)
            self.mask_combo.currentIndexChanged.connect(self._re_render_overlay)
            row1.addWidget(self.mask_combo)

            self.opacity_label = QLabel("Opacity: 55%")
            row1.addWidget(self.opacity_label)
            self.opacity_slider = QSlider(Qt.Orientation.Horizontal)
            self.opacity_slider.setRange(0, 100)
            self.opacity_slider.setValue(55)
            self.opacity_slider.valueChanged.connect(self._re_render_overlay)
            row1.addWidget(self.opacity_slider, stretch=1)
            layout.addLayout(row1)

            row2 = QHBoxLayout()
            self.bbox_cb = StudioCheckBox("Bounding Box")
            self.bbox_cb.setChecked(True)
            self.bbox_cb.toggled.connect(self._re_render_overlay)
            row2.addWidget(self.bbox_cb)

            self.landmarks_cb = StudioCheckBox("Landmarks")
            self.landmarks_cb.setChecked(True)
            self.landmarks_cb.toggled.connect(self._re_render_overlay)
            row2.addWidget(self.landmarks_cb)

            self.contours_cb = StudioCheckBox("Contours")
            self.contours_cb.setChecked(True)
            self.contours_cb.toggled.connect(self._re_render_overlay)
            row2.addWidget(self.contours_cb)

            self.legacy_cb = StudioCheckBox("Legacy points")
            self.legacy_cb.toggled.connect(self._re_render_overlay)
            row2.addWidget(self.legacy_cb)

            row2.addWidget(QLabel("Manual Box (x,y,w,h):"))
            self.manual_box_edit = QLineEdit()
            self.manual_box_edit.setPlaceholderText("e.g. 210,165,340,360 (blank = auto)")
            row2.addWidget(self.manual_box_edit, stretch=1)

            self.apply_box_btn = QPushButton("Apply Box")
            self.apply_box_btn.clicked.connect(self.run_inspection_async)
            row2.addWidget(self.apply_box_btn)

            self.clear_box_btn = QPushButton("Auto Detect")
            self.clear_box_btn.clicked.connect(self._on_clear_manual_box)
            row2.addWidget(self.clear_box_btn)
            layout.addLayout(row2)

            self.insp_canvas = pg.GraphicsLayoutWidget()
            layout.addWidget(self.insp_canvas, stretch=1)
            self.insp_orig_item, self.insp_orig_vb = self._make_image_cell(
                self.insp_canvas, 0, 0, "Original Image"
            )
            self.insp_out_item, self.insp_out_vb = self._make_image_cell(
                self.insp_canvas, 0, 1, "Geometry & Segmentation Output"
            )
            self._link_science_views(self.insp_orig_vb, self.insp_out_vb)
            self._science_views[tab] = (self.insp_orig_vb, self.insp_out_vb)
            self._inspector_tab = tab

            self.insp_status_label = QLabel(
                "Open this workspace to load the source and analyze its geometry."
            )
            self.insp_status_label.setWordWrap(True)
            self.insp_status_label.setStyleSheet("font-family: Consolas, monospace; padding: 6px;")
            layout.addWidget(self.insp_status_label)
            self.legacy_points = QPlainTextEdit()
            self.legacy_points.setAccessibleName("Legacy reference points in working pixels")
            self.legacy_points.setReadOnly(True)
            self.legacy_points.setMaximumHeight(116)
            self.legacy_points.hide()
            layout.addWidget(self.legacy_points)
            self.tabs.addTab(tab, inspector_title)

        @staticmethod
        def _link_science_views(left, right) -> None:
            # The side-by-side panes share image coordinates. PyQtGraph's built-in
            # X/Y links can align them in screen coordinates during a tab resize.
            def follow(source, target) -> None:
                x_range, y_range = source.viewRange()
                target.setRange(xRange=x_range, yRange=y_range, padding=0)

            left.sigRangeChangedManually.connect(lambda _: follow(left, right))
            right.sigRangeChangedManually.connect(lambda _: follow(right, left))

        def _science_source_changed(self, tab, shape) -> None:
            if self._science_shapes.get(tab) != shape:
                self._science_shapes[tab] = shape
                self._science_dirty.add(tab)
                self._schedule_science_fit()

        def _schedule_science_fit(self) -> None:
            if self.tabs.currentWidget() in self._science_dirty:
                QTimer.singleShot(0, self._fit_science_views)

        def _fit_science_views(self) -> None:
            tab = self.tabs.currentWidget()
            if tab in self._science_dirty and not self._closing:
                self._science_dirty.remove(tab)
                for view in self._science_views[tab]:
                    view.autoRange(padding=0.025)

        @staticmethod
        def _make_image_cell(canvas: pg.GraphicsLayoutWidget, row: int, col: int, title: str):
            plot = canvas.addPlot(row=row, col=col, title=title)
            plot.setAspectLocked(True)
            plot.invertY(True)
            plot.hideAxis("left")
            plot.hideAxis("bottom")
            img_item = pg.ImageItem()
            plot.addItem(img_item)
            return img_item, plot.getViewBox()

        def _on_dsp_load_clicked(self) -> None:
            path, _ = QFileDialog.getOpenFileName(
                self,
                "Select Portrait Image",
                str(self._dsp_source[0].parent),
                "Images (*.png *.jpg *.jpeg *.bmp)",
            )
            if path:
                self._dsp_source = (Path(path), self._dsp_source[1] + 1)
                for plot in (
                    self.orig_img_item,
                    self.proc_img_item,
                    self.orig_fft_item,
                    self.proc_fft_item,
                ):
                    plot.clear()
                self._refresh_dsp()

        def _on_dsp_reset(self) -> None:
            self.sigma_slider.setValue(0)
            self.mode_combo.setCurrentIndex(0)

        def _refresh_dsp(self) -> None:
            if self._closing:
                return
            sigma = self.sigma_slider.value() * 0.25
            gain = self.gain_slider.value() * 0.10
            mode: FilterMode = self.mode_combo.currentData()
            self.sigma_label.setText(f"Sigma: {sigma:.2f}")
            self.gain_label.setText(f"Boost k: {gain:.2f}")
            self.gain_slider.setEnabled(mode == "high_boost")
            self.metrics_label.setText(f"Loading or filtering {self._dsp_source[0].name}…")
            self._dsp_request_id += 1
            self._dsp_lane.submit(
                ScienceRequest(
                    self._dsp_request_id,
                    self._dsp_source,
                    lambda owner: owner.process(sigma=sigma, mode=mode, boost_gain=gain),
                )
            )

        def _dsp_completed(
            self, revision: int, res: VerticalSliceResult | None, error: str
        ) -> None:
            if revision != self._dsp_request_id:
                return
            self.metrics_label.setToolTip(error)
            if res is None:
                self.metrics_label.setText(
                    f"Could not process {self._dsp_source[0].name}. Open an image to try again."
                )
                return
            self.orig_img_item.setImage(res.original, levels=(0.0, 1.0))
            self.proc_img_item.setImage(res.display_processed, levels=(0.0, 1.0))
            self.orig_fft_item.setImage(res.original_spectrum_log, levels=(0.0, 1.0))
            self.proc_fft_item.setImage(res.processed_spectrum_log, levels=(0.0, 1.0))
            self._science_source_changed(self._dsp_tab, res.original.shape[:2])

            rep = res.energy_report
            self.metrics_label.setText(
                f"Mode: {res.mode} | Sigma={res.sigma:.2f} | "
                f"Total Energy Retention: {_fmt_pct(rep.total_energy_retention)} | "
                f"HF Ratio (rho>{rep.cutoff_ratio:.2f}): "
                f"{_fmt_pct(rep.original_hf_ratio)} -> {_fmt_pct(rep.processed_hf_ratio)} | "
                f"HF Retention: {_fmt_pct(rep.hf_energy_retention)} "
                f"({_fmt_db(rep.hf_attenuation_db)}) | "
                f"Latency: {res.elapsed_ms:.2f} ms"
            )

        def _on_insp_load_clicked(self) -> None:
            path, _ = QFileDialog.getOpenFileName(
                self,
                "Select Portrait Image",
                str(self._inspect_source[0].parent),
                "Images (*.png *.jpg *.jpeg *.bmp)",
            )
            if path:
                self._inspect_source = (Path(path), self._inspect_source[1] + 1)
                self._last_inspection = None
                self.legacy_points.clear()
                self.insp_orig_item.clear()
                self.insp_out_item.clear()
                self.run_inspection_async()

        def _on_clear_manual_box(self) -> None:
            self.manual_box_edit.clear()
            self.run_inspection_async()

        def _parse_manual_box(self) -> tuple[float, float, float, float] | None:
            raw = self.manual_box_edit.text().strip()
            if not raw:
                return None
            parts = [float(p.strip()) for p in raw.split(",")]
            if len(parts) != 4:
                raise ValueError("Manual box must have 4 comma-separated numbers: x,y,w,h")
            return (parts[0], parts[1], parts[2], parts[3])

        def run_inspection_async(self) -> None:
            if self._closing:
                return
            self._inspect_request_id += 1
            self._inspector_lane.discard_pending()
            try:
                manual_box = self._parse_manual_box()
            except ValueError as exc:
                self.insp_status_label.setText(f"Invalid manual box: {exc}")
                return

            provider: ProviderChoice = self.provider_combo.currentData()
            mask_sel: MaskSelection = self.mask_combo.currentData()
            opacity = self.opacity_slider.value() / 100.0
            overlay_revision = self._overlay_revision
            show_bbox = self.bbox_cb.isChecked()
            show_landmarks = self.landmarks_cb.isChecked()
            show_contours = self.contours_cb.isChecked()
            self.opacity_label.setText(f"Opacity: {self.opacity_slider.value()}%")
            self.insp_status_label.setText(f"Loading or analyzing {self._inspect_source[0].name}…")
            self._last_inspection = None
            self.insp_out_item.clear()

            def inspect(owner):
                return overlay_revision, owner.inspect(
                    provider=provider,
                    manual_box=manual_box,
                    mask_selection=mask_sel,
                    mask_opacity=opacity,
                    show_bbox=show_bbox,
                    show_landmarks=show_landmarks,
                    show_contours=show_contours,
                )

            self._inspector_lane.submit(
                ScienceRequest(self._inspect_request_id, self._inspect_source, inspect)
            )

        def _on_inspection_completed(self, revision: int, outcome, error: str) -> None:
            if revision != self._inspect_request_id:
                return
            self.insp_status_label.setToolTip(error)
            if outcome is None:
                self.insp_status_label.setText(
                    f"Could not analyze {self._inspect_source[0].name}. "
                    "Check the image and settings."
                )
                return
            overlay_revision, res = outcome
            self._last_inspection = res
            self._display_inspection(res)
            if overlay_revision != self._overlay_revision:
                self._re_render_overlay()

        def _re_render_overlay(self) -> None:
            self._overlay_revision += 1
            self.opacity_label.setText(f"Opacity: {self.opacity_slider.value()}%")
            self.legacy_points.setVisible(self.legacy_cb.isChecked())
            if self._last_inspection is None:
                return
            res = self._last_inspection
            updated = render_inspection_overlay(
                res.original,
                res.geometry,
                res.masks,
                mask_selection=self.mask_combo.currentData(),
                mask_opacity=self.opacity_slider.value() / 100.0,
                show_bbox=self.bbox_cb.isChecked(),
                show_landmarks=self.landmarks_cb.isChecked(),
                show_contours=self.contours_cb.isChecked(),
            )
            updated = self._legacy_display(res, updated)
            self.insp_out_item.setImage(updated, levels=(0.0, 1.0))

        def _legacy_display(self, res: InspectionResult, overlay: np.ndarray) -> np.ndarray:
            if not self.legacy_cb.isChecked():
                return overlay
            self.legacy_points.setPlainText(
                res.legacy.describe()
                if res.legacy
                else "Legacy points unavailable. Enter a face box."
            )
            return draw_legacy_overlay(overlay, res.legacy) if res.legacy else overlay

        def _display_inspection(self, res: InspectionResult) -> None:
            self.insp_orig_item.setImage(res.original, levels=(0.0, 1.0))
            self.insp_out_item.setImage(
                self._legacy_display(res, res.overlay_view), levels=(0.0, 1.0)
            )
            self._science_source_changed(self._inspector_tab, res.original.shape[:2])
            warning = f"{res.provider_warning}\n" if res.provider_warning else ""
            if res.missing_face or res.geometry is None:
                self.insp_status_label.setText(
                    f"{warning}MISSING FACE | Provider: {res.provider_name} | "
                    f"Detect: {res.detection_ms:.2f} ms | "
                    "Enter manual box x,y,w,h to inspect."
                )
                return

            geom = res.geometry
            self.insp_status_label.setToolTip("\n".join(geom.warnings))
            geom_kind = "ESTIMATED" if geom.is_estimated else "DETECTED"
            hair_conf = (
                res.masks.metadata.get("hair_confidence", 0.0) if res.masks is not None else 0.0
            )
            self.insp_status_label.setText(
                f"{warning}Provider: {res.provider_name} | Geometry: {geom_kind} "
                f"(conf={geom.confidence:.2f}, IOD={geom.interocular_distance:.1f}px, "
                f"roll={geom.roll_angle_deg:+.1f} deg) | "
                f"Hair Conf: {hair_conf:.2f} | "
                f"Detect: {res.detection_ms:.2f} ms | Seg: {res.segmentation_ms:.2f} ms | "
                f"Total: {res.total_ms:.2f} ms"
            )

        def closeEvent(self, event) -> None:  # noqa: N802
            self._closing = True
            live_stopped = self.live.shutdown()
            still_stopped = self.still.shutdown()
            dsp_stopped = self._dsp_lane.shutdown()
            inspector_stopped = self._inspector_lane.shutdown()
            if not all((live_stopped, still_stopped, dsp_stopped, inspector_stopped)):
                event.ignore()
                self.setEnabled(False)
                if not inspector_stopped:
                    self.insp_status_label.setText(
                        "Finishing the current inspection before closing…"
                    )
                if not dsp_stopped:
                    self.metrics_label.setText("Finishing the current filter before closing…")
                return
            super().closeEvent(event)

    return StudioMainWindow()


def main(argv: list[str] | None = None) -> int:
    """Run the DSP Facial Studio GUI or headless CLI diagnostic."""
    parser = argparse.ArgumentParser(description="DSP Facial Studio")
    parser.add_argument("--image", type=Path, default=None, help="Path to portrait image.")
    parser.add_argument("--sigma", type=float, default=2.0, help="Initial Gaussian sigma.")
    parser.add_argument(
        "--mode",
        choices=["gaussian", "high_pass", "high_boost"],
        default="gaussian",
        help="DSP filter mode.",
    )
    parser.add_argument("--boost-gain", type=float, default=1.0, help="High-boost gain k.")
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run headless computation and print metrics without opening a window.",
    )
    parser.add_argument(
        "--enable-onnx",
        action="store_true",
        help="Offer optional local ONNX geometry (requires academic approval).",
    )
    args = parser.parse_args(argv)

    if args.headless:
        engine = VerticalSliceEngine(image_path=args.image)
        res = engine.process(sigma=args.sigma, mode=args.mode, boost_gain=args.boost_gain)
        rep = res.energy_report
        print(
            f"Image: {engine.image_path} | Shape: {res.original.shape} | "
            f"Mode: {res.mode} | Sigma: {res.sigma:.2f}"
        )
        print(
            f"Total Energy Retention: {_fmt_pct(rep.total_energy_retention)} | "
            f"HF Ratio: {_fmt_pct(rep.original_hf_ratio)} -> "
            f"{_fmt_pct(rep.processed_hf_ratio)} | "
            f"HF Retention: {_fmt_pct(rep.hf_energy_retention)} "
            f"({_fmt_db(rep.hf_attenuation_db)}) | "
            f"Latency: {res.elapsed_ms:.2f} ms"
        )
        return 0

    from PySide6.QtWidgets import QApplication

    app = QApplication(sys.argv)
    window = create_main_window(enable_onnx=args.enable_onnx, initial_still_path=args.image)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
