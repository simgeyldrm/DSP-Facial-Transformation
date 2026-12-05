"""Phase 1 Vertical Slice: Image + Gaussian/DSP Filter + Comparable 2D FFT Studio.

Separates ``VerticalSliceEngine`` (pure scientific computation, testable headlessly)
from ``VerticalSliceWindow`` (PySide6 + PyQtGraph interactive display).
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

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


def create_main_window(engine: VerticalSliceEngine):
    """Build and return the PySide6 + PyQtGraph vertical slice window."""
    import pyqtgraph as pg
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import (
        QComboBox,
        QFileDialog,
        QHBoxLayout,
        QLabel,
        QMainWindow,
        QPushButton,
        QSlider,
        QVBoxLayout,
        QWidget,
    )

    pg.setConfigOptions(imageAxisOrder="row-major", antialias=True)

    class VerticalSliceWindow(QMainWindow):
        def __init__(self, slice_engine: VerticalSliceEngine) -> None:
            super().__init__()
            self.engine = slice_engine
            self.setWindowTitle("DSP Facial Studio — Phase 1 Vertical Slice")
            self.resize(1240, 860)

            root = QWidget()
            layout = QVBoxLayout(root)
            self.setCentralWidget(root)

            # Controls bar
            controls = QHBoxLayout()
            self.load_btn = QPushButton("Load Image...")
            self.load_btn.clicked.connect(self._on_load_clicked)
            controls.addWidget(self.load_btn)

            controls.addWidget(QLabel("Filter:"))
            self.mode_combo = QComboBox()
            self.mode_combo.addItem("Gaussian LPF", "gaussian")
            self.mode_combo.addItem("High-Pass Residual", "high_pass")
            self.mode_combo.addItem("High-Boost", "high_boost")
            self.mode_combo.currentIndexChanged.connect(self._refresh)
            controls.addWidget(self.mode_combo)

            self.sigma_label = QLabel("Sigma: 2.00")
            controls.addWidget(self.sigma_label)
            self.sigma_slider = QSlider(Qt.Orientation.Horizontal)
            self.sigma_slider.setRange(0, 48)  # 0.00 to 12.00 in 0.25 steps
            self.sigma_slider.setValue(8)
            self.sigma_slider.valueChanged.connect(self._refresh)
            controls.addWidget(self.sigma_slider, stretch=2)

            self.gain_label = QLabel("Boost k: 1.00")
            controls.addWidget(self.gain_label)
            self.gain_slider = QSlider(Qt.Orientation.Horizontal)
            self.gain_slider.setRange(0, 30)  # 0.0 to 3.0 in 0.1 steps
            self.gain_slider.setValue(10)
            self.gain_slider.valueChanged.connect(self._refresh)
            controls.addWidget(self.gain_slider, stretch=1)

            self.reset_btn = QPushButton("Reset (Sigma=0)")
            self.reset_btn.clicked.connect(self._on_reset)
            controls.addWidget(self.reset_btn)
            layout.addLayout(controls)

            # 2x2 PyQtGraph grid
            self.canvas = pg.GraphicsLayoutWidget()
            layout.addWidget(self.canvas, stretch=1)

            self.orig_img_item, self.orig_vb = self._make_image_cell(0, 0, "Original Image")
            self.proc_img_item, self.proc_vb = self._make_image_cell(0, 1, "Processed Image")
            self.orig_fft_item, _ = self._make_image_cell(
                1, 0, "Original 2D FFT Log-Magnitude (Shared Scale)"
            )
            self.proc_fft_item, _ = self._make_image_cell(
                1, 1, "Processed 2D FFT Log-Magnitude (Shared Scale)"
            )
            # Link spatial pan/zoom and spectral pan/zoom
            self.proc_vb.setXLink(self.orig_vb)
            self.proc_vb.setYLink(self.orig_vb)

            cmap = pg.colormap.get("inferno")
            lut = cmap.getLookupTable(nPts=256)
            self.orig_fft_item.setLookupTable(lut)
            self.proc_fft_item.setLookupTable(lut)

            self.metrics_label = QLabel("Ready")
            self.metrics_label.setStyleSheet("font-family: Consolas, monospace; padding: 6px;")
            layout.addWidget(self.metrics_label)

            self._refresh()

        def _make_image_cell(self, row: int, col: int, title: str):
            plot = self.canvas.addPlot(row=row, col=col, title=title)
            plot.setAspectLocked(True)
            plot.invertY(True)
            plot.hideAxis("left")
            plot.hideAxis("bottom")
            img_item = pg.ImageItem()
            plot.addItem(img_item)
            return img_item, plot.getViewBox()

        def _on_load_clicked(self) -> None:
            path, _ = QFileDialog.getOpenFileName(
                self,
                "Select Portrait Image",
                str(self.engine.image_path.parent if self.engine.image_path else Path.cwd()),
                "Images (*.png *.jpg *.jpeg *.bmp)",
            )
            if path:
                self.engine.load(path)
                self._refresh()

        def _on_reset(self) -> None:
            self.sigma_slider.setValue(0)
            self.mode_combo.setCurrentIndex(0)

        def _refresh(self) -> None:
            sigma = self.sigma_slider.value() * 0.25
            gain = self.gain_slider.value() * 0.10
            mode: FilterMode = self.mode_combo.currentData()
            self.sigma_label.setText(f"Sigma: {sigma:.2f}")
            self.gain_label.setText(f"Boost k: {gain:.2f}")
            self.gain_slider.setEnabled(mode == "high_boost")

            res = self.engine.process(sigma=sigma, mode=mode, boost_gain=gain)

            self.orig_img_item.setImage(res.original, levels=(0.0, 1.0))
            self.proc_img_item.setImage(res.display_processed, levels=(0.0, 1.0))
            self.orig_fft_item.setImage(res.original_spectrum_log, levels=(0.0, 1.0))
            self.proc_fft_item.setImage(res.processed_spectrum_log, levels=(0.0, 1.0))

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

    return VerticalSliceWindow(engine)


def main(argv: list[str] | None = None) -> int:
    """Run the Phase 1 vertical slice GUI or headless CLI diagnostic."""
    parser = argparse.ArgumentParser(description="DSP Facial Studio — Phase 1 Vertical Slice")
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
    args = parser.parse_args(argv)

    engine = VerticalSliceEngine(image_path=args.image)
    if args.headless:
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
    window = create_main_window(engine)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
