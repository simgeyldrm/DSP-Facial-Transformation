"""Auxiliary plots within the existing DSP Laboratory tab."""

from __future__ import annotations

import math

import pyqtgraph as pg
from PySide6.QtCore import QRectF
from PySide6.QtWidgets import QLabel, QTabWidget, QVBoxLayout, QWidget
from scipy.fft import fftfreq, fftshift

from dsp_facial_studio.scientific_lab import LabResult


def frequency_rect(shape: tuple[int, int]) -> QRectF:
    """Position image bins on the centered FFT grid, including half-bin edges."""
    h, w = shape
    return QRectF(
        float(fftshift(fftfreq(w))[0] - 0.5 / w), float(fftshift(fftfreq(h))[0] - 0.5 / h), 1.0, 1.0
    )


class LabPlots(QTabWidget):
    def __init__(self, main_canvas: pg.GraphicsLayoutWidget, make_image_cell) -> None:
        super().__init__()
        self.setDocumentMode(True)
        self.addTab(main_canvas, "Images / FFT")
        phase_page = pg.GraphicsLayoutWidget()
        self.phase_a, _ = make_image_cell(phase_page, 0, 0, "Input phase (rad)", frequency=True)
        self.phase_b, _ = make_image_cell(phase_page, 0, 1, "Result phase (rad)", frequency=True)
        self.residual, _ = make_image_cell(phase_page, 1, 0, "Signed BT.601 residual")
        signed = pg.ColorMap(
            [0.0, 0.5, 1.0], [(42, 105, 180), (224, 228, 236), (186, 68, 72)]
        ).getLookupTable(nPts=256)
        phase = pg.ColorMap(
            [0.0, 0.25, 0.5, 0.75, 1.0],
            [(77, 81, 154), (30, 154, 147), (227, 204, 104), (196, 88, 107), (77, 81, 154)],
        ).getLookupTable(nPts=256)
        for item in (self.phase_a, self.phase_b):
            item.setLookupTable(phase)
        self.residual.setLookupTable(signed)
        self.phase_note = self._note("")
        self._page("Phase / residual", phase_page, self.phase_note)

        curves = pg.GraphicsLayoutWidget()
        self.radial = curves.addPlot(row=0, col=0, title="Radial spectral energy (DC separate)")
        self.radial.addLegend()
        self.radial.setLabel("bottom", "Radius (cycles/working pixel)")
        self.radial.setLabel("left", "Mean-square energy / bin")
        self.energy_a = self.radial.plot(name="Input", pen=pg.mkPen("#64c1ff", width=2))
        self.energy_b = self.radial.plot(name="Result", pen=pg.mkPen("#f4a56c", width=2))
        self.response = curves.addPlot(row=1, col=0, title="Filter response at fy = 0")
        self.response.addLegend()
        self.response.setLabel("bottom", "Horizontal frequency (cycles/working pixel)")
        self.response.setLabel("left", "Signed gain")
        self.actual = self.response.plot(name="Discrete kernel", pen=pg.mkPen("#64c1ff", width=2))
        self.ideal = self.response.plot(
            name="Ideal continuous",
            pen=pg.mkPen("#f4a56c", width=2, style=pg.QtCore.Qt.PenStyle.DashLine),
        )
        axis_note = self._note("")
        self.energy_note = axis_note
        self._page("Energy / response", curves, axis_note)

        comparison_canvas = pg.GraphicsLayoutWidget()
        self.diff, _ = make_image_cell(comparison_canvas, 0, 0, "Max |ΔRGB| (0–1)")
        self.support, _ = make_image_cell(comparison_canvas, 0, 1, "Effective write support")
        self.comparison_note = self._note("")
        self._page("Effect comparison", comparison_canvas, self.comparison_note)
        self.clear()

    @staticmethod
    def _note(text: str) -> QLabel:
        label = QLabel(text)
        label.setWordWrap(True)
        label.setProperty("role", "secondary")
        return label

    def _page(self, title, canvas, explanation):
        page = QWidget()
        column = QVBoxLayout(page)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(canvas, 1)
        column.addWidget(explanation)
        self.addTab(page, title)

    def clear(self) -> None:
        for item in (self.phase_a, self.phase_b, self.residual, self.diff, self.support):
            item.clear()
        for curve in (self.energy_a, self.energy_b, self.actual, self.ideal):
            curve.clear()
        self.phase_note.setText("Phase is in radians. Bins with negligible magnitude are hidden.")
        self.energy_note.clear()
        self.comparison_note.setText(
            "Transfer a Still Studio pair to compare the accepted effects."
        )

    def show_result(self, outcome: LabResult) -> None:
        self.clear()
        a, b = outcome.detail.phase
        for item, phase in ((self.phase_a, a), (self.phase_b, b)):
            item.setImage(phase, levels=(-math.pi, math.pi), autoLevels=False)
            item.setRect(frequency_rect(phase.shape))
        self.phase_note.setText(
            "Phase reports angle in radians. NaN bins have negligible magnitude. "
            "The signed residual display is centered at zero."
        )
        if outcome.residual_luma is not None:
            peak = outcome.residual_display_peak
            self.residual.setImage(outcome.residual_luma, levels=(-peak, peak), autoLevels=False)
            self.phase_note.setText(self.phase_note.text() + f" Display range ±{peak:.4f}.")
        edges = outcome.detail.radial_edges
        radius = (edges[:-1] + edges[1:]) * 0.5
        self.energy_a.setData(radius, outcome.detail.radial_energy[0])
        self.energy_b.setData(radius, outcome.detail.radial_energy[1])
        dc_a, dc_b = outcome.detail.dc_energy
        ea, eb = outcome.detail.parseval_error
        status = (
            f"DC energy {dc_a:.5g} → {dc_b:.5g}  ·  Parseval absolute error {ea:.2g} / {eb:.2g}."
        )
        if outcome.response:
            f = outcome.response
            self.actual.setData(f.cycles_per_pixel, f.actual)
            self.ideal.setData(f.cycles_per_pixel, f.ideal)
            status += " Curves describe the kernel at fy=0."
            status += " Reflected edges and clipping affect the image."
        else:
            status += " A response curve is available in a filter experiment."
        self.energy_note.setText(status)
        if outcome.comparison and outcome.snapshot and outcome.quality:
            self.diff.setImage(outcome.comparison.absolute_rgb_difference, levels=(0, 1))
            self.support.setImage(
                outcome.snapshot.rendered.effective_support.astype("uint8"), levels=(0, 1)
            )
            q = outcome.quality
            d = outcome.comparison
            anchors = outcome.snapshot.rendered.output_eyes
            provenance = outcome.snapshot.geometry
            provider = provenance.provider_name if provenance else "unavailable"

            def value(item) -> str:
                if item.status == "positive_infinity":
                    return "∞"
                return (
                    f"{item.value:.6g}" if item.value is not None else item.status.replace("_", " ")
                )

            status = (
                f"Changed >0.03: {q.changed_pixel_ratio.value:.2%} "
                f"({q.changed_pixel_count:,}/{q.changed_pixel_ratio.sample_count:,})"
                f"  ·  Exact {q.exact_changed_pixel_count:,}  ·  MSE {value(q.mse)}"
                f"  ·  PSNR {value(q.psnr)} dB\n"
                f"Face SSIM {value(q.face_ssim)}  ·  Face Pearson {value(q.face_correlation)}"
                f"  ·  Source geometry {provider}\n"
                f"Linear-light ΔY mean {d.mean_luminance_shift:+.3g}, "
                f"RMS {d.rms_luminance_shift:.3g}  ·  Chroma RMS {d.rms_chrominance_shift:.3g}"
                f"  ·  Max ΔRGB outside support {d.outside_support_max:.3g}"
            )
            if anchors:
                left, right = [f"({x:.1f}, {y:.1f})" for x, y in (anchors.left, anchors.right)]
                status += f"\nTransported output eye centers {left} / {right} (working pixels)."
            self.comparison_note.setText(status)
            self.comparison_note.setToolTip(
                "FR15 compares the same working coordinates. Shape edits use a compact inverse map "
                "with one RGB gather, so intended displacement can lower spatial similarity."
            )
