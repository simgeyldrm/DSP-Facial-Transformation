"""Deterministic tests for the Phase 1 vertical slice engine and offscreen Qt UI."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from dsp_facial_studio.app import VerticalSliceEngine, create_main_window, main

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PATH = REPO_ROOT / "sample.png"


def test_vertical_slice_engine_on_sample() -> None:
    engine = VerticalSliceEngine(SAMPLE_PATH, max_dimension=800)
    orig_snapshot = engine.original_image.copy()

    res0 = engine.process(sigma=0.0, mode="gaussian")
    assert np.array_equal(res0.processed, orig_snapshot)
    assert np.isclose(res0.energy_report.total_energy_retention, 1.0, atol=1e-6)
    assert np.isclose(res0.energy_report.hf_energy_retention, 1.0, atol=1e-6)

    res_blur = engine.process(sigma=4.0, mode="gaussian")
    assert res_blur.processed.shape == orig_snapshot.shape
    assert res_blur.energy_report.hf_energy_retention < 0.5
    assert res_blur.energy_report.hf_attenuation_db < -3.0
    # Original buffer must remain untouched (non-destructive)
    assert np.array_equal(engine.original_image, orig_snapshot)

    res_hp = engine.process(sigma=2.0, mode="high_pass")
    assert res_hp.display_processed.min() >= 0.0
    assert res_hp.display_processed.max() <= 1.0

    res_hb = engine.process(sigma=2.0, mode="high_boost", boost_gain=1.5)
    assert res_hb.energy_report.hf_energy_retention > 1.0


def test_cli_headless_mode() -> None:
    exit_code = main(["--headless", "--sigma", "3.0", "--mode", "gaussian"])
    assert exit_code == 0


def test_pyside6_vertical_slice_offscreen(
    monkeypatch: pytest.MonkeyPatch, own_studio_window
) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QEventLoop, QTimer
    from PySide6.QtWidgets import QApplication

    def wait_for(predicate) -> None:
        if predicate():
            return
        loop = QEventLoop()
        poll = QTimer(interval=5)
        timeout = QTimer(singleShot=True, interval=8_000)
        poll.timeout.connect(lambda: loop.quit() if predicate() else None)
        timeout.timeout.connect(loop.quit)
        poll.start()
        timeout.start()
        loop.exec()
        assert predicate(), "Timed out waiting for the DSP Laboratory"

    app = QApplication.instance() or QApplication([])
    engine = VerticalSliceEngine(SAMPLE_PATH, max_dimension=400)
    window = own_studio_window(create_main_window(engine))
    assert "DSP Facial Studio" in window.windowTitle()

    window.show()
    try:
        window.tabs.setCurrentIndex(2)
        window.sigma_slider.setValue(16)  # sigma = 4.00
        wait_for(lambda: "Sigma=4.00" in window.metrics_label.text())
        window.mode_combo.setCurrentIndex(2)  # high_boost
        wait_for(lambda: "Mode: high_boost" in window.metrics_label.text())
    finally:
        window.close()
        wait_for(lambda: not window.isVisible())
    app.processEvents()
    assert os.environ.get("QT_QPA_PLATFORM") == "offscreen"
