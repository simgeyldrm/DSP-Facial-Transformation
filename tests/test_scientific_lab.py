"""Independent numerical checks and revision-safe offscreen laboratory integration."""

from __future__ import annotations

import io
import json
from threading import Event
from zipfile import ZipFile

import numpy as np
import pytest
from scipy.fft import fftfreq, fftshift

from dsp_facial_studio.app import VerticalSliceEngine
from dsp_facial_studio.core.spectral import compute_fft2, reconstruct_ifft2
from dsp_facial_studio.effects.composition import EffectRecipe
from dsp_facial_studio.effects.expressions import GeometricEffect, GeometryParams
from dsp_facial_studio.effects.metrics import measurement_payload
from dsp_facial_studio.scientific_lab import (
    compare_snapshot,
    evaluate_filter,
    export_lab,
    filter_diagnostics,
    filter_response,
)
from dsp_facial_studio.still_session import StillImageSession
from test_studio_workspace import SAMPLE, load, pixels, wait_for
from test_studio_workspace import make_window as make_window


def rgb(signal):
    return np.repeat(np.asarray(signal, dtype=np.float32)[..., None], 3, axis=2)


def experiment(image, mode="gaussian", sigma=2, gain=1, clip=True):
    return filter_diagnostics(
        evaluate_filter(
            image,
            compute_fft2(image),
            mode=mode,
            sigma=sigma,
            boost_gain=gain,
            cutoff_ratio=0.15,
            clip_boost=clip,
        ),
        "file",
        "Synthetic fixture",
    )


def test_known_frequency_radial_energy_phase_and_parseval():
    h, w, tone = 48, 80, 9
    signal = np.broadcast_to(0.5 + 0.2 * np.cos(2 * np.pi * tone * np.arange(w) / w), (h, w))
    analysis = experiment(rgb(signal), sigma=0)
    a, b = analysis.fft
    expected = np.array([(h // 2, w // 2 - tone), (h // 2, w // 2 + tone)])
    strongest_ac = np.abs(a).copy()
    strongest_ac[h // 2, w // 2] = 0
    found = np.argwhere(strongest_ac > strongest_ac.max() * 0.99)
    np.testing.assert_array_equal(found, expected)
    axis = fftshift(fftfreq(w))
    assert axis[w // 2 + tone] == pytest.approx(9 / 80)
    restored, imag = reconstruct_ifft2(a)
    assert imag < 1e-12
    np.testing.assert_allclose(restored, signal, atol=2e-7)
    assert analysis.detail.dc_energy[0] == pytest.approx(0.25, abs=2e-8)
    assert analysis.detail.radial_energy[0].sum() == pytest.approx(0.02, abs=2e-8)
    assert analysis.energy.original_hf_ratio == pytest.approx(0.02 / 0.27, abs=1e-7)
    assert max(analysis.detail.parseval_error) < 1e-14
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(*analysis.magnitude)


def test_ac_is_absent_on_constant_and_all_zero_frames():
    result = experiment(rgb(np.full((24, 32), 0.5)), "high_pass")
    assert result.detail.dc_energy == (0.25, 0)
    assert result.detail.radial_energy[0].sum() == 0
    assert result.detail.undefined_phase_bins == (24 * 32 - 1, 24 * 32)
    assert np.isnan(result.detail.phase[1]).all()
    assert np.isnan(result.energy.hf_energy_retention)
    assert result.magnitude[0][12, 16] == 1.0
    assert not np.any(result.magnitude[1])


@pytest.mark.parametrize("mode", ["gaussian", "high_pass", "high_boost"])
def test_actual_discrete_response_matches_spatial_impulse(mode):
    n = 65
    impulse = np.zeros((n, n, 3), np.float32)
    impulse[n // 2, n // 2] = 1.0
    outcome = experiment(impulse, mode, sigma=1.35, gain=1.25, clip=False)
    x = np.arange(n) - n // 2
    response = outcome.response
    positions = [0, 35, 117, 256]
    for i in positions:
        f = response.cycles_per_pixel[i]
        measured = np.sum(outcome.processed[..., 0] * np.exp(-2j * np.pi * f * x)[None])
        assert measured.real == pytest.approx(response.actual[i], abs=8e-8)
        assert abs(measured.imag) < 1e-13
    assert response.actual[0] == pytest.approx(0 if mode == "high_pass" else 1)
    reference = filter_response(mode, 0, 1.25)
    np.testing.assert_array_equal(reference.actual, 0 if mode == "high_pass" else 1)


def test_shared_scale_signed_residual_and_explicit_boost_clipping():
    image = rgb(np.tile(np.arange(32) % 2, (24, 1)))
    reference = image.copy()
    hp = experiment(image, "high_pass")
    assert hp.processed.min() < 0 < hp.processed.max()
    np.testing.assert_array_equal(hp.processed, hp.residual)
    assert hp.residual_luma.min() < 0 < hp.residual_luma.max()
    assert max(hp.detail.parseval_error) < 1e-14
    clipped, unbounded = (
        experiment(image, "high_boost"),
        experiment(image, "high_boost", clip=False),
    )
    assert unbounded.processed.min() < 0 < 1 < unbounded.processed.max()
    np.testing.assert_array_equal(clipped.processed, np.clip(unbounded.processed, 0, 1))
    assert clipped.filtering.clipped_components == image.size
    assert not unbounded.filtering.clipped_components
    assert not np.array_equal(clipped.fft[1], unbounded.fft[1])
    blurred = experiment(image)
    assert blurred.magnitude[0].max() == 1.0
    np.testing.assert_allclose(
        blurred.magnitude[1],
        np.log1p(np.abs(blurred.fft[1])) / blurred.shared_log_max,
        atol=5e-8,
    )
    np.testing.assert_array_equal(image, reference)


def read_bundle(path):
    def reject(token):
        raise AssertionError(f"Non-JSON numeric token {token}")

    with ZipFile(path) as bundle:
        report = json.loads(bundle.read("analysis.json"), parse_constant=reject)
        with np.load(io.BytesIO(bundle.read("rasters.npz")), allow_pickle=False) as data:
            arrays = {key: data[key] for key in data.files}
    return report, arrays


def test_export_lossless_signed_and_complex_and_undefined(tmp_path):
    result = experiment(rgb(np.full((24, 32), 0.5)), "high_pass")
    where = tmp_path / "experiment.zip"
    export_lab(where, result)
    report, arrays = read_bundle(where)
    assert report["energy"]["hf_energy_retention"] == {"value": None, "status": "undefined"}
    assert report["representation"]["frequency"].startswith("cycles per working pixel")
    assert report["filter"]["boundary"].startswith("reflect")
    np.testing.assert_array_equal(arrays["processed_fft"], result.fft[1])
    np.testing.assert_array_equal(arrays["signed_residual"], result.residual)
    assert np.iscomplexobj(arrays["original_fft"])
    with pytest.raises(FileExistsError):
        export_lab(where, result)
    cancelled = tmp_path / "cancelled.zip"
    with pytest.raises(ValueError, match="revision changed"):
        export_lab(cancelled, result, cancelled=lambda: True)
    assert not cancelled.exists()


def test_snapshot_is_detached_and_fr15_matches_existing_metric_entry(tmp_path):
    image = rgb(np.arange(82 * 65).reshape(82, 65) % 255 / 255)
    with StillImageSession() as session:
        session.load_rgb(image)
        session.configure_provider("manual", manual_box=(4, 5, 53, 65))
        session.prepare_geometry()
        recipe = EffectRecipe(geometry=(GeometryParams(GeometricEffect.FACE_SLIM, 0.55),))
        render = session.render(recipe)
        expected = session.measure_render(render.image)
        snapshot = session.scientific_snapshot(render, source_id=4, revision=9, name="Test")
        session.load_rgb(np.zeros_like(image))
    assert snapshot.key == (4, 9) and not snapshot.original.flags.writeable
    for array in (
        snapshot.original,
        snapshot.rendered.image,
        snapshot.rendered.effective_support,
        snapshot.rendered.changed_pixels,
    ):
        with pytest.raises(ValueError):
            array.setflags(write=True)
    np.testing.assert_array_equal(snapshot.original, image)
    analysis = compare_snapshot(snapshot)
    assert measurement_payload(analysis.quality) == measurement_payload(expected)
    assert np.count_nonzero(analysis.comparison.absolute_rgb_difference) == np.count_nonzero(
        render.changed_pixels
    )
    assert analysis.comparison.outside_support_max == 0
    path = tmp_path / "pair.zip"
    export_lab(path, analysis)
    report, arrays = read_bundle(path)
    assert report["still_provenance"]["geometry"]["provider"] == "manual"
    assert report["still_provenance"]["render_revision"] == 9
    np.testing.assert_array_equal(arrays["processed"], render.image)


def use(window, mode):
    control = window.lab_source
    control.setCurrentIndex(control.findData(mode))
    window.lab_use_btn.click()


def test_lab_transfer_sources_are_exact_and_still_edit_only_marks_stale(make_window, tmp_path):
    window = make_window(lazy=True)
    studio = window.still
    load(studio, SAMPLE)
    studio.controls.lipstick.enabled.setChecked(True)
    wait_for(lambda: studio.export_ready)
    render = studio.latest
    window.tabs.setCurrentWidget(window._dsp_tab)
    use(window, "original")
    wait_for(lambda: window.lab_result is not None and window.lab_result.mode == "original")
    a = window.lab_result.original.copy()
    np.testing.assert_array_equal(np.rint(a * 255), pixels(render.original))
    use(window, "processed")
    wait_for(lambda: window.lab_result is not None and window.lab_result.mode == "processed")
    np.testing.assert_array_equal(
        np.rint(window.lab_result.original * 255), pixels(render.processed)
    )
    use(window, "pair")
    wait_for(lambda: window.lab_result is not None and window.lab_result.mode == "pair")
    pair = window.lab_result
    assert pair.snapshot.key == studio.source_revision
    assert pair.snapshot.masks is not None and pair.snapshot.geometry is not None
    np.testing.assert_array_equal(pair.original, a)
    assert window.export_scientific_evidence(tmp_path / "accepted.zip")
    wait_for(lambda: window.lab_export_btn.isEnabled())
    manifest, arrays = read_bundle(tmp_path / "accepted.zip")
    np.testing.assert_array_equal(arrays["processed"], pair.processed)
    assert manifest["still_provenance"]["render_revision"] == render.request.revision
    window.lab_inspect_btn.click()
    wait_for(lambda: window._last_inspection is not None)
    inspection = window._last_inspection
    np.testing.assert_array_equal(inspection.original, pair.original)
    assert not np.array_equal(inspection.original, pair.processed)
    assert inspection.masks is pair.snapshot.masks and inspection.detection_ms == 0
    assert len(inspection.legacy.points) == 10
    studio.controls.lipstick.amount.slider.setValue(46)
    wait_for(lambda: studio.export_ready)
    assert window.lab_result is pair and "Earlier revision" in window.lab_provenance.text()
    assert "Earlier revision" in window.insp_source_label.text()
    assert not window.export_scientific_evidence(tmp_path / "stale.zip")
    window.tabs.setCurrentWidget(window._dsp_tab)
    use(window, "pair")
    wait_for(
        lambda: (
            window.lab_result is not None and window.lab_result.snapshot.key != pair.snapshot.key
        )
    )
    assert window.lab_result.snapshot.key == studio.source_revision
    assert studio.recipe.lipstick.intensity == 0.46


def test_identity_transfer_keeps_missing_geometry_and_strict_infinity(make_window):
    window = make_window(lazy=True)
    load(window.still)
    window.tabs.setCurrentWidget(window._dsp_tab)
    use(window, "pair")
    wait_for(lambda: window.lab_result is not None and window.lab_result.mode == "pair")
    result = window.lab_result
    assert result.snapshot.geometry is None
    assert result.quality.face_ssim.status == "missing_geometry"
    assert result.quality.psnr.status == "positive_infinity"
    assert "missing geometry" in window.lab_plots.comparison_note.text()
    window.lab_inspect_btn.click()
    wait_for(lambda: window._last_inspection is not None)
    assert "unavailable" in window.insp_status_label.text()
    assert window._last_inspection.masks is None


def test_transfer_queued_before_edit_is_rejected_without_stale_export(
    make_window, monkeypatch, tmp_path
):
    old = StillImageSession.scientific_snapshot
    entered, release = Event(), Event()

    def gated(session, *args, **kwargs):
        entered.set()
        assert release.wait(8)
        return old(session, *args, **kwargs)

    window = make_window(lazy=True)
    studio = window.still
    load(studio)
    window.tabs.setCurrentWidget(window._dsp_tab)
    monkeypatch.setattr(StillImageSession, "scientific_snapshot", gated)
    try:
        use(window, "pair")
        wait_for(entered.is_set)
        assert not studio.calculate_metrics()
        assert not studio.request_scientific_snapshot()
        studio.controls.lipstick.enabled.setChecked(True)
        assert not window.export_scientific_evidence(tmp_path / "not-current.zip")
    finally:
        release.set()
    wait_for(lambda: studio.export_ready)
    assert studio.stale_results > 0
    assert window.lab_result is None
    use(window, "pair")
    wait_for(lambda: window.lab_result is not None)
    assert window.lab_result.snapshot.key == studio.source_revision


def test_comparison_worker_error_and_close_with_active_analysis(make_window, monkeypatch):
    from dsp_facial_studio import app

    calculate = app.compare_snapshot
    entered, release = Event(), Event()

    def fail(_):
        raise ValueError("synthetic laboratory worker error")

    def blocked(snapshot):
        entered.set()
        assert release.wait(8)
        return calculate(snapshot)

    window = make_window(lazy=True)
    load(window.still)
    window.tabs.setCurrentWidget(window._dsp_tab)
    monkeypatch.setattr(app, "compare_snapshot", fail)
    use(window, "pair")
    wait_for(lambda: "synthetic laboratory worker error" in window.metrics_label.toolTip())
    assert window.lab_result is None
    assert window.still.export_ready
    monkeypatch.setattr(app, "compare_snapshot", blocked)
    try:
        use(window, "pair")
        wait_for(entered.is_set)
        window.close()
        assert window.isVisible()
    finally:
        release.set()
    wait_for(lambda: not window.isVisible())


def test_original_cli_default_clipping_unchanged():
    engine = VerticalSliceEngine(SAMPLE, max_dimension=160)
    clipped = engine.process(mode="high_boost")
    raw = engine.process(mode="high_boost", clip_boost=False)
    np.testing.assert_array_equal(clipped.processed, np.clip(raw.processed, 0, 1))
