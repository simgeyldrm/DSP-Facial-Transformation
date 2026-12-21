"""Deterministic tests for GeometryInspectorEngine and PySide6 Inspector tab."""

from __future__ import annotations

from pathlib import Path
from threading import Event
from unittest.mock import Mock

import numpy as np
import pytest

from dsp_facial_studio.app import VerticalSliceEngine, create_main_window
from dsp_facial_studio.vision import inspector as inspector_module
from dsp_facial_studio.vision.classical import ManualGeometryProvider
from dsp_facial_studio.vision.contracts import CANONICAL_MASK_NAMES, FaceGeometry, SegmentationMasks
from dsp_facial_studio.vision.inspector import (
    MASK_COLORS_RGB,
    GeometryInspectorEngine,
    render_inspection_overlay,
)
from dsp_facial_studio.vision.model_registry import ModelIntegrityError
from dsp_facial_studio.vision.onnx_provider import OptionalProviderUnavailableError

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PATH = REPO_ROOT / "sample.png"


@pytest.mark.parametrize("opacity", [-0.2, 0.0, 0.19, 0.55, 1.0, 1.2])
@pytest.mark.parametrize("selection", ["combined", "hair", "face_oval", "none"])
def test_cropped_compositor_matches_full_frame_reference(selection: str, opacity: float) -> None:
    shape = (49, 73)
    rng = np.random.default_rng(17)
    image = rng.random((*shape, 3), dtype=np.float32)
    original = image.copy()
    layers = {name: np.zeros(shape, dtype=np.float32) for name in CANONICAL_MASK_NAMES}
    layers["hair"][:, :] = rng.random(shape, dtype=np.float32)
    layers["skin"][0:25, 10:55] = 0.75
    layers["eyelids"][10:21, 10:50] = rng.random((11, 40), dtype=np.float32)
    layers["outer_lips"][12:16, 50:] = 0.25
    layers["inner_mouth_exclusion"][12, 60] = 0.81
    layers["face_oval"][15:48, 0:50] = 0.7
    masks = SegmentationMasks(shape, **layers)
    order = (
        "hair",
        "skin",
        "cheeks",
        "eyelids",
        "eyebrows",
        "eyes",
        "outer_lips",
        "inner_mouth_exclusion",
    )
    names = order if selection == "combined" else (selection,)
    expected = image.copy()
    for name in names:
        if name != "none":
            alpha = (layers[name] * float(np.clip(opacity, 0, 1)))[:, :, None]
            color = np.array(MASK_COLORS_RGB[name], dtype=np.float32)
            expected = expected * (1.0 - alpha) + color * alpha
    expected = np.clip(expected * 255.0, 0.0, 255.0).astype(np.uint8).astype(np.float32)
    expected /= np.float32(255.0)
    actual = render_inspection_overlay(
        image, None, masks, mask_selection=selection, mask_opacity=opacity
    )
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(image, original)


def test_inspector_engine_headless_providers() -> None:
    engine = GeometryInspectorEngine(SAMPLE_PATH, max_dimension=800)
    try:
        res_haar = engine.inspect(provider="classical_haar", mask_selection="combined")
        assert not res_haar.missing_face
        assert res_haar.geometry is not None
        assert res_haar.masks is not None
        assert res_haar.overlay_view.shape == res_haar.original.shape
        assert res_haar.overlay_view.dtype == np.float32

        res_manual = engine.inspect(
            provider="manual",
            manual_box=(200.0, 160.0, 350.0, 360.0),
            mask_selection="hair",
            mask_opacity=0.8,
        )
        assert not res_manual.missing_face
        assert res_manual.provider_name == "manual"
    finally:
        engine.close()


def test_inspector_missing_face_on_blank_image(tmp_path: Path) -> None:
    import cv2

    blank_path = tmp_path / "blank.png"
    cv2.imwrite(str(blank_path), np.full((200, 200, 3), 128, dtype=np.uint8))

    engine = GeometryInspectorEngine(blank_path, max_dimension=800)
    try:
        res = engine.inspect(provider="classical_haar")
        assert res.missing_face is True
        assert res.geometry is None
        assert res.masks is None
    finally:
        engine.close()


@pytest.mark.parametrize(
    "error",
    [
        OptionalProviderUnavailableError("runtime missing"),
        OptionalProviderUnavailableError("cached weights missing"),
        ModelIntegrityError("checksum mismatch"),
        OptionalProviderUnavailableError("incompatible tensor contract"),
        PermissionError("cannot read weights"),
    ],
)
def test_onnx_is_lazy_and_failed_initialization_preserves_fallbacks(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    constructor = Mock(side_effect=error)
    monkeypatch.setattr(inspector_module, "OnnxFaceLandmarkerProvider", constructor)
    engine = GeometryInspectorEngine(SAMPLE_PATH, max_dimension=400, enable_onnx=True)
    try:
        assert "onnx_landmarker" in engine.available_providers
        assert engine.inspect().geometry is not None
        constructor.assert_not_called()

        result = engine.inspect(provider="onnx_landmarker")
        assert result.provider_name == "classical_haar"
        assert result.geometry is not None
        assert result.provider_warning and str(error) in result.provider_warning
        assert (
            engine.inspect(provider="onnx_landmarker").provider_warning == result.provider_warning
        )
        constructor.assert_called_once_with(allow_download=False)

        manual = engine.inspect(provider="manual", manual_box=(100.0, 80.0, 180.0, 180.0))
        assert manual.geometry is not None
        assert manual.provider_warning is None
    finally:
        engine.close()


def test_onnx_session_is_reused_and_released_after_inference_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = Mock()
    provider.detect.side_effect = [None, OptionalProviderUnavailableError("inference failed")]
    constructor = Mock(return_value=provider)
    monkeypatch.setattr(inspector_module, "OnnxFaceLandmarkerProvider", constructor)
    engine = GeometryInspectorEngine(SAMPLE_PATH, max_dimension=400, enable_onnx=True)
    try:
        assert engine.inspect(provider="onnx_landmarker").missing_face
        fallback = engine.inspect(provider="onnx_landmarker")
        assert fallback.provider_name == "classical_haar"
        assert fallback.geometry is not None
        assert fallback.provider_warning and "inference failed" in fallback.provider_warning
        constructor.assert_called_once_with(allow_download=False)
    finally:
        engine.close()
    provider.close.assert_called_once()


def _wait_for_qt(predicate) -> None:
    from PySide6.QtCore import QEventLoop, QTimer

    if predicate():
        return
    loop = QEventLoop()
    poll = QTimer(interval=5)
    limit = QTimer(singleShot=True, interval=10000)
    poll.timeout.connect(lambda: loop.quit() if predicate() else None)
    limit.timeout.connect(loop.quit)
    poll.start()
    limit.start()
    loop.exec()
    assert predicate(), "Timed out waiting for the Inspector"


def test_pyside6_inspector_tab_offscreen(
    monkeypatch: pytest.MonkeyPatch, own_studio_window
) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    dsp_engine = VerticalSliceEngine(SAMPLE_PATH, max_dimension=400)
    insp_engine = GeometryInspectorEngine(SAMPLE_PATH, max_dimension=400)
    window = own_studio_window(create_main_window(dsp_engine, insp_engine))

    assert window.tabs.count() == 4
    assert window.tabs.tabText(2) == "DSP Laboratory"
    assert window.tabs.tabText(3) == "Geometry and Segmentation Inspector"

    # First selection starts the background inspector.
    assert not window._inspection_running and window._last_inspection is None
    window.tabs.setCurrentIndex(3)
    _wait_for_qt(lambda: not window._inspection_running)
    assert window._last_inspection is not None
    assert not window._last_inspection.missing_face

    # Presentation controls reuse the same inspection and mask objects.
    previous = window._last_inspection
    detect = Mock(wraps=insp_engine._detect)
    segment = Mock(wraps=insp_engine._segmenter.segment)
    monkeypatch.setattr(insp_engine, "_detect", detect)
    monkeypatch.setattr(insp_engine._segmenter, "segment", segment)
    window.mask_combo.setCurrentIndex(window.mask_combo.findData("skin"))
    window.opacity_slider.setValue(80)
    app.processEvents()
    assert window._last_inspection is previous
    detect.assert_not_called()
    segment.assert_not_called()
    expected = render_inspection_overlay(
        previous.original,
        previous.geometry,
        previous.masks,
        mask_selection="skin",
        mask_opacity=0.8,
    )
    np.testing.assert_array_equal(window.insp_out_item.image, expected)
    assert "Opacity: 80%" in window.opacity_label.text()

    # Exercise manual box override
    window.manual_box_edit.setText("100,80,180,180")
    window.apply_box_btn.click()
    _wait_for_qt(lambda: not window._inspection_running)
    assert window._last_inspection is not None

    window.close()
    _wait_for_qt(lambda: not window._inspection_running)


@pytest.mark.parametrize("close_during_inference", [False, True])
def test_inspector_coalesces_reloads_and_closes_after_active_inference(
    monkeypatch: pytest.MonkeyPatch, close_during_inference: bool, own_studio_window
) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QFileDialog

    app = QApplication.instance() or QApplication([])
    entered, release = Event(), Event()
    old_snapshot = []
    reference_box = ManualGeometryProvider(default_box=(100.0, 80.0, 180.0, 180.0))

    def slow_detection(image: np.ndarray, **_kwargs: object) -> FaceGeometry | None:
        old_snapshot.append(image)
        entered.set()
        assert release.wait(10), "test did not release inference"
        return reference_box.detect(image)

    optional = Mock()
    optional.detect.side_effect = slow_detection
    monkeypatch.setattr(inspector_module, "OnnxFaceLandmarkerProvider", Mock(return_value=optional))
    engine = GeometryInspectorEngine(SAMPLE_PATH, max_dimension=400, enable_onnx=True)
    window = own_studio_window(
        create_main_window(VerticalSliceEngine(SAMPLE_PATH, max_dimension=400), engine)
    )
    window.show()
    original = engine.original_image
    assert not original.flags.writeable
    with pytest.raises(ValueError):
        original.setflags(write=True)

    def drain_worker() -> None:
        _wait_for_qt(lambda: not window._inspection_running)

    try:
        window.tabs.setCurrentIndex(3)
        drain_worker()
        display_result = Mock(wraps=window._display_inspection)
        monkeypatch.setattr(window, "_display_inspection", display_result)
        manual_detect = Mock(wraps=engine._providers["manual"].detect)
        monkeypatch.setattr(engine._providers["manual"], "detect", manual_detect)
        segment = Mock(wraps=engine._segmenter.segment)
        monkeypatch.setattr(engine._segmenter, "segment", segment)

        window.provider_combo.setCurrentIndex(window.provider_combo.findData("onnx_landmarker"))
        assert entered.wait(10)
        replacements = {
            "first.png": np.zeros((160, 140, 3), dtype=np.float32),
            "last.png": np.full((180, 200, 3), 0.4, dtype=np.float32),
        }
        monkeypatch.setattr(
            inspector_module, "load_image", lambda path, **_kwargs: replacements[path.name]
        )
        selected_paths = iter(replacements)
        monkeypatch.setattr(
            QFileDialog, "getOpenFileName", lambda *_args: (next(selected_paths), "")
        )
        window._on_insp_load_clicked()
        window.provider_combo.setCurrentIndex(window.provider_combo.findData("classical_haar"))
        window._on_insp_load_clicked()
        window.manual_box_edit.setText("30,25,100,110")
        window.provider_combo.setCurrentIndex(window.provider_combo.findData("manual"))
        assert np.array_equal(old_snapshot[0], original)
        assert window._last_inspection is None

        if close_during_inference:
            assert not window.close()
            assert window.isVisible()
            optional.close.assert_not_called()
            assert "Finishing" in window.insp_status_label.text()
        release.set()
        drain_worker()
        if close_during_inference:
            optional.close.assert_called_once()
            assert not window.isVisible()
            assert window._last_inspection is None
            display_result.assert_not_called()
            manual_detect.assert_not_called()
        else:
            drain_worker()
            display_result.assert_called_once()
            manual_detect.assert_called_once()
            assert optional.detect.call_count == 1
            assert window._last_inspection.provider_name == "manual"
            assert window._last_inspection.original.shape == (180, 200, 3)
            replacements["last.png"].fill(0.0)
            assert np.all(window._last_inspection.original == np.float32(0.4))
            assert window._last_inspection.geometry.image_shape == (180, 200)
        segment_inputs = [
            (call.args[0].shape[:2], call.args[1].image_shape) for call in segment.call_args_list
        ]
        expected_inputs = [(original.shape[:2], original.shape[:2])]
        if not close_during_inference:
            expected_inputs.append(((180, 200), (180, 200)))
        assert segment_inputs == expected_inputs
    finally:
        release.set()
        drain_worker()
        window.close()
        drain_worker()
        app.processEvents()
