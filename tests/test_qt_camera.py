"""Real Qt buffer and affinity checks with camera-free capture doubles."""

from threading import Event, Thread

import cv2
import numpy as np
import pytest
from PySide6 import QtMultimedia
from PySide6.QtCore import QCoreApplication, QEvent, QRect, QSize, QThread
from PySide6.QtGui import QImage
from PySide6.QtMultimedia import QVideoFrame, QVideoFrameFormat
from PySide6.QtWidgets import QApplication
from scripts.named_camera_fixture import SyntheticMedia
from shiboken6 import isValid

from dsp_facial_studio.app import create_main_window
from dsp_facial_studio.camera import CameraError, CameraSettings
from dsp_facial_studio.camera_devices import CameraDevice, CameraDeviceCatalogue
from dsp_facial_studio.live_session import LiveSession
from dsp_facial_studio.live_workspace import CameraLifecycle
from dsp_facial_studio.qt_camera import QtCameraSource
from dsp_facial_studio.qt_camera_frames import Pixel, convert_frame
from test_live_session import ControlledSource, bgr, manual_analyzer
from test_studio_workspace import wait_for


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")

    def forbidden(*args, **kwargs):
        raise AssertionError("Physical camera activity is forbidden.")

    monkeypatch.setattr(QtMultimedia, "QCamera", forbidden)
    monkeypatch.setattr(QtMultimedia, "QMediaDevices", forbidden)
    monkeypatch.setattr(cv2, "VideoCapture", forbidden)
    return QApplication.instance() or QApplication([])


def qt_image(rgb):
    height, width, _ = rgb.shape
    return QVideoFrame(QImage(rgb, width, height, width * 3, QImage.Format.Format_RGB888).copy())


def write_planes(frame, values):
    assert frame.map(QVideoFrame.MapMode.WriteOnly)
    try:
        for plane, contents in enumerate(values):
            data = np.frombuffer(frame.bits(plane), dtype=np.uint8)
            data[:] = 19
            stride = frame.bytesPerLine(plane)
            for row, pixels in enumerate(np.atleast_2d(contents)):
                data[row * stride : row * stride + len(pixels)] = pixels
    finally:
        frame.unmap()


@pytest.mark.parametrize(
    "pixel",
    [
        Pixel.Format_RGBA8888,
        Pixel.Format_BGRA8888,
        Pixel.Format_BGRA8888_Premultiplied,
        Pixel.Format_BGRX8888,
        Pixel.Format_RGBX8888,
    ],
)
def test_packed_qt_conversion_padding_alpha_and_owned_pixels(pixel):
    frame = QVideoFrame(QVideoFrameFormat(QSize(3, 4), pixel))
    assert frame.map(QVideoFrame.MapMode.WriteOnly)
    try:
        assert frame.bytesPerLine(0) > 12
        fmt = QVideoFrameFormat.imageFormatFromPixelFormat(pixel)
        image = QImage(3, 4, fmt)
        from PySide6.QtGui import QColor

        image.fill(QColor(200, 100, 50, 128))
        raw = np.frombuffer(frame.bits(0), dtype=np.uint8)
        expected = np.frombuffer(image.constBits(), dtype=np.uint8).reshape(4, image.bytesPerLine())
        for row in range(4):
            stride = frame.bytesPerLine(0)
            raw[row * stride : row * stride + 12] = expected[row, :12]
    finally:
        frame.unmap()
    result = convert_frame(frame, 42)
    assert not frame.isMapped() and result.captured_ns == 42 and result.source_shape == (4, 3)
    assert not result.rgb.flags.writeable and result.rgb.flags.c_contiguous
    write_planes(frame, [np.zeros((4, 12), np.uint8)])
    expected_rgb = np.broadcast_to([200, 100, 50], (4, 3, 3))
    np.testing.assert_allclose(result.rgb, expected_rgb, atol=1)


@pytest.mark.parametrize(
    "pixel",
    [
        Pixel.Format_NV12,
        Pixel.Format_NV21,
        Pixel.Format_YUYV,
        Pixel.Format_UYVY,
        Pixel.Format_YUV420P,
        Pixel.Format_YV12,
    ],
)
def test_qt_yuv_planes_decode_channel_order_and_limited_range(pixel):
    frame = QVideoFrame(QVideoFrameFormat(QSize(4, 4), pixel))
    if pixel in (Pixel.Format_YUYV, Pixel.Format_UYVY):
        pair = [81, 90, 81, 240] if pixel == Pixel.Format_YUYV else [90, 81, 240, 81]
        planes = [np.tile(pair * 2, (4, 1))]
    elif pixel in (Pixel.Format_NV12, Pixel.Format_NV21):
        uv = [90, 240] if pixel == Pixel.Format_NV12 else [240, 90]
        planes = [np.full((4, 4), 81), np.tile(uv * 2, (2, 1))]
    else:
        u, v = (90, 240) if pixel == Pixel.Format_YUV420P else (240, 90)
        planes = [np.full((4, 4), 81), np.full((2, 2), u), np.full((2, 2), v)]
    write_planes(frame, planes)
    result = convert_frame(frame, 1)
    np.testing.assert_allclose(result.rgb, np.broadcast_to([254, 0, 0], (4, 4, 3)), atol=2)
    assert not frame.isMapped()


def test_qt_surface_crop_bottom_up_rotate_mirror_and_ignore_selfie_flip():
    width, height = 5, 4
    surface = QVideoFrameFormat(QSize(width, height), Pixel.Format_RGBA8888)
    surface.setViewport(QRect(1, 0, 4, 3))
    surface.setScanLineDirection(QVideoFrameFormat.Direction.BottomToTop)
    rotation = type(surface.rotation())
    surface.setRotation(rotation.Clockwise90)
    surface.setMirrored(True)
    frame = QVideoFrame(surface)
    frame.setRotation(rotation.Clockwise180)
    frame.setMirrored(True)
    rgba = np.arange(height * width * 4, dtype=np.uint8).reshape(height, width, 4)
    write_planes(frame, [rgba.reshape(height, width * 4)])
    rect = rgba[::-1][:3, 1:, :3]
    expected = np.rot90(np.rot90(rect, -1)[:, ::-1], -2)
    np.testing.assert_array_equal(convert_frame(frame, 21).rgb, expected)


@pytest.mark.parametrize(
    "frame", [QVideoFrame(), QVideoFrame(QVideoFrameFormat(QSize(4, 4), Pixel.Format_Y16))]
)
def test_invalid_and_unsupported_qt_formats_are_rejected(frame):
    with pytest.raises(CameraError, match="Invalid|Unsupported"):
        convert_frame(frame, 0)
    assert not frame.isMapped()


def test_bt709_full_range_nv12_keeps_neutral_codes_and_uses_709_chroma():
    surface = QVideoFrameFormat(QSize(4, 4), Pixel.Format_NV12)
    surface.setColorSpace(QVideoFrameFormat.ColorSpace.ColorSpace_BT709)
    surface.setColorRange(QVideoFrameFormat.ColorRange.ColorRange_Full)
    frame = QVideoFrame(surface)
    write_planes(frame, [np.full((4, 4), 76), np.tile([128, 128, 128, 200], (2, 1))])
    rgb = convert_frame(frame, 8).rgb
    np.testing.assert_array_equal(rgb[:, :2], np.full((4, 2, 3), 76))
    np.testing.assert_allclose(rgb[:, 2:], np.broadcast_to([189, 42, 76], (4, 2, 3)), atol=1)


def test_camera_requires_explicit_hardware_authorization_before_discovery(app):
    source = QtCameraSource(b"exact:unopened", CameraSettings())
    with pytest.raises(CameraError, match="explicit authorization"):
        source.stream(Event(), lambda *_: None, lambda *_: None, lambda *_: None)


def test_cross_thread_ingress_retains_only_latest_native_frame(app):
    source = QtCameraSource(b"fake:usb", CameraSettings(), media=SyntheticMedia())
    frames = [qt_image(np.full((4, 4, 3), i, np.uint8)) for i in range(40)]

    def produce():
        for frame in frames:
            source._ingress.offer(frame)

    worker = Thread(target=produce)
    worker.start()
    worker.join(timeout=5)
    assert not worker.is_alive()
    stats = source.delivery_stats()
    assert (stats.received, stats.high_water, stats.overwritten) == (40, 1, 39)
    np.testing.assert_array_equal(
        convert_frame(*source._ingress.take()).rgb, np.full((4, 4, 3), 39)
    )
    source._ingress.close()
    source._ingress.offer(frames[0])
    assert source._ingress.take() is None and source.delivery_stats().stale == 1


def test_installed_qt_session_and_sink_can_attach_and_retire_on_qthread(app):
    evidence = {}

    class Lane(QThread):
        def run(self):
            session = QtMultimedia.QMediaCaptureSession()
            video_sink = QtMultimedia.QVideoSink(session)
            session.setVideoSink(video_sink)
            frame = QVideoFrame(QImage(4, 4, QImage.Format.Format_RGB32))
            video_sink.setVideoFrame(frame)
            evidence["owned"] = session.thread() == self == video_sink.thread()
            evidence["bound"] = (
                session.videoSink() is video_sink and video_sink.videoFrame().isValid()
            )
            session.setVideoSink(None)
            session.deleteLater()
            QCoreApplication.sendPostedEvents(session, QEvent.Type.DeferredDelete)
            evidence["destroyed"] = not isValid(session) and not isValid(video_sink)

    lane = Lane()
    lane.start()
    assert lane.wait(5000)
    assert evidence == {"owned": True, "bound": True, "destroyed": True}


class Catalogue(CameraDeviceCatalogue):
    def __init__(self, media):
        super().__init__()
        self.media = media

    def read(self):
        return tuple(
            CameraDevice(bytes(bytearray(d.id())), d.description()) for d in self.media.devices
        )


def open_workspace(app, own, media):
    sources, manual = [], []

    def named(identity, settings):
        source = QtCameraSource(identity, settings, media=media, frame_timeout_ms=300)
        sources.append(source)
        return source

    def fallback(settings):
        fixture = ControlledSource()
        manual.append((settings, fixture))
        return fixture

    window = own(
        create_main_window(
            live_source_factory=fallback,
            live_named_source_factory=named,
            live_device_catalogue=Catalogue(media),
            live_session_factory=lambda *a, **kw: LiveSession(
                *a, **kw, analyzer_factory=manual_analyzer
            ),
        )
    )
    window.show()
    window.tabs.setCurrentWidget(window.live)
    return window, sources, manual


def select(live, identity):
    names = live.camera_selector.names
    row = live.camera_selector.index_for(identity)
    assert row >= 0, (live._active, [names.itemData(i) for i in range(names.count())])
    names.setCurrentIndex(row)


def test_idle_device_refresh_disables_and_restores_start_for_the_same_identity(
    app, own_studio_window
):
    media = SyntheticMedia()
    window, sources, manual = open_workspace(app, own_studio_window, media)
    live = window.live
    select(live, b"fake:usb")
    assert live.start_button.isEnabled()
    devices = media.devices
    media.devices = devices[:1]
    live.camera_selector.refresh_button.click()
    assert not live.start_button.isEnabled() and not live.start()
    assert live.camera_selector.identity == b"fake:usb"
    media.devices = devices[::-1]
    live.camera_selector.refresh_button.click()
    assert live.start_button.isEnabled() and live.camera_selector.identity == b"fake:usb"
    assert not sources and not manual


def test_named_exact_reorder_latest_snapshot_and_exclusive_manual_switch(app, own_studio_window):
    rgb = cv2.cvtColor(bgr(), cv2.COLOR_BGR2RGB)
    media = SyntheticMedia(qt_image(rgb), interval_ms=3, burst=20)
    window, sources, manual = open_workspace(app, own_studio_window, media)
    live = window.live
    select(live, b"fake:usb")
    assert (
        live.camera_selector.names.currentText().endswith("(2)") and live.start_button.isEnabled()
    )
    media.devices = media.devices[::-1]
    live.camera_selector.refresh_button.click()
    assert live.camera_selector.identity == b"fake:usb" and not sources and not manual
    live.lipstick.enabled.setChecked(True)
    live.glasses.enabled.setChecked(True)
    live.resolution.setCurrentIndex(1)
    assert live.start()
    wait_for(lambda: live.latest is not None and bool(live.latest.applied))
    assert media.constructed_identities == [b"fake:usb"] and not manual
    assert "Qt Multimedia" in live.dimensions.text()
    assert live.latest.source_shape == rgb.shape[:2] and max(live.latest.rgb.shape[:2]) <= 640
    assert (
        sources[0].delivery_stats().high_water == 1 and sources[0].delivery_stats().overwritten > 0
    )
    context = live.snapshot_context()
    capture = live.take_snapshot(context)
    assert capture.source_identity == b"fake:usb" and capture.revision == live.latest.revision
    assert (
        capture.lipstick is not None
        and capture.glasses is not None
        and not capture.rgb.flags.writeable
    )
    np.testing.assert_array_equal(capture.rgb, live.latest.original_rgb)

    media.release_stop.clear()
    try:
        live.stop()
        wait_for(media.stop_requested.is_set)
        live.camera_selector.names.setCurrentIndex(0)
        live.device.setValue(4)
        assert (
            not live.start()
            and not manual
            and live.latest is None
            and live.take_snapshot(context) is None
        )
    finally:
        media.release_stop.set()
    wait_for(lambda: live.state is CameraLifecycle.INACTIVE)
    assert not any(isValid(obj) for obj in media.objects)
    sources[0]._ingress.offer(media.frame)
    assert sources[0].delivery_stats().stale > 0
    assert live.start()
    wait_for(lambda: len(manual) == 1 and manual[0][1].opened.is_set())
    assert manual[0][0].device == 4 and live.take_snapshot(context) is None


@pytest.mark.parametrize(
    "failure",
    [
        "removed_before_start",
        "substitution",
        "activation",
        "disconnected",
        "invalid",
        "stop_starting",
    ],
)
def test_qt_failure_and_late_callback_retirement(app, own_studio_window, failure):
    frame = QVideoFrame() if failure == "invalid" else qt_image(np.full((4, 4, 3), 140, np.uint8))
    media = SyntheticMedia(frame)
    window, sources, manual = open_workspace(app, own_studio_window, media)
    live = window.live
    select(live, b"fake:usb")
    if failure == "removed_before_start":
        media.devices = (media.devices[0],)
    elif failure == "substitution":
        media.substitute = media.devices[0]
    elif failure in ("activation", "stop_starting"):
        media.allow_activation.clear()
    assert live.start()
    if failure == "activation":
        wait_for(media.started.is_set)
        media.fail.set()
    elif failure == "disconnected":
        wait_for(lambda: live.latest is not None)
        media.devices = (media.devices[0],)
        media.changed.set()
    elif failure == "stop_starting":
        wait_for(media.started.is_set)
        live.stop()
    expected = CameraLifecycle.INACTIVE if failure == "stop_starting" else CameraLifecycle.FAILED
    wait_for(lambda: live.state is expected and live._session is None)
    assert not manual and not any(isValid(obj) for obj in media.objects) and live.latest is None
    if failure == "removed_before_start":
        assert not media.constructed_identities and "unavailable" in live.frame_status.text()
    if failure == "substitution":
        assert not media.started.is_set() and "identity" in live.frame_status.text()


def test_named_restart_and_snapshot_handoff_then_close(app, own_studio_window):
    media = SyntheticMedia(qt_image(cv2.cvtColor(bgr(), cv2.COLOR_BGR2RGB)))
    window, sources, manual = open_workspace(app, own_studio_window, media)
    live = window.live
    select(live, b"fake:internal")
    live.lipstick.enabled.setChecked(True)
    live.glasses.enabled.setChecked(True)
    assert live.start()
    wait_for(lambda: live.latest is not None)
    generation = live.snapshot_context()[0]
    live.restart()
    wait_for(lambda: len(sources) == 2 and live.latest is not None)
    assert live.snapshot_context()[0] > generation and not manual
    live.snapshot_button.click()
    wait_for(
        lambda: (
            window.tabs.currentWidget() is window.still and live.state is CameraLifecycle.INACTIVE
        )
    )
    assert window.still.recipe.lipstick == live.lipstick.value()
    assert window.still.recipe.glasses == live.glasses.value()
    assert not any(isValid(obj) for obj in media.objects)
    wait_for(lambda: window.still.export_ready)
    assert window.still.latest is not None
