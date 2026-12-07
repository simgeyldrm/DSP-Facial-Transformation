"""Exact-device Qt capture on a dedicated event-loop thread."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from threading import Lock
from time import perf_counter_ns

from PySide6.QtCore import QCoreApplication, QEvent, QEventLoop, QObject, Qt, QThread, QTimer, Slot
from PySide6.QtGui import QGuiApplication
from PySide6.QtMultimedia import QVideoFrame
from shiboken6 import isValid

from dsp_facial_studio.camera import CameraError, CameraSettings, SourceProperties
from dsp_facial_studio.qt_camera_frames import CPU_FORMATS, convert_frame


@dataclass(frozen=True)
class DeliveryStats:
    received: int
    high_water: int
    overwritten: int
    stale: int
    invalid: int
    published: int
    conversion_ns: tuple[int, ...]


class _Ingress:
    """Direct callback does no QObject or frame-buffer work. One pending Qt frame."""

    def __init__(self):
        self.lock = Lock()
        self.pending = None
        self.received = self.high_water = self.overwritten = self.stale = 0
        self.invalid = self.published = 0
        self.conversion_ns = deque(maxlen=1024)
        self.closed = False

    def offer(self, frame: QVideoFrame) -> None:
        stamp = perf_counter_ns()
        with self.lock:
            if self.closed:
                self.stale += 1
                return
            self.received += 1
            self.overwritten += int(self.pending is not None)
            self.pending = QVideoFrame(frame), stamp
            self.high_water = 1

    def take(self):
        with self.lock:
            frame, self.pending = self.pending, None
            return frame

    def close(self) -> None:
        with self.lock:
            self.closed = True
            self.stale += int(self.pending is not None)
            self.pending = None

    def stats(self) -> DeliveryStats:
        with self.lock:
            return DeliveryStats(
                self.received,
                self.high_water,
                self.overwritten,
                self.stale,
                self.invalid,
                self.published,
                tuple(self.conversion_ns),
            )


def _matches(devices, identity: bytes):
    return [d for d in devices if not d.isNull() and bytes(d.id()) == identity]


def _format_distance(fmt, settings: CameraSettings):
    size = fmt.resolution()
    return (
        abs(size.width() - settings.width) + abs(size.height() - settings.height),
        max(fmt.minFrameRate() - settings.fps, settings.fps - fmt.maxFrameRate(), 0),
        fmt.maxFrameRate() > settings.fps,
        abs(fmt.maxFrameRate() - settings.fps),
    )


class QtCameraSource:
    """Inert source specification. A stream call owns one Qt lane until it retires."""

    def __init__(
        self,
        identity: bytes,
        settings: CameraSettings,
        *,
        authorize_hardware: bool = False,
        media=None,
        frame_timeout_ms: int = 5000,
    ) -> None:
        if not isinstance(identity, bytes) or not identity:
            raise ValueError("A nonempty Qt camera identity is required.")
        if frame_timeout_ms <= 0:
            raise ValueError("Frame timeout must be positive.")
        self.identity = identity
        self.settings = settings
        self.frame_timeout_ns = frame_timeout_ms * 1_000_000
        self._authorized = authorize_hardware is True
        self._media = media
        self._ingress = _Ingress()

    def delivery_stats(self) -> DeliveryStats:
        return self._ingress.stats()

    def stream(self, cancelled, opened, publish, failed) -> None:
        if cancelled.is_set():
            return
        if self._media is None and not self._authorized:
            raise CameraError("Physical camera access requires explicit authorization.")
        if not isinstance(QGuiApplication.instance(), QGuiApplication):
            raise CameraError("Qt named capture requires the desktop application's event loop.")
        lane = _CaptureThread(self, cancelled, opened, publish, failed)
        lane.start()
        # Only the existing non-GUI capture supervisor waits here.
        lane.wait()


class _CaptureThread(QThread):
    def __init__(self, source, cancelled, opened, publish, failed):
        super().__init__()
        self.setObjectName("live-qt-camera")
        self.args = source, cancelled, opened, publish, failed

    def run(self) -> None:
        source, cancelled, opened, publish, failed = self.args
        owner = None
        try:
            if not cancelled.is_set():
                owner = _QtRun(source, cancelled, opened, publish, failed)
                owner.execute()
        except Exception as error:
            failed(error)
        finally:
            if owner is not None:
                owner.deleteLater()
                QCoreApplication.sendPostedEvents(owner, QEvent.Type.DeferredDelete)
                if isValid(owner):
                    failed(CameraError("Qt capture objects did not retire on their owning thread."))


class _QtRun(QObject):
    def __init__(self, source, cancelled, opened, publish, failed):
        super().__init__()
        self.source = source
        self.cancelled = cancelled
        self.opened = opened
        self.publish = publish
        self.failed = failed
        self.ingress = source._ingress
        self.monitor = self.camera = self.session = None
        self.connection = None
        self.activated = False
        self.stopping = False
        self.last_valid_ns = 0
        self.last_invalid = ""
        self.loop = QEventLoop(self)
        self.timer = QTimer(self, interval=5, timerType=Qt.TimerType.PreciseTimer)
        self.timer.timeout.connect(self.tick)

    def execute(self) -> None:
        try:
            self.start()
            if self.camera is not None:
                self.timer.start()
                self.loop.exec()
        except Exception as error:
            self.failed(error)
        finally:
            self.timer.stop()
            self.stop_ingress()
            if self.camera is not None:
                self.camera.stop()
                if self.camera.isActive():
                    self.stopping = True
                    self.timer.start()
                    self.loop.exec()
                    self.timer.stop()
            if self.session is not None:
                self.session.setCamera(None)

    def start(self) -> None:
        media = self.source._media
        if media is None:
            from PySide6 import QtMultimedia as media

        self.monitor = media.QMediaDevices(self)
        devices = _matches(self.monitor.videoInputs(), self.source.identity)
        if len(devices) != 1:
            raise CameraError("Selected Qt camera is unavailable or its identity is ambiguous.")
        device = devices[0]
        formats = device.videoFormats()
        supported = [f for f in formats if f.pixelFormat() in CPU_FORMATS]
        if formats and not supported:
            raise CameraError("Selected Qt camera advertises no supported CPU capture format.")
        if self.cancelled.is_set():
            return
        self.camera = media.QCamera(device, self)
        if bytes(self.camera.cameraDevice().id()) != self.source.identity:
            raise CameraError("Qt did not bind the selected camera identity.")
        if supported:
            self.camera.setCameraFormat(
                min(supported, key=lambda f: _format_distance(f, self.source.settings))
            )
        self.session = media.QMediaCaptureSession(self)
        sink = media.QVideoSink(self)
        self.session.setCamera(self.camera)
        self.session.setVideoSink(sink)
        self.connection = sink.videoFrameChanged.connect(
            self.ingress.offer, Qt.ConnectionType.DirectConnection
        )
        self.monitor.videoInputsChanged.connect(self.devices_changed)
        self.camera.cameraDeviceChanged.connect(self.device_changed)
        self.camera.errorOccurred.connect(self.camera_error, Qt.ConnectionType.QueuedConnection)
        self.last_valid_ns = perf_counter_ns()
        if not self.cancelled.is_set():
            self.camera.start()

    def stop_ingress(self) -> None:
        self.ingress.close()
        if self.connection is not None:
            QObject.disconnect(self.connection)
            self.connection = None
            self.session.setVideoSink(None)

    @Slot()
    def devices_changed(self) -> None:
        if (
            not self.cancelled.is_set()
            and len(_matches(self.monitor.videoInputs(), self.source.identity)) != 1
        ):
            self.failed(CameraError("Selected Qt camera was disconnected or became unavailable."))

    @Slot()
    def device_changed(self) -> None:
        if (
            not self.cancelled.is_set()
            and bytes(self.camera.cameraDevice().id()) != self.source.identity
        ):
            self.failed(CameraError("Qt camera no longer matches the selected device."))

    def camera_error(self, _error, description: str) -> None:
        if not self.cancelled.is_set():
            self.failed(CameraError(f"Qt camera error: {description or 'unknown capture error'}"))

    @Slot()
    def tick(self) -> None:
        if self.stopping:
            if not self.camera.isActive():
                self.loop.quit()
            return
        if self.cancelled.is_set():
            self.loop.quit()
            return
        try:
            self.deliver()
        except Exception as error:
            self.failed(error)
            self.loop.quit()

    def deliver(self) -> None:
        if self.camera.isActive():
            if not self.activated:
                self.device_changed()
                if self.cancelled.is_set():
                    return
                self.activated = True
                fmt = self.camera.cameraFormat()
                size = fmt.resolution()
                self.opened(
                    SourceProperties(
                        size.width() if size.width() > 0 else None,
                        size.height() if size.height() > 0 else None,
                        fmt.maxFrameRate() or None,
                        "Qt Multimedia",
                    )
                )
            pending = self.ingress.take()
            if pending is not None:
                self.convert(*pending)
        elif self.activated:
            raise CameraError("Selected Qt camera stopped delivering frames.")
        if perf_counter_ns() - self.last_valid_ns >= self.source.frame_timeout_ns:
            raise CameraError(
                self.last_invalid or "Selected Qt camera did not deliver a frame in time."
            )

    def convert(self, frame, captured_ns) -> None:
        start = perf_counter_ns()
        try:
            converted = convert_frame(frame, captured_ns)
        except CameraError as error:
            self.last_invalid = str(error)
            with self.ingress.lock:
                self.ingress.invalid += 1
            return
        end = perf_counter_ns()
        self.last_valid_ns = end
        self.last_invalid = ""
        if not self.cancelled.is_set():
            self.publish(converted)
        with self.ingress.lock:
            self.ingress.conversion_ns.append(end - start)
            if self.cancelled.is_set():
                self.ingress.stale += 1
            else:
                self.ingress.published += 1
