"""Camera-free Qt capture doubles. The frame, sink and event loop are real Qt objects."""

from dataclasses import dataclass, field
from threading import Event

from PySide6.QtCore import QObject, QSize, QTimer, Signal, Slot
from PySide6.QtMultimedia import QVideoFrameFormat, QVideoSink


@dataclass(frozen=True)
class Format:
    size: QSize = field(default_factory=lambda: QSize(640, 480))

    def resolution(self):
        return self.size

    def pixelFormat(self):
        return QVideoFrameFormat.PixelFormat.Format_RGBX8888

    def minFrameRate(self):
        return 15.0

    def maxFrameRate(self):
        return 30.0


@dataclass(frozen=True)
class Device:
    identity: bytes
    name: str = "Synthetic camera"

    def id(self):
        return self.identity

    def description(self):
        return self.name

    def isNull(self):
        return not self.identity

    def videoFormats(self):
        return (Format(),)


class _Devices(QObject):
    videoInputsChanged = Signal()

    def __init__(self, parent, media):
        super().__init__(parent)
        self.media = media

    def videoInputs(self):
        return self.media.devices


class _Camera(QObject):
    cameraDeviceChanged = Signal()
    errorOccurred = Signal(object, str)

    def __init__(self, device, parent, media):
        super().__init__(parent)
        self.media = media
        self.device = media.substitute or device
        self.format = Format()
        self.active = self.stopping = False
        self.tick = QTimer(self, interval=media.interval_ms)
        self.tick.timeout.connect(self.deliver)

    def cameraDevice(self):
        return self.device

    def setCameraFormat(self, fmt):
        self.format = fmt

    def cameraFormat(self):
        return self.format

    def isActive(self):
        return self.active

    def start(self):
        self.media.started.set()
        self.tick.start()

    def stop(self):
        self.media.stop_requested.set()
        self.stopping = True
        if not self.active or self.media.release_stop.is_set():
            self.active = False
            self.tick.stop()

    @Slot()
    def deliver(self):
        if self.stopping:
            if self.media.release_stop.is_set():
                self.active = False
                self.tick.stop()
            return
        if self.media.changed.is_set():
            self.media.changed.clear()
            self.media.monitor.videoInputsChanged.emit()
        if self.media.fail.is_set():
            self.media.fail.clear()
            self.errorOccurred.emit(None, "synthetic activation or delivery failure")
            return
        if not self.media.allow_activation.is_set():
            return
        self.active = True
        sink = self.media.sink
        if sink is not None and self.media.frame is not None and self.media.deliver_frames.is_set():
            for _ in range(self.media.burst):
                self.media.delivered += 1
                sink.videoFrameChanged.emit(self.media.frame)


class _Session(QObject):
    def __init__(self, parent, media):
        super().__init__(parent)
        self.media = media

    def setCamera(self, camera):
        self.media.attached = camera is not None

    def setVideoSink(self, sink):
        self.media.sink = sink


class SyntheticMedia:
    """The adapter still creates, binds, starts and retires each object on its Qt lane."""

    def __init__(self, frame=None, *, interval_ms=16, burst=1):
        self.frame, self.interval_ms, self.burst = frame, interval_ms, burst
        self.devices = (Device(b"fake:internal"), Device(b"fake:usb"))
        self.substitute = None
        self.monitor = self.sink = None
        self.attached = False
        self.delivered = 0
        self.started, self.stop_requested = Event(), Event()
        self.allow_activation, self.release_stop, self.deliver_frames = Event(), Event(), Event()
        self.changed, self.fail = Event(), Event()
        self.allow_activation.set()
        self.release_stop.set()
        self.deliver_frames.set()
        self.objects = []
        self.constructed_identities = []
        self.destroyed = []

    def _track(self, name, obj):
        self.objects.append(obj)
        obj.destroyed.connect(lambda: self.destroyed.append(name))
        return obj

    def QMediaDevices(self, parent):
        self.monitor = self._track("catalogue", _Devices(parent, self))
        return self.monitor

    def QCamera(self, device, parent):
        self.constructed_identities.append(device.id())
        return self._track("camera", _Camera(device, parent, self))

    def QMediaCaptureSession(self, parent):
        return self._track("session", _Session(parent, self))

    def QVideoSink(self, parent):
        return self._track("sink", QVideoSink(parent))
