"""Discover Qt camera names without opening a source or guessing OpenCV indices."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from PySide6.QtCore import QObject, QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtWidgets import QComboBox, QPushButton, QSpinBox

from dsp_facial_studio.studio_controls import ControlCard, note

MANUAL_MODE = "Manual device index (OpenCV)"


@dataclass(frozen=True)
class CameraDevice:
    identity: bytes
    name: str


class CameraDeviceCatalogue(QObject):
    """Only a QMediaDevices monitor and descriptors are created."""

    changed = Signal()

    def __init__(self) -> None:
        super().__init__()
        self._monitor = None

    def read(self) -> tuple[CameraDevice, ...]:
        if self._monitor is None:
            from PySide6.QtMultimedia import QMediaDevices

            self._monitor = QMediaDevices(self)
            self._monitor.videoInputsChanged.connect(self.changed)
        devices = []
        for device in self._monitor.videoInputs():
            identity = bytes(device.id())
            if identity:
                devices.append(CameraDevice(identity, device.description() or "Unnamed camera"))
        return tuple(devices)


class CameraSelector(ControlCard):
    """Discover opaque Qt IDs independently of explicit capture activation."""

    availability_changed = Signal()

    def __init__(
        self, catalogue: CameraDeviceCatalogue | None, *, named_capture: bool = False
    ) -> None:
        super().__init__("Source settings")
        self._catalogue = catalogue
        self._named_capture = named_capture
        self._devices: dict[bytes, CameraDevice] = {}
        self._selectable = False
        self._dirty = catalogue is not None
        self._problem = ""
        self._refresh_timer = QTimer(self, singleShot=True, interval=0)
        self._refresh_timer.timeout.connect(self.refresh)

        self.names = QComboBox()
        self.names.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.names.setMinimumContentsLength(10)
        self.names.setAccessibleName("Camera")
        self.names.view().setStyleSheet(
            "background-color: #232d3a; color: #e1e9f7; selection-background-color: #305a88;"
        )
        self.names.addItem(MANUAL_MODE)
        self.refresh_button = QPushButton("Refresh Devices")
        self.availability = note("")
        self.availability.setAccessibleName("Selected camera availability")
        self.availability.setTextFormat(Qt.TextFormat.PlainText)
        self.manual_index = QSpinBox()
        self.manual_index.setRange(0, 999)
        self.add("", self.names)
        self.add("", self.refresh_button)
        self.add("", self.availability)
        self.add("Device index", self.manual_index)
        self.manual_index.setAccessibleName(MANUAL_MODE)
        self.names.currentIndexChanged.connect(self._show_selection)
        self.refresh_button.clicked.connect(self.refresh)
        if catalogue is not None:
            catalogue.changed.connect(self._catalogue_changed)
        self._show_selection()

    @property
    def manual(self) -> bool:
        return self.identity is None

    @property
    def identity(self) -> bytes | None:
        return self.names.currentData()

    @property
    def can_start(self) -> bool:
        return self.manual or (self._named_capture and self.identity in self._devices)

    def index_for(self, identity: bytes) -> int:
        # PySide can store bytes as wrapped Python objects in QVariant. Compare values here.
        return next(
            (i for i in range(1, self.names.count()) if self.names.itemData(i) == identity), -1
        )

    def _catalogue_changed(self) -> None:
        self._dirty = True
        if self._selectable:
            self._refresh_timer.start()

    def set_selectable(self, selectable: bool) -> None:
        if self._selectable == selectable:
            return
        self._selectable = selectable
        if selectable and self._dirty:
            self.refresh()
        else:
            self._show_selection()

    def refresh(self) -> None:
        if not self._selectable or self._catalogue is None:
            return
        self._refresh_timer.stop()
        self._dirty = False
        identity, label = self.names.currentData(), self.names.currentText()
        self._problem = ""
        try:
            self._devices = {d.identity: d for d in self._catalogue.read()}
        except Exception as exc:
            self._devices = {}
            self._problem = f"{type(exc).__name__}: {exc}"
        devices = sorted(self._devices.values(), key=lambda d: (d.name.casefold(), d.identity))
        totals = Counter(d.name.casefold() for d in devices)
        seen: Counter[str] = Counter()
        with QSignalBlocker(self.names):
            self.names.clear()
            self.names.addItem(MANUAL_MODE)
            for item in devices:
                key = item.name.casefold()
                seen[key] += 1
                suffix = f" ({seen[key]})" if totals[key] > 1 else ""
                self.names.addItem(item.name + suffix, item.identity)
            if identity is not None:
                if identity not in self._devices:
                    self.names.addItem(label, identity)
                self.names.setCurrentIndex(self.index_for(identity))
        self._show_selection()
        self.availability_changed.emit()

    def _show_selection(self) -> None:
        self.names.setEnabled(self._selectable)
        self.refresh_button.setEnabled(self._selectable and self._catalogue is not None)
        self.manual_index.setEnabled(self._selectable and self.manual)
        name = self.names.currentText()
        self.names.setToolTip(name)
        self.availability.setToolTip(self._problem)
        if self._problem:
            message = "Camera list unavailable. Use Manual device index (OpenCV)."
        elif self.manual:
            message = (
                "Enter the OpenCV index. Availability is checked at Start."
                if self._devices or self._catalogue is None or self._dirty
                else "No named cameras reported. Enter the OpenCV index."
            )
        elif self.names.currentData() in self._devices:
            message = (
                "Available through Qt Multimedia. Start opens this camera."
                if self._named_capture
                else "Available in Qt. OpenCV binding unverified. Use the manual index to start."
            )
        else:
            message = "Selected camera is unavailable. Refresh Devices or use the manual index."
        self.availability.setText(message)
