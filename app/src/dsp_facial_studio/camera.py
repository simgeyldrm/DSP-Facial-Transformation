"""Local OpenCV capture and injectable, single-owner frame source contracts."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from threading import Event
from typing import Protocol, runtime_checkable

import cv2
import numpy as np

from dsp_facial_studio.core.image_io import fit_image_dimensions


class CameraError(RuntimeError):
    """The capture backend could not open or deliver a valid frame."""


@dataclass(frozen=True)
class CameraSettings:
    device: int = 0
    width: int = 640
    height: int = 480
    fps: float = 30.0
    backend: int = cv2.CAP_ANY

    def __post_init__(self) -> None:
        if type(self.device) is not int or self.device < 0:
            raise ValueError("Camera device must be a nonnegative integer.")
        if any(type(n) is not int or n <= 0 for n in (self.width, self.height)):
            raise ValueError("Capture dimensions must be positive integers.")
        if isinstance(self.fps, bool) or not math.isfinite(self.fps) or self.fps <= 0:
            raise ValueError("Requested frame rate must be positive and finite.")
        if type(self.backend) is not int or self.backend < 0:
            raise ValueError("Invalid OpenCV backend identifier.")


@dataclass(frozen=True)
class SourceProperties:
    """Reported negotiation, which can differ from read-back frame dimensions."""

    width: int | None = None
    height: int | None = None
    fps: float | None = None
    backend: str | None = None


class FrameSource(Protocol):
    """The capture worker alone opens, reads and closes its source."""

    def open(self) -> SourceProperties:
        """Open the explicitly selected source."""

    def read(self, cancelled: Event) -> np.ndarray | None:
        """Return uint8 BGR. None denotes cancellation or clean fixture EOF."""

    def close(self) -> None:
        """Release source resources, including after a failed open."""


@dataclass(frozen=True, eq=False)
class CapturedRGB:
    """Owned RGB8 raster with a monotonic arrival stamp and raw acquisition size."""

    rgb: np.ndarray
    captured_ns: int
    source_shape: tuple[int, int]


@runtime_checkable
class PushFrameSource(Protocol):
    def stream(
        self,
        cancelled: Event,
        opened: Callable[[SourceProperties], None],
        publish: Callable[[CapturedRGB], None],
        failed: Callable[[Exception], None],
    ) -> None:
        """Report activation and owned frames. Return only after source retirement."""


class OpenCVCameraSource:
    """Creation is inert. Opening requires separate explicit hardware permission."""

    def __init__(self, settings: CameraSettings, *, authorize_hardware: bool = False) -> None:
        self.settings = settings
        self._authorized = authorize_hardware is True
        self._capture: cv2.VideoCapture | None = None

    def open(self) -> SourceProperties:
        if not self._authorized:
            raise CameraError("Physical camera access requires explicit authorization.")
        if self._capture is not None:
            raise CameraError("The camera source is already open.")
        settings = self.settings
        capture = cv2.VideoCapture()
        self._capture = capture
        try:
            if not capture.open(settings.device, settings.backend):
                raise CameraError(f"Unable to open camera device {settings.device}.")
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, settings.width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, settings.height)
            capture.set(cv2.CAP_PROP_FPS, settings.fps)
            width = _reported(capture, cv2.CAP_PROP_FRAME_WIDTH)
            height = _reported(capture, cv2.CAP_PROP_FRAME_HEIGHT)
            return SourceProperties(
                round(width) if width is not None else None,
                round(height) if height is not None else None,
                _reported(capture, cv2.CAP_PROP_FPS),
                capture.getBackendName(),
            )
        except Exception:
            self.close()
            raise

    def read(self, cancelled: Event) -> np.ndarray | None:
        if cancelled.is_set():
            return None
        if self._capture is None:
            raise CameraError("The camera source is closed.")
        ok, frame = self._capture.read()
        if cancelled.is_set():
            return None
        if not ok or frame is None:
            raise CameraError(f"Camera device {self.settings.device} stopped delivering frames.")
        return frame

    def close(self) -> None:
        capture, self._capture = self._capture, None
        if capture is not None:
            capture.release()


def _reported(capture: cv2.VideoCapture, key: int) -> float | None:
    value = capture.get(key)
    return value if math.isfinite(value) and value > 0 else None


def preview_rgb(bgr: np.ndarray, longest_side: int) -> np.ndarray:
    """Convert an owned preview to contiguous, read-only sRGB float32."""

    if (
        not isinstance(bgr, np.ndarray)
        or bgr.dtype != np.uint8
        or bgr.ndim != 3
        or bgr.shape[2] != 3
        or not bgr.size
    ):
        raise CameraError("Expected a nonempty uint8 BGR camera frame.")
    return resize_rgb8(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), longest_side)


def resize_rgb8(rgb: np.ndarray, longest_side: int) -> np.ndarray:
    """Normalize an RGB8 raster and fit it to an owned read-only working raster."""
    scaled = rgb.astype(np.float32)
    scaled /= np.float32(255)
    output = fit_image_dimensions(scaled, longest_side)
    output.setflags(write=False)
    return output


@dataclass(frozen=True, eq=False)
class LiveFrame:
    generation: int
    sequence: int
    captured_ns: int
    source_shape: tuple[int, int]
    rgb: np.ndarray
