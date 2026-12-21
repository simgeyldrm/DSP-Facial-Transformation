"""CPU conversion of mapped Qt camera buffers to owned, upright SDR RGB8."""

import cv2
import numpy as np
from PySide6.QtCore import QRect
from PySide6.QtGui import QImage
from PySide6.QtMultimedia import QVideoFrame, QVideoFrameFormat

from dsp_facial_studio.camera import CameraError, CapturedRGB

Pixel = QVideoFrameFormat.PixelFormat
PACKED = frozenset(
    (
        Pixel.Format_BGRA8888,
        Pixel.Format_BGRA8888_Premultiplied,
        Pixel.Format_BGRX8888,
        Pixel.Format_RGBA8888,
        Pixel.Format_RGBX8888,
    )
)
PLANAR = frozenset((Pixel.Format_NV12, Pixel.Format_NV21, Pixel.Format_YUV420P, Pixel.Format_YV12))
PACKED_YUV = frozenset((Pixel.Format_YUYV, Pixel.Format_UYVY))
CPU_FORMATS = PACKED | PLANAR | PACKED_YUV | {Pixel.Format_Jpeg}


def _plane(frame: QVideoFrame, index: int, rows: int, columns: int) -> np.ndarray:
    if index >= frame.planeCount():
        raise CameraError("Camera frame is missing a pixel plane.")
    stride = frame.bytesPerLine(index)
    needed = (rows - 1) * stride + columns
    if stride < columns or frame.mappedBytes(index) < needed:
        raise CameraError("Camera frame has an invalid stride or short pixel plane.")
    return np.ndarray(
        (rows, columns), dtype=np.uint8, buffer=frame.bits(index), strides=(stride, 1)
    )


def _chroma(frame: QVideoFrame, width: int, height: int, pixel: Pixel):
    if width % 2 or (pixel in PLANAR and height % 2):
        raise CameraError("Subsampled camera frames must have even dimensions on subsampled axes.")
    if pixel in PACKED_YUV:
        pairs = _plane(frame, 0, height, width * 2).reshape(height, width // 2, 4)
        y_offset = int(pixel == Pixel.Format_UYVY)
        return (
            pairs[:, :, y_offset::2].reshape(height, width),
            pairs[:, :, 1 - y_offset],
            pairs[:, :, 3 - y_offset],
        )
    y = _plane(frame, 0, height, width)
    if pixel in (Pixel.Format_NV12, Pixel.Format_NV21):
        uv = _plane(frame, 1, height // 2, width)
        u, v = uv[:, ::2], uv[:, 1::2]
    else:
        u = _plane(frame, 1, height // 2, width // 2)
        v = _plane(frame, 2, height // 2, width // 2)
    return (y, v, u) if pixel in (Pixel.Format_NV21, Pixel.Format_YV12) else (y, u, v)


def _yuv_rgb(frame: QVideoFrame, width: int, height: int, pixel: Pixel) -> np.ndarray:
    surface = frame.surfaceFormat()
    space = surface.colorSpace()
    spaces = QVideoFrameFormat.ColorSpace
    if space not in (spaces.ColorSpace_Undefined, spaces.ColorSpace_BT601, spaces.ColorSpace_BT709):
        raise CameraError(f"Unsupported camera YUV color space {space.name}.")
    y, u, v = _chroma(frame, width, height, pixel)
    full = surface.colorRange() == QVideoFrameFormat.ColorRange.ColorRange_Full
    luma = y.astype(np.float32) if full else (y.astype(np.float32) - 16) * (255 / 219)
    scale = 1 if full else 255 / 224
    u = cv2.resize(u, (width, height), interpolation=cv2.INTER_NEAREST).astype(np.float32) - 128
    v = cv2.resize(v, (width, height), interpolation=cv2.INTER_NEAREST).astype(np.float32) - 128
    kr, kb = (0.2126, 0.0722) if space == spaces.ColorSpace_BT709 else (0.299, 0.114)
    kg = 1 - kr - kb
    r = 2 * (1 - kr) * scale * v
    b = 2 * (1 - kb) * scale * u
    rgb = np.stack((luma + r, luma - (kr * r + kb * b) / kg, luma + b), axis=-1)
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


def _packed_rgb(frame: QVideoFrame, width: int, height: int, pixel: Pixel) -> np.ndarray:
    if pixel == Pixel.Format_Jpeg:
        image = QImage.fromData(bytes(frame.bits(0)), "JPEG")
    else:
        _plane(frame, 0, height, width * 4)
        qformat = QVideoFrameFormat.imageFormatFromPixelFormat(pixel)
        image = QImage(frame.bits(0), width, height, frame.bytesPerLine(0), qformat)
    if image.isNull() or (image.width(), image.height()) != (width, height):
        raise CameraError("Qt could not decode the camera frame at the declared size.")
    image = image.convertToFormat(QImage.Format.Format_RGB888)
    rows = np.frombuffer(image.constBits(), dtype=np.uint8).reshape(height, image.bytesPerLine())
    return rows[:, : width * 3].reshape(height, width, 3).copy(order="C")


def convert_frame(frame: QVideoFrame, captured_ns: int) -> CapturedRGB:
    """Map read-only, honor surface orientation, and omit presentation-only selfie mirroring."""
    if not frame.isValid() or min(frame.width(), frame.height()) < 2:
        raise CameraError("Invalid camera frame.")
    pixel = frame.pixelFormat()
    if pixel not in CPU_FORMATS or frame.handleType() != QVideoFrame.HandleType.NoHandle:
        raise CameraError(f"Unsupported CPU camera frame {pixel.name} ({frame.handleType().name}).")
    width, height = frame.width(), frame.height()
    surface = frame.surfaceFormat()
    if surface.colorTransfer() in (
        QVideoFrameFormat.ColorTransfer.ColorTransfer_ST2084,
        QVideoFrameFormat.ColorTransfer.ColorTransfer_STD_B67,
    ):
        raise CameraError("HDR camera input is unsupported.")
    if not frame.map(QVideoFrame.MapMode.ReadOnly):
        raise CameraError("Camera frame could not be mapped for CPU read.")
    try:
        rgb = (
            _packed_rgb(frame, width, height, pixel)
            if pixel in PACKED or pixel == Pixel.Format_Jpeg
            else _yuv_rgb(frame, width, height, pixel)
        )
    finally:
        frame.unmap()

    if surface.scanLineDirection() == QVideoFrameFormat.Direction.BottomToTop:
        rgb = rgb[::-1]
    viewport = surface.viewport().intersected(QRect(0, 0, width, height))
    if viewport.isEmpty():
        raise CameraError("Camera frame has no visible viewport.")
    rgb = rgb[viewport.top() : viewport.bottom() + 1, viewport.left() : viewport.right() + 1]
    rgb = np.rot90(rgb, -(surface.rotation().value // 90))
    if surface.isMirrored():
        rgb = rgb[:, ::-1]
    rgb = np.ascontiguousarray(np.rot90(rgb, -(frame.rotation().value // 90)))
    rgb.setflags(write=False)
    return CapturedRGB(rgb, captured_ns, (height, width))
