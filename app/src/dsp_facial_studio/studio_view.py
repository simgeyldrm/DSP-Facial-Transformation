"""A two-pane Qt image view sharing one pixel-center transform."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from dsp_facial_studio.studio_worker import Box, DisplayFrame, Point


class ComparisonView(QWidget):
    point_picked = Signal(float, float)
    zoom_changed = Signal(float)

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumSize(220, 180)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName("Linked original and edited images")
        self.setToolTip("Scroll to zoom. Drag either image to pan both views. F fits the image.")
        self._source: DisplayFrame | None = None
        self._original = QImage()
        self._edited = QImage()
        self._scale: float | None = None
        self._center = QPointF()
        self._press: QPointF | None = None
        self._last: QPointF | None = None
        self._dragged = False
        self._show_geometry = False
        self._box: Box | None = None
        self._points: tuple[tuple[str, Point, str], ...] = ()
        self._picking = False
        self.first_box_corner: Point | None = None

    @staticmethod
    def _qimage(frame: DisplayFrame) -> QImage:
        h, w = frame.hw
        return QImage(frame.pixels, w, h, 3 * w, QImage.Format.Format_RGB888).copy()

    def clear(self) -> None:
        self._source = None
        self._original = self._edited = QImage()
        self._box, self._points = None, ()
        self.first_box_corner = None
        self.fit()

    def set_frames(self, original: DisplayFrame, edited: DisplayFrame) -> None:
        if self._source is not original:
            self._source = original
            self._original = self._qimage(original)
            self.fit()
        self._edited = self._original if edited is original else self._qimage(edited)
        self.update()

    def set_geometry(self, box: Box | None, points: tuple[tuple[str, Point, str], ...]) -> None:
        self._box, self._points = box, points
        self.update()

    def show_geometry(self, enabled: bool) -> None:
        self._show_geometry = enabled
        self.update()

    def set_picking(self, enabled: bool) -> None:
        self._picking = enabled
        self.setCursor(Qt.CursorShape.CrossCursor if enabled else Qt.CursorShape.ArrowCursor)

    def set_first_box_corner(self, point: Point | None) -> None:
        self.first_box_corner = point
        self.update()

    def pane(self, index: int) -> QRectF:
        gap = 8
        pane_width = max(1, (self.width() - gap) // 2)
        return QRectF(index * (pane_width + gap), 0, pane_width, self.height())

    @property
    def scale(self) -> float:
        if self._scale is not None:
            return self._scale
        if self._source is None:
            return 1
        height, width = self._source.hw
        return max(0.001, min((self.pane(0).width() - 12) / width, (self.height() - 12) / height))

    def fit(self) -> None:
        self._scale = None
        if self._source is not None:
            h, w = self._source.hw
            self._center = QPointF((w - 1) / 2, (h - 1) / 2)
        self._changed()

    def actual_pixels(self) -> None:
        if self._source is not None:
            self._scale = 1 / self.devicePixelRatioF()
            self._changed()

    def image_to_widget(self, index: int, point: QPointF) -> QPointF:
        return self.pane(index).center() + (point - self._center) * self.scale

    def widget_to_image(self, index: int, point: QPointF) -> QPointF:
        return self._center + (point - self.pane(index).center()) / self.scale

    def zoom_at(self, index: int, position: QPointF, steps: float) -> None:
        if self._source is not None:
            location = self.widget_to_image(index, position)
            self._scale = max(0.01, min(32.0, self.scale * 1.2**steps))
            self._center += location - self.widget_to_image(index, position)
            self._changed()

    def pan_by(self, delta: QPointF) -> None:
        if self._source is not None:
            self._scale = self.scale
            self._center -= delta / self.scale
            self._changed()

    def _changed(self) -> None:
        self.zoom_changed.emit(self.scale * self.devicePixelRatioF() * 100)
        self.update()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._changed()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, self.scale < 1)
        for index, image in enumerate((self._original, self._edited)):
            pane = self.pane(index)
            painter.save()
            painter.setClipRect(pane)
            painter.fillRect(pane, QColor("#11151b"))
            if not image.isNull():
                top_left = self.image_to_widget(index, QPointF(-0.5, -0.5))
                rect = QRectF(
                    top_left.x(),
                    top_left.y(),
                    image.width() * self.scale,
                    image.height() * self.scale,
                )
                painter.drawImage(rect, image)
                if index == 0 and self._show_geometry:
                    self._draw_geometry(painter)
                if index == 0 and self.first_box_corner is not None:
                    point = self.image_to_widget(0, QPointF(*self.first_box_corner))
                    painter.setPen(QPen(QColor("#101820"), 2))
                    painter.setBrush(QColor("#8ef6d1"))
                    painter.drawEllipse(point, 6, 6)
            else:
                painter.setPen(QColor("#aeb9cb"))
                painter.drawText(pane, Qt.AlignmentFlag.AlignCenter, "No image")
            painter.restore()
        if self.hasFocus():
            painter.setPen(QColor("#6aaaff"))
            painter.drawRect(self.rect().adjusted(0, 0, -1, -1))

    def _draw_geometry(self, painter: QPainter) -> None:
        if self._box is not None:
            x, y, w, h = self._box
            painter.setPen(QPen(QColor("#6aaaff"), 2))
            painter.drawRect(
                QRectF(
                    self.image_to_widget(0, QPointF(x, y)),
                    self.image_to_widget(0, QPointF(x + w, y + h)),
                )
            )
        for _, (x, y), source in self._points:
            color = {
                "manual": "#8ef6d1",
                "detected": "#78b8ff",
                "estimated": "#ffd484",
                "heuristic": "#c5a5ff",
                "unavailable": "#a0a7b3",
            }[source]
            painter.setPen(QPen(QColor(color), 2))
            painter.drawEllipse(self.image_to_widget(0, QPointF(x, y)), 3, 3)

    def wheelEvent(self, event) -> None:  # noqa: N802
        index = int(self.pane(1).contains(event.position()))
        self.zoom_at(index, event.position(), event.angleDelta().y() / 120)
        event.accept()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._press = self._last = event.position()
            self._dragged = False
            event.accept()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._press is not None and self._last is not None:
            if (event.position() - self._press).manhattanLength() >= 4 or self._dragged:
                self._dragged = True
                self.pan_by(event.position() - self._last)
                self._last = event.position()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._press is None or event.button() != Qt.MouseButton.LeftButton:
            return
        self._press = self._last = None
        if (
            self._picking
            and not self._dragged
            and self._source
            and self.pane(0).contains(event.position())
        ):
            point = self.widget_to_image(0, event.position())
            h, w = self._source.hw
            if -0.5 <= point.x() < w - 0.5 and -0.5 <= point.y() < h - 0.5:
                self.point_picked.emit(min(w - 1, max(0, point.x())), min(h - 1, max(0, point.y())))

    def keyPressEvent(self, event) -> None:  # noqa: N802
        key = event.key()
        if key == Qt.Key.Key_F:
            self.fit()
        elif key == Qt.Key.Key_1:
            self.actual_pixels()
        elif key in (Qt.Key.Key_Plus, Qt.Key.Key_Equal, Qt.Key.Key_Minus):
            self.zoom_at(0, self.pane(0).center(), -1 if key == Qt.Key.Key_Minus else 1)
        elif key in (Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_Up, Qt.Key.Key_Down):
            delta = {
                Qt.Key.Key_Left: (24, 0),
                Qt.Key.Key_Right: (-24, 0),
                Qt.Key.Key_Up: (0, 24),
                Qt.Key.Key_Down: (0, -24),
            }
            self.pan_by(QPointF(*delta[key]))
        else:
            super().keyPressEvent(event)
