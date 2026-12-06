"""Shared native Qt styling for the DSP Facial Studio workspace shell."""

import os
from pathlib import Path

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase, QPainter, QPen
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QLabel,
    QStyle,
    QStyleOptionButton,
    QVBoxLayout,
    QWidget,
)

STUDIO_STYLE = """
QMainWindow { background: #1b2028; }
QWidget { background: #1b2028; color: #e5ebf5; }
QWidget:disabled, QLabel[role="secondary"]:disabled { color: #8995a8; }
QLabel[role="secondary"] { color: #b3bfd0; }
QLabel[role="section"] { color: #eaf0fb; font-weight: 600; }
QLabel[role="heading"] { font-size: 20px; font-weight: 700; }
QLabel#studioStatus { color: #a6d2ff; font-weight: 600; }
QLabel#studioStatus[error="true"] { color: #ffb7ae; }
QFrame[surface="card"] { background: #222a35; border: 1px solid #394557; border-radius: 7px; }
QFrame[surface="card"] QLabel, QFrame[surface="card"] QCheckBox { background: transparent; }
QFrame[surface="card"] QWidget { background: transparent; }
QFrame[surface="card"] QLineEdit, QFrame[surface="card"] QComboBox { background: #1a2330; }
QLineEdit, QPushButton, QComboBox {
    background: #273344; border: 1px solid #45566d; border-radius: 5px; padding: 5px 8px;
}
QPushButton[accent="true"] { background: #21578c; border-color: #5384b5; }
QPushButton:hover, QComboBox:hover { background: #32465e; border-color: #7798bc; }
QPushButton[accent="true"]:hover { background: #2969a7; }
QPushButton:pressed { background: #172331; }
QPushButton:disabled, QComboBox:disabled, QLineEdit:disabled {
    background: #222a34; border-color: #353f4e; color: #8995a8;
}
QPushButton:focus, QComboBox:focus, QLineEdit:focus, QListWidget:focus, QCheckBox:focus {
    border: 1px solid #79b6ff;
}
QCheckBox::indicator {
    width: 13px; height: 13px; background: #171f29; border: 1px solid #67788e; border-radius: 3px;
}
QCheckBox::indicator:checked { background: #568fe3; border-color: #a5ceff; }
QCheckBox::indicator:disabled { background: #283341; border-color: #49596c; }
QCheckBox::indicator:hover { border-color: #a5ceff; }
QScrollBar:vertical { background: #181e27; width: 10px; margin: 0; }
QScrollBar::handle:vertical { min-height: 28px; background: #566983; border-radius: 4px; }
QScrollBar::handle:vertical:hover { background: #7e9bbf; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QComboBox QAbstractItemView { background: #232d3a; selection-background-color: #305a88; }
QTabWidget::pane { border: 1px solid #394557; top: -1px; }
QTabBar::tab {
    background: #232b36; color: #bac6d8; padding: 9px 14px; border: 1px solid #394557;
}
QTabBar::tab:selected { color: #f0f5fd; background: #283749; border-bottom: 2px solid #679ff0; }
QTabBar::tab:hover { background: #2e4055; }
QTabBar::tab:focus { border: 1px solid #79b6ff; }
QListWidget { background: #181e27; border: 1px solid #394557; border-radius: 6px; outline: none; }
QListWidget::item { padding: 9px 8px; }
QListWidget::item:selected { background: #294a70; color: #f0f5fd; }
QListWidget::item:hover:!selected { background: #283648; }
QSlider::groove:horizontal { background: #41536a; height: 4px; border-radius: 2px; }
QSlider::sub-page:horizontal { background: #6da9f3; border-radius: 2px; }
QSlider::handle:horizontal { background: #c4dcfa; width: 12px; margin: -5px 0; border-radius: 5px; }
QSlider::handle:horizontal:hover, QSlider::handle:horizontal:focus { background: #70b5ff; }
QSlider::handle:horizontal:disabled { background: #788598; }
QSplitter::handle:horizontal { background: #344253; width: 5px; margin: 0 1px; }
QSplitter::handle:horizontal:hover { background: #6a96c5; }
QToolTip { background: #263244; color: #f0f4fd; border: 1px solid #546985; }
"""


class StudioCheckBox(QCheckBox):
    """Draw a shape cue on the themed Qt indicator without an external icon."""

    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        if not self.isChecked():
            return
        option = QStyleOptionButton()
        self.initStyleOption(option)
        rect = self.style().subElementRect(QStyle.SubElement.SE_CheckBoxIndicator, option, self)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        color = QColor("#142337" if self.isEnabled() else "#a7b5c5")
        painter.setPen(QPen(color, 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        start = QPointF(rect.left() + 3.5, rect.top() + 7.5)
        elbow = QPointF(rect.left() + 6.3, rect.top() + 10)
        finish = QPointF(rect.left() + 11.5, rect.top() + 4.5)
        painter.drawLine(start, elbow)
        painter.drawLine(elbow, finish)


def configure_offscreen_fonts() -> None:
    """Use installed Windows fonts when Qt's virtual screen has no font catalog."""
    app = QApplication.instance()
    if os.name != "nt" or app.platformName() != "offscreen" or QFontDatabase.families():
        return
    fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    normal, bold, mono = (fonts / name for name in ("segoeui.ttf", "segoeuib.ttf", "consola.ttf"))
    if normal.is_file() and QFontDatabase.addApplicationFont(str(normal)) >= 0:
        for path in (bold, mono):
            if path.is_file():
                QFontDatabase.addApplicationFont(str(path))
        app.setFont(QFont("Segoe UI", 10))


def live_placeholder() -> QWidget:
    pane = QWidget()
    layout = QVBoxLayout(pane)
    title = QLabel("Live Try-On")
    title.setProperty("role", "heading")
    title.setAlignment(Qt.AlignmentFlag.AlignCenter)
    status = QLabel("Camera controls and live preview are planned for Phase 4C.")
    status.setProperty("role", "secondary")
    status.setAlignment(Qt.AlignmentFlag.AlignCenter)
    status.setWordWrap(True)
    layout.addStretch()
    layout.addWidget(title)
    layout.addWidget(status)
    layout.addStretch()
    return pane
