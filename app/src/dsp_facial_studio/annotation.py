"""Create independent Phase 2 annotations from a permission-cleared local image."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PySide6.QtCore import QPointF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFormLayout,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from dsp_facial_studio.core.image_io import load_image

REGIONS = {
    "outer_lips": "Outer lip contour",
    "inner_mouth_exclusion": "Inner lip contour",
    "face_oval": "Face",
    "hair": "Hair",
    "background": "Background",
    "chin": "Chin region (optional)",
}
LANDMARKS = {
    "left_eye_center": "Eye center (viewer left)",
    "right_eye_center": "Eye center (viewer right)",
    "chin": "Chin landmark",
}

Pixel = tuple[int, int]


@dataclass
class Annotation:
    image_shape: tuple[int, int]
    polygons: dict[str, list[tuple[bool, list[Pixel]]]] = field(default_factory=dict)
    empty_regions: set[str] = field(default_factory=set)
    points: dict[str, Pixel] = field(default_factory=dict)

    def region_mask(self, name: str) -> np.ndarray | None:
        polygons = self.polygons.get(name, [])
        if not polygons and name not in self.empty_regions:
            return None
        mask = np.zeros(self.image_shape, dtype=np.uint8)
        for subtract, vertices in polygons:
            cv2.fillPoly(mask, [np.asarray(vertices, dtype=np.int32)], 0 if subtract else 255)
        return mask

    def save(
        self,
        output: Path,
        *,
        image_name: str,
        image_sha256: str,
        max_dimension: int,
        annotator: str,
        source_and_permission: str,
    ) -> Path:
        if output.exists():
            raise FileExistsError(f"Choose a new output directory. {output} already exists.")
        if not annotator.strip() or not source_and_permission.strip():
            raise ValueError("Enter your name or reviewer ID and the image source and permission.")
        if not (any(self.polygons.values()) or self.empty_regions or self.points):
            raise ValueError("Add at least one reviewed region or landmark before saving.")
        manifest = {
            "image_shape_hw": list(self.image_shape),
            "image_name": image_name,
            "image_sha256": image_sha256,
            "max_dimension": max_dimension,
            "provenance": {
                "annotator": annotator.strip(),
                "source_and_permission": source_and_permission.strip(),
                "created_utc": datetime.now(UTC).isoformat(),
                "method": "Manual polygons and points on the original resized image",
            },
            "masks": {},
            "auxiliary_masks": {},
            "landmarks": self.points,
            "polygons": {
                name: [
                    {"operation": "subtract" if subtract else "add", "vertices": vertices}
                    for subtract, vertices in polygons
                ]
                for name, polygons in self.polygons.items()
            },
            "reviewed_empty_regions": sorted(self.empty_regions),
        }
        regions = {name: self.region_mask(name) for name in REGIONS}
        outer, inner = regions["outer_lips"], regions["inner_mouth_exclusion"]
        # Save both contours. Export lip tissue as a scored mask when the oral opening was reviewed.
        if outer is not None:
            manifest["auxiliary_masks"]["outer_lip_contour"] = "outer-lip-contour.png"
        if inner is not None:
            manifest["auxiliary_masks"]["inner_mouth"] = "inner_mouth_exclusion.png"

        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".phase2-annotations-", dir=output.parent) as temp:
            bundle = Path(temp) / "bundle"
            bundle.mkdir()
            for name, mask in regions.items():
                if mask is None:
                    continue
                group = "auxiliary_masks" if name in ("background", "chin") else "masks"
                filename = f"{name}.png"
                if name == "outer_lips":
                    _write_mask(bundle / "outer-lip-contour.png", mask)
                    if inner is None:
                        continue
                    mask = cv2.bitwise_and(mask, cv2.bitwise_not(inner))
                _write_mask(bundle / filename, mask)
                manifest[group][name] = filename
            (bundle / "annotations.json").write_text(
                json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8"
            )
            bundle.rename(output)
        return output / "annotations.json"


def _write_mask(path: Path, mask: np.ndarray) -> None:
    success, encoded = cv2.imencode(".png", mask)
    if not success:
        raise OSError(f"Failed to encode mask {path.name}")
    path.write_bytes(encoded.tobytes())


class AnnotationView(QGraphicsView):
    clicked_pixel = Signal(int, int)

    def __init__(self, image: np.ndarray) -> None:
        super().__init__()
        pixels = np.rint(image * 255.0).astype(np.uint8)
        self.height_px, self.width_px = pixels.shape[:2]
        photo = QImage(
            pixels.data,
            self.width_px,
            self.height_px,
            pixels.strides[0],
            QImage.Format.Format_RGB888,
        )
        scene = QGraphicsScene(self)
        self.setScene(scene)
        self.photo = scene.addPixmap(QPixmap.fromImage(photo))
        self.paths = [
            scene.addPath(QPainterPath(), QPen(QColor(color), 0))
            for color in ("#33e8c8", "#ff6c81", "#ffdd70")
        ]
        self.setSceneRect(self.photo.boundingRect())
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setMinimumSize(480, 440)

    def fit_image(self) -> None:
        self.fitInView(self.photo, Qt.AspectRatioMode.KeepAspectRatio)

    def wheelEvent(self, event) -> None:  # noqa: N802
        current = self.transform().m11()
        factor = 1.25 if event.angleDelta().y() > 0 else 0.8
        if 0.1 <= current * factor <= 12:
            self.scale(factor, factor)
        event.accept()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            point = self.mapToScene(event.position().toPoint())
            if 0 <= point.x() < self.width_px and 0 <= point.y() < self.height_px:
                self.clicked_pixel.emit(int(point.x()), int(point.y()))
                return
        super().mousePressEvent(event)

    @staticmethod
    def _trace(path: QPainterPath, vertices: list[Pixel], *, close: bool = False) -> None:
        if vertices:
            x, y = vertices[0]
            path.moveTo(x + 0.5, y + 0.5)
            for x, y in vertices[1:]:
                path.lineTo(x + 0.5, y + 0.5)
            if close:
                path.closeSubpath()

    def draw_annotations(
        self, polygons: list[tuple[bool, list[Pixel]]], draft: list[Pixel], point: Pixel | None
    ) -> None:
        paths = [QPainterPath() for _ in self.paths]
        for subtract, vertices in polygons:
            self._trace(paths[int(subtract)], vertices, close=True)
        self._trace(paths[2], draft)
        for x, y in draft:
            paths[2].addEllipse(QPointF(x + 0.5, y + 0.5), 1.5, 1.5)
        if point is not None:
            paths[0].addEllipse(QPointF(point[0] + 0.5, point[1] + 0.5), 3.0, 3.0)
        for item, path in zip(self.paths, paths, strict=True):
            item.setPath(path)


class AnnotationWindow(QWidget):
    def __init__(
        self, image: np.ndarray, input_path: Path, output: Path, max_dimension: int
    ) -> None:
        super().__init__()
        self.setWindowTitle("DSP Facial Studio — Independent Annotation")
        self.resize(1120, 850)
        self.annotation = Annotation(image.shape[:2])
        self.drafts: dict[str, list[Pixel]] = {}
        self.input_path, self.output, self.max_dimension = input_path, output, max_dimension
        with input_path.open("rb") as handle:
            self.image_sha256 = hashlib.file_digest(handle, "sha256").hexdigest()

        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.annotator = QLineEdit()
        self.permission = QLineEdit()
        form.addRow("Annotator name or ID", self.annotator)
        form.addRow("Image source and permission", self.permission)
        layout.addLayout(form)
        row = QHBoxLayout()
        self.layer = QComboBox()
        for kind, entries in (("region", REGIONS), ("point", LANDMARKS)):
            for key, label in entries.items():
                self.layer.addItem(label, (kind, key))
        row.addWidget(self.layer)
        self.subtract = QCheckBox("Subtract polygon")
        row.addWidget(self.subtract)
        self.finish = QPushButton("Finish polygon")
        self.empty = QPushButton("Mark empty")
        for button, action in (
            (self.finish, self.finish_polygon),
            (self.empty, self.mark_empty),
            (QPushButton("Undo"), self.undo),
        ):
            button.clicked.connect(action)
            row.addWidget(button)
        layout.addLayout(row)

        self.view = AnnotationView(image)
        layout.addWidget(self.view, stretch=1)
        self.status = QLabel()
        layout.addWidget(self.status)
        actions = QHBoxLayout()
        fit = QPushButton("Fit image")
        fit.clicked.connect(self.view.fit_image)
        actions.addWidget(fit)
        actions.addStretch(1)
        save = QPushButton("Save annotations")
        save.clicked.connect(self.save)
        actions.addWidget(save)
        layout.addLayout(actions)

        self.layer.currentIndexChanged.connect(self.refresh)
        self.view.clicked_pixel.connect(self.add_pixel)
        self.refresh()
        QTimer.singleShot(0, self.view.fit_image)

    def refresh(self) -> None:
        kind, key = self.layer.currentData()
        polygon = kind == "region"
        self.subtract.setEnabled(polygon)
        self.finish.setEnabled(polygon)
        self.empty.setEnabled(polygon)
        self.view.draw_annotations(
            self.annotation.polygons.get(key, []) if polygon else [],
            self.drafts.get(key, []) if polygon else [],
            self.annotation.points.get(key) if not polygon else None,
        )
        if polygon:
            completed = len(self.annotation.polygons.get(key, []))
            state = (
                "Reviewed empty"
                if key in self.annotation.empty_regions
                else f"{completed} polygons"
            )
            self.status.setText(f"Click vertices, then Finish polygon. {state}. Scroll to zoom.")
        else:
            self.status.setText("Click the landmark to place or replace it. Scroll to zoom.")

    def add_pixel(self, x: int, y: int) -> None:
        kind, key = self.layer.currentData()
        if kind == "region":
            self.drafts.setdefault(key, []).append((x, y))
        else:
            self.annotation.points[key] = (x, y)
        self.refresh()

    def finish_polygon(self) -> None:
        _, key = self.layer.currentData()
        vertices = self.drafts.get(key, [])
        if len(set(vertices)) < 3 or cv2.contourArea(np.array(vertices, dtype=np.int32)) == 0:
            self.status.setText("Add at least three distinct vertices that enclose an area.")
            return
        polygons = self.annotation.polygons.setdefault(key, [])
        if self.subtract.isChecked() and not polygons:
            self.status.setText("Draw an additive polygon before subtracting a hole.")
            return
        self.annotation.empty_regions.discard(key)
        polygons.append((self.subtract.isChecked(), self.drafts.pop(key)))
        self.refresh()

    def mark_empty(self) -> None:
        _, key = self.layer.currentData()
        if self.annotation.polygons.get(key) or self.drafts.get(key):
            self.status.setText(
                "Undo existing polygons and draft points before marking this region empty."
            )
            return
        self.annotation.empty_regions.add(key)
        self.refresh()

    def undo(self) -> None:
        kind, key = self.layer.currentData()
        if kind == "point":
            self.annotation.points.pop(key, None)
        elif self.drafts.get(key):
            self.drafts[key].pop()
        elif self.annotation.polygons.get(key):
            self.annotation.polygons[key].pop()
        else:
            self.annotation.empty_regions.discard(key)
        self.refresh()

    def save(self) -> None:
        if any(self.drafts.values()):
            self.status.setText("Finish or undo the open polygons before saving.")
            return
        try:
            manifest = self.annotation.save(
                self.output,
                image_name=self.input_path.name,
                image_sha256=self.image_sha256,
                max_dimension=self.max_dimension,
                annotator=self.annotator.text(),
                source_and_permission=self.permission.text(),
            )
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Could not save annotations", str(exc))
        else:
            self.status.setText(f"Saved {manifest}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-dimension", type=int, default=800)
    args = parser.parse_args()
    if not args.image.is_file() or args.max_dimension <= 0:
        parser.error("Select an existing image and a positive maximum dimension.")
    if args.output_dir.exists():
        parser.error("Select a new output directory to preserve existing annotations.")
    image = load_image(args.image, max_dimension=args.max_dimension)
    app = QApplication([])
    window = AnnotationWindow(image, args.image, args.output_dir, args.max_dimension)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
