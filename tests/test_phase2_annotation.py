"""Exercise manual annotation with synthetic inputs and no provider results."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from dsp_facial_studio.annotation import LANDMARKS, REGIONS, Annotation, AnnotationWindow


def test_local_annotation_controls_export_independent_regions_and_points(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    image = np.zeros((80, 110, 3), dtype=np.float32)
    input_path = tmp_path / "synthetic.png"
    assert cv2.imwrite(str(input_path), np.uint8(image))
    output = tmp_path / "labels"
    window = AnnotationWindow(image, input_path, output, max_dimension=800)
    window.show()
    app.processEvents()
    try:
        assert not window.annotation.polygons and not window.annotation.points
        window.annotator.setText("QA fixture")
        window.permission.setText("Synthetic unit-test image")

        def polygon(region, vertices, *, subtract=False):
            window.layer.setCurrentText(REGIONS[region])
            window.subtract.setChecked(subtract)
            for point in vertices:
                window.add_pixel(*point)
            window.finish.click()

        polygon("outer_lips", [(30, 40), (61, 40), (61, 60), (30, 60)])
        polygon("inner_mouth_exclusion", [(36, 45), (53, 45), (53, 53), (36, 53)])
        polygon("face_oval", [(10, 10), (85, 10), (85, 70), (10, 70)])
        polygon("hair", [(5, 5), (91, 5), (91, 30), (5, 30)])
        polygon("hair", [(22, 12), (70, 12), (70, 29), (22, 29)], subtract=True)
        polygon("background", [(95, 0), (109, 0), (109, 79), (95, 79)])
        for name, point in {
            "left_eye_center": (30, 25),
            "right_eye_center": (62, 25),
            "chin": (46, 69),
        }.items():
            window.layer.setCurrentText(LANDMARKS[name])
            window.add_pixel(*point)

        window.save()
        manifest = json.loads((output / "annotations.json").read_text(encoding="utf-8"))
        assert manifest["image_shape_hw"] == [80, 110]
        assert manifest["image_sha256"] == hashlib.sha256(input_path.read_bytes()).hexdigest()
        assert manifest["provenance"]["source_and_permission"] == "Synthetic unit-test image"
        assert manifest["landmarks"]["chin"] == [46, 69]
        assert manifest["polygons"]["hair"][1]["operation"] == "subtract"
        assert set(manifest["masks"]) == {
            "outer_lips",
            "inner_mouth_exclusion",
            "face_oval",
            "hair",
        }
        assert set(manifest["auxiliary_masks"]) == {
            "inner_mouth",
            "background",
            "outer_lip_contour",
        }
        lip = cv2.imread(str(output / manifest["masks"]["outer_lips"]), cv2.IMREAD_GRAYSCALE)
        hair = cv2.imread(str(output / manifest["masks"]["hair"]), cv2.IMREAD_GRAYSCALE)
        background = cv2.imread(str(output / "background.png"), cv2.IMREAD_GRAYSCALE)
        assert lip[41, 31] == 255 and lip[49, 45] == 0
        assert hair[9, 10] == 255 and hair[20, 25] == 0
        assert background[45, 104] == 255 and background[45, 10] == 0
        assert not (output / input_path.name).exists()
    finally:
        window.close()
        app.processEvents()


def test_outer_lip_and_reviewed_empty_are_distinguished(tmp_path: Path) -> None:
    annotation = Annotation((24, 30), polygons={"outer_lips": [(False, [(3, 6), (9, 6), (7, 12)])]})

    def save(name):
        path = annotation.save(
            tmp_path / name,
            image_name="synthetic.png",
            image_sha256="0" * 64,
            max_dimension=800,
            annotator="QA fixture",
            source_and_permission="Synthetic unit-test image",
        )
        return json.loads(path.read_text(encoding="utf-8"))

    assert "outer_lips" not in save("partial")["masks"]
    annotation.empty_regions.add("inner_mouth_exclusion")
    reviewed = save("reviewed")
    assert "outer_lips" in reviewed["masks"]
    assert reviewed["reviewed_empty_regions"] == ["inner_mouth_exclusion"]
