"""Still Studio widgets mapped to the accepted recipe and geometry contracts."""

from __future__ import annotations

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from dsp_facial_studio.effects.advanced_age import AdvancedAgeParams
from dsp_facial_studio.effects.age import SkinEffect, SkinTextureParams
from dsp_facial_studio.effects.catalog import (
    GLASSES_PRESETS,
    PRESETS,
    get_glasses_preset,
    get_preset,
)
from dsp_facial_studio.effects.composition import EffectRecipe, TintPresetRef
from dsp_facial_studio.effects.expressions import GeometricEffect, GeometryParams
from dsp_facial_studio.effects.glasses import GlassesSettings
from dsp_facial_studio.effects.metrics import CHANGE_THRESHOLD, Metric, QualityMeasurements
from dsp_facial_studio.studio_theme import StudioCheckBox
from dsp_facial_studio.studio_worker import GeometryChoice, Point
from dsp_facial_studio.vision.compute import ExecutionSummary
from dsp_facial_studio.vision.contracts import CANONICAL_LANDMARK_NAMES, clip_bbox_to_image

PROVIDER_LABELS = {
    "classical_haar": "Classical Haar",
    "manual": "Manual geometry",
    "onnx_landmarker": "ONNX geometry",
    "classical_parts": "Classical Haar + image parts",
}
EXPRESSION_OPTIONS = [
    (label, effect)
    for label, effect in zip(
        ("Neutral", "Smile", "Sad", "Angry", "Surprise"), tuple(GeometricEffect)[:5], strict=True
    )
]


def combo(options) -> QComboBox:
    control = QComboBox()
    for label, value in options:
        control.addItem(label, value)
    return control


def note(text: str) -> QLabel:
    label = QLabel(text)
    label.setProperty("role", "secondary")
    label.setWordWrap(True)
    return label


def show_execution(label: QLabel, summary: ExecutionSummary | None) -> None:
    """Show the accepted result's provenance and leave complete reasons in its tooltip."""
    label.setTextFormat(Qt.TextFormat.PlainText)
    if summary is None:
        label.clear()
        label.setToolTip("")
        return
    geometry = PROVIDER_LABELS.get(summary.geometry, summary.geometry) or "—"
    requested_geometry = PROVIDER_LABELS.get(summary.geometry_requested, summary.geometry_requested)
    selection = f"Requested {requested_geometry} / {summary.compute_requested.upper()}"
    if summary.eyewear_requested:
        selection += f" · Eyewear {summary.eyewear_requested.upper()}"
    backends = tuple(dict.fromkeys(item.primary for item in summary.inference))
    actual = f"Actual {geometry} / {' + '.join(backends) if backends else 'CPU DSP'}"
    details = (summary.segmentation or "Masks —", *summary.renderers)
    fallbacks = tuple(item.fallback for item in summary.inference if item.fallback)
    reasons = tuple(dict.fromkeys((*fallbacks, *summary.reasons)))
    detail = " · ".join((actual, *details))
    hint = " · See backend diagnostics" if reasons else ""
    label.setText(f"{selection}\n{detail}{hint}")
    models = tuple(f"{item.model}: {', '.join(item.providers)}" for item in summary.inference)
    device = (f"OpenGL device · {summary.gl_device}",) if summary.gl_device else ()
    label.setToolTip("\n".join((selection, detail, *device, *models, *reasons)))


class ValueSlider(QWidget):
    changed = Signal()

    def __init__(
        self, name: str, low: int, high: int, default: int, *, unit: str = "%", divisor: int = 1
    ) -> None:
        super().__init__()
        self._unit, self._divisor = unit, divisor
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setAccessibleName(name)
        self.slider.setRange(low, high)
        self.slider.setValue(default)
        self.value_label = QLabel()
        self.value_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.value_label.setMinimumWidth(47)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.slider, 1)
        layout.addWidget(self.value_label)
        self.slider.valueChanged.connect(self._refresh)
        self._refresh(default)

    @property
    def fraction(self) -> float:
        return self.slider.value() / 100

    def _refresh(self, value: int) -> None:
        digits = len(str(self._divisor)) - 1
        self.value_label.setText(f"{value / self._divisor:.{digits}f}{self._unit}")
        self.changed.emit()


class ControlCard(QFrame):
    changed = Signal()

    def __init__(self, heading: str) -> None:
        super().__init__()
        self.setProperty("surface", "card")
        layout = QVBoxLayout(self)
        title = QLabel(heading)
        title.setProperty("role", "section")
        layout.addWidget(title)
        self.form = QFormLayout()
        self.form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        layout.addLayout(self.form)

    def add(self, label: str, widget: QWidget) -> None:
        if isinstance(widget, (QComboBox, QCheckBox)):
            signal = widget.currentIndexChanged if isinstance(widget, QComboBox) else widget.toggled
            signal.connect(self.changed)
        elif isinstance(widget, ValueSlider):
            widget.changed.connect(self.changed)
        if label:
            focus = widget.slider if isinstance(widget, ValueSlider) else widget
            focus.setAccessibleName(focus.accessibleName() or label)
            label_widget = QLabel(label)
            label_widget.setBuddy(focus)
            self.form.addRow(label_widget, widget)
        else:
            self.form.addRow(widget)

    def reset_button(self, reset) -> None:
        button = QPushButton("Reset effect")
        button.clicked.connect(reset)
        self.form.addRow(button)


class QualityCard(ControlCard):
    def __init__(self) -> None:
        super().__init__("Scientific quality metrics")
        self.calculate = QPushButton("Calculate metrics")
        self.export = QPushButton("Save metrics JSON…")
        self.message = note("Calculate for the current comparison.")
        self.region = note("")
        self.counts = note("")
        self.values = {
            name: note("—")
            for name in ("Changed pixels", "PSNR", "MSE", "Face SSIM", "Face correlation")
        }
        self.add("", self.calculate)
        self.add("", self.message)
        for name, label in self.values.items():
            self.add(name, label)
        self.add("", self.counts)
        self.add("", self.region)
        self.add(
            "",
            note(
                f"Working sRGB · max channel difference > {CHANGE_THRESHOLD:.2f}. "
                "Both images are measured at the same coordinates."
            ),
        )
        self.add("", self.export)

    def show_metrics(
        self,
        report: QualityMeasurements | None,
        message: str = "Calculate for the current comparison.",
    ) -> None:
        self.message.setText(message)
        if report is None:
            for label in self.values.values():
                label.setText("—")
            self.region.clear()
            self.counts.clear()
            return
        region = report.face_region
        ratio = report.changed_pixel_ratio
        h, w = report.working_shape_hw
        self.values["Changed pixels"].setText(
            f"{ratio.value:.2%} ({report.changed_pixel_count:,} / {ratio.sample_count:,})"
        )
        for name, metric, spec in (
            ("PSNR", report.psnr, ".2f"),
            ("MSE", report.mse, ".6g"),
            ("Face SSIM", report.face_ssim, ".5f"),
            ("Face correlation", report.face_correlation, ".5f"),
        ):
            self.values[name].setText(self._metric_text(metric, spec))
        self.counts.setText(
            f"Exact float changes {report.exact_changed_pixel_count:,} · "
            f"RGB8 changes {report.rgb8_changed_pixel_count:,} (before encoding)"
        )
        self.region.setText(f"Original and edited {w} × {h} working pixels.")
        if region.bounds_xyxy:
            x0, y0, x1, y1 = region.bounds_xyxy
            provider = PROVIDER_LABELS.get(region.geometry_provider, region.geometry_provider)
            self.region.setText(
                f"{self.region.text()}\nFace [{x0},{x1}) × [{y0},{y1}) · "
                f"{region.pixel_count:,} pixels · {provider}"
            )

    @staticmethod
    def _metric_text(metric: Metric, spec: str) -> str:
        if metric.status == "positive_infinity":
            return "∞ dB (exact match)"
        if metric.value is None:
            return {
                "zero_variance": "Undefined · flat face crop",
                "missing_geometry": "Unavailable · no source face",
                "invalid_geometry": "Unavailable · invalid source face",
                "empty_roi": "Unavailable · empty face crop",
                "insufficient_roi": "Unavailable · needs an 11 × 11 face crop",
            }[metric.status]
        return f"{metric.value:{spec}}{' dB' if metric.units == 'dB' else ''}"


class PresetCard(ControlCard):
    def __init__(self, name: str, key: str) -> None:
        super().__init__(name)
        self.key = key
        self.enabled = StudioCheckBox(f"Enable {name.lower()}")
        self.selection = combo(
            (preset.display_name, preset.identifier)
            for preset in (GLASSES_PRESETS if key == "glasses" else PRESETS)
            if key == "glasses" or preset.effect_type == key
        )
        self.amount = ValueSlider(f"{name} intensity" if key != "glasses" else "Opacity", 0, 100, 0)
        self.scale = (
            ValueSlider("Glasses scale", 80, 120, 100, unit="×", divisor=100)
            if key == "glasses"
            else None
        )
        self.selection.currentIndexChanged.connect(self._preset_changed)
        self.add("", self.enabled)
        # Only the preset handler emits after applying the matching defaults.
        self.selection.setAccessibleName(f"{name} preset")
        self.form.addRow("Style" if self.scale else "Shade", self.selection)
        self.add("Opacity" if self.scale else "Intensity", self.amount)
        if self.scale is not None:
            self.add("Scale", self.scale)
        if key == "hair_tint":
            self.add("", note("Tint preserves luminance. Dark hair has limited color headroom."))
        self.reset_button(self.reset)
        self.reset()

    def _preset_changed(self) -> None:
        identifier = self.selection.currentData()
        with QSignalBlocker(self):
            if self.scale is not None:
                preset = get_glasses_preset(identifier)
                self.amount.slider.setValue(round(preset.default_opacity * 100))
                self.scale.slider.setRange(*(round(x * 100) for x in preset.scale_range))
                self.scale.slider.setValue(round(preset.default_scale * 100))
            else:
                self.amount.slider.setValue(round(get_preset(identifier).default_intensity * 100))
        self.changed.emit()

    def reset(self) -> None:
        with QSignalBlocker(self):
            self.enabled.setChecked(False)
            self.selection.setCurrentIndex(0)
            self._preset_changed()
        self.changed.emit()

    def value(self) -> TintPresetRef | GlassesSettings | None:
        if not self.enabled.isChecked():
            return None
        identifier = self.selection.currentData()
        if self.scale is not None:
            return GlassesSettings(identifier, self.amount.fraction, self.scale.fraction)
        return TintPresetRef(identifier, self.amount.fraction)

    def apply_value(self, value: TintPresetRef | GlassesSettings) -> None:
        """Restore settings represented by this card's integral percentage controls."""
        with QSignalBlocker(self):
            if isinstance(value, GlassesSettings):
                self.selection.setCurrentIndex(self.selection.findData(value.preset_id))
                self.amount.slider.setValue(round(value.opacity * 100))
                self.scale.slider.setValue(round(value.scale * 100))
            else:
                self.selection.setCurrentIndex(self.selection.findData(value.identifier))
                self.amount.slider.setValue(round(value.intensity * 100))
            self.enabled.setChecked(True)


class SkinCard(ControlCard):
    def __init__(self) -> None:
        super().__init__("Skin texture")
        self.mode = combo(
            (("Off", None), ("Aging", SkinEffect.AGING), ("Rejuvenation", SkinEffect.REJUVENATION))
        )
        self.strength = ValueSlider("Skin intensity", 0, 100, 50)
        self.fine = ValueSlider("Fine detail gain", 35, 170, 100, unit="×", divisor=100)
        self.medium = ValueSlider("Medium detail gain", 65, 140, 100, unit="×", divisor=100)
        self.tone = ValueSlider("Tone lift (linear luminance)", 0, 25, 0, unit="", divisor=1000)
        self.mode.currentIndexChanged.connect(self._mode_changed)
        self.mode.setAccessibleName("Skin mode")
        self.form.addRow("Mode", self.mode)
        for label, slider in (
            ("Intensity", self.strength),
            ("Fine detail", self.fine),
            ("Medium detail", self.medium),
            ("Tone lift", self.tone),
        ):
            self.add(label, slider)
        self.add("", note("Illustrative texture and tone changes."))
        self.reset_button(self.reset)
        self._mode_changed()

    def _mode_changed(self) -> None:
        mode = self.mode.currentData()
        aging = mode == SkinEffect.AGING
        with QSignalBlocker(self):
            self.fine.slider.setRange(*((100, 170) if aging else (35, 100)))
            self.medium.slider.setRange(*((100, 140) if aging else (65, 100)))
            self.fine.slider.setValue(135 if aging else 55)
            self.medium.slider.setValue(118 if aging else 82)
            self.tone.slider.setValue(0)
            for slider in (self.strength, self.fine, self.medium, self.tone):
                slider.setEnabled(mode is not None and (slider is not self.tone or not aging))
        self.changed.emit()

    def reset(self) -> None:
        with QSignalBlocker(self):
            self.mode.setCurrentIndex(0)
            self.strength.slider.setValue(50)
            self._mode_changed()
        self.changed.emit()

    def value(self) -> SkinTextureParams | None:
        mode = self.mode.currentData()
        if mode is None:
            return None
        return SkinTextureParams(
            mode,
            self.strength.fraction,
            self.fine.fraction,
            self.medium.fraction,
            self.tone.slider.value() / 1000,
        )


class AgeCard(ControlCard):
    def __init__(self, mode: QComboBox) -> None:
        super().__init__("Illustrative aging and rejuvenation")
        self.mode = mode
        self.add(
            "", note("Wrinkles use skin masks. Graying uses hair masks. Shape uses face geometry.")
        )
        self.wrinkles = self._component("Wrinkles", 45)
        self.hair_gray = self._component("Hair graying", 55)
        self.shape = self._component("Age-specific shape", 50)
        mode.currentIndexChanged.connect(self.reset)
        self.reset()

    def _component(
        self, name: str, initial: int
    ) -> tuple[StudioCheckBox, ValueSlider, QPushButton, int]:
        toggle = StudioCheckBox(name)
        slider = ValueSlider(f"{name} intensity", 0, 100, initial)
        reset = QPushButton("Reset")
        reset.setAccessibleName(f"Reset {name.lower()}")
        self.add("", toggle)
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(slider, 1)
        layout.addWidget(reset)
        self.add("", row)
        slider.changed.connect(self.changed)
        toggle.toggled.connect(slider.setEnabled)

        def restore() -> None:
            with QSignalBlocker(self):
                toggle.setChecked(False)
                slider.setEnabled(False)
                slider.slider.setValue(initial)
            self.changed.emit()

        reset.clicked.connect(restore)
        return toggle, slider, reset, initial

    def reset(self) -> None:
        mode = self.mode.currentData()
        self._configured_mode = mode
        with QSignalBlocker(self):
            for index, (toggle, slider, reset, initial) in enumerate(
                (self.wrinkles, self.hair_gray, self.shape)
            ):
                available = mode == SkinEffect.AGING or (
                    index == 2 and mode == SkinEffect.REJUVENATION
                )
                toggle.setChecked(False)
                toggle.setEnabled(available)
                slider.setEnabled(False)
                slider.slider.setValue(initial)
                reset.setEnabled(available)
        self.changed.emit()

    def value(self) -> AdvancedAgeParams | None:
        mode = self.mode.currentData()
        if mode is None or mode != self._configured_mode:
            return None
        gray, wrinkles = 0.0, 0.0
        if mode == SkinEffect.AGING:
            wrinkles = self.wrinkles[1].fraction if self.wrinkles[0].isChecked() else 0.0
            gray = self.hair_gray[1].fraction if self.hair_gray[0].isChecked() else 0.0
        geometry = self.shape[1].fraction if self.shape[0].isChecked() else 0.0
        return (
            AdvancedAgeParams(mode, wrinkles, gray, geometry)
            if wrinkles or gray or geometry
            else None
        )


class ExpressionCard(ControlCard):
    def __init__(self) -> None:
        super().__init__("Expression")
        self.mode = combo(EXPRESSION_OPTIONS)
        self.amount = ValueSlider("Expression intensity", 0, 100, 50)
        self.brow = ValueSlider("Brow raise", 0, 100, 0)
        self.add("Expression", self.mode)
        self.add("Intensity", self.amount)
        self.add("Brow raise", self.brow)
        self.reset_button(self.reset)

    def reset(self) -> None:
        with QSignalBlocker(self):
            self.mode.setCurrentIndex(0)
            self.amount.slider.setValue(50)
            self.brow.slider.setValue(0)
        self.changed.emit()

    def value(self) -> tuple[GeometryParams, ...]:
        effect = self.mode.currentData()
        effects = []
        if effect != GeometricEffect.NEUTRAL:
            effects.append(GeometryParams(effect, self.amount.fraction))
        if self.brow.fraction:
            effects.append(GeometryParams(GeometricEffect.BROW_RAISE, self.brow.fraction))
        return tuple(effects)


class ShapeCard(ControlCard):
    def __init__(self) -> None:
        super().__init__("Face shape")
        self.eyes = ValueSlider("Eye size, negative reduces, positive enlarges", -100, 100, 0)
        self.slim = ValueSlider("Face slimming", 0, 100, 0)
        self.add("Eye size", self.eyes)
        self.add("Slimming", self.slim)
        self.add("", note("Negative values reduce eye size. Positive values enlarge."))
        self.reset_button(self.reset)

    def reset(self) -> None:
        with QSignalBlocker(self):
            self.eyes.slider.setValue(0)
            self.slim.slider.setValue(0)
        self.changed.emit()

    def value(self) -> tuple[GeometryParams, ...]:
        eyes, slim = self.eyes.fraction, self.slim.fraction
        effects = []
        if eyes:
            mode = GeometricEffect.EYE_ENLARGE if eyes > 0 else GeometricEffect.EYE_REDUCE
            effects.append(GeometryParams(mode, abs(eyes)))
        if slim:
            effects.append(GeometryParams(GeometricEffect.FACE_SLIM, slim))
        return tuple(effects)


class EffectControls:
    """The workspace publishes this widget snapshot as one immutable recipe."""

    def __init__(self) -> None:
        self.lipstick = PresetCard("Lipstick", "lipstick")
        self.eyeshadow = PresetCard("Eyeshadow", "eyeshadow")
        self.blush = PresetCard("Blush", "blush")
        self.skin = SkinCard()
        self.age = AgeCard(self.skin.mode)
        self.hair = PresetCard("Hair tint", "hair_tint")
        self.expression = ExpressionCard()
        self.shape = ShapeCard()
        self.glasses = PresetCard("Glasses", "glasses")

    @property
    def pages(self) -> tuple[tuple[str, tuple[ControlCard, ...]], ...]:
        return (
            ("Makeup", (self.lipstick, self.eyeshadow, self.blush)),
            ("Skin texture", (self.skin, self.age)),
            ("Hair tint", (self.hair,)),
            ("Expression", (self.expression,)),
            ("Face shape", (self.shape,)),
            ("Glasses", (self.glasses,)),
        )

    def recipe(self) -> EffectRecipe:
        return EffectRecipe(
            skin=self.skin.value(),
            hair_tint=self.hair.value(),
            lipstick=self.lipstick.value(),
            eyeshadow=self.eyeshadow.value(),
            blush=self.blush.value(),
            geometry=self.expression.value() + self.shape.value(),
            glasses=self.glasses.value(),
            age=self.age.value(),
        )

    def reset(self) -> None:
        for _, cards in self.pages:
            for card in cards:
                with QSignalBlocker(card):
                    card.reset()


class GeometryCard(ControlCard):
    apply_requested = Signal()
    overlay_changed = Signal(bool)
    picking_changed = Signal(bool)
    corner_changed = Signal(object)

    def __init__(self, *, enable_onnx: bool) -> None:
        super().__init__("Geometry source")
        self.provider = combo(
            (label, key)
            for key, label in PROVIDER_LABELS.items()
            if enable_onnx or key != "onnx_landmarker"
        )
        self.box = QLineEdit()
        self.box.setPlaceholderText("x, y, width, height")
        self.anchor = combo(
            (key.replace("_", " ").capitalize(), key) for key in CANONICAL_LANDMARK_NAMES
        )
        self.point = QLineEdit()
        self.point.setPlaceholderText("x, y")
        self._draft_points: dict[str, str] = {}
        self._anchor_name = self.anchor.currentData()
        self.anchor.currentIndexChanged.connect(self._switch_anchor)
        self.overlay = StudioCheckBox("Show box and anchors")
        self.overlay.toggled.connect(self.overlay_changed)
        self.pick = StudioCheckBox("Pick an anchor")
        self.pick_box = StudioCheckBox("Pick face box corners")
        self._first_corner: Point | None = None
        self.pick.toggled.connect(self._pick_anchor_toggled)
        self.pick_box.toggled.connect(self._pick_box_toggled)
        self.provenance = note("Detected · blue    Estimated · amber    Manual · mint")
        self.add("Provider", self.provider)
        self.add("Face box", self.box)
        self.add("Anchor", self.anchor)
        self.add("Position", self.point)
        self.add("", self.pick_box)
        self.add("", self.pick)
        self.add("", self.overlay)
        self.add("", self.provenance)
        self.pick_feedback = note("")
        self._update_pick_feedback()
        self.add("", self.pick_feedback)
        apply = QPushButton("Apply and analyze")
        apply.clicked.connect(self.apply_requested)
        self.form.addRow(apply)

    def _switch_anchor(self) -> None:
        self._draft_points[self._anchor_name] = self.point.text()
        self._anchor_name = self.anchor.currentData()
        self.point.setText(self._draft_points.get(self._anchor_name, ""))

    def reset(self) -> None:
        self.provider.setCurrentIndex(0)
        self.box.clear()
        self.point.clear()
        self._draft_points.clear()
        self.cancel_picking()

    def cancel_picking(self) -> None:
        self.pick.setChecked(False)
        self.pick_box.setChecked(False)

    def _pick_anchor_toggled(self, active: bool) -> None:
        if active:
            self.pick_box.setChecked(False)
        self.picking_changed.emit(active or self.pick_box.isChecked())
        self._update_pick_feedback()

    def _pick_box_toggled(self, active: bool) -> None:
        self._first_corner = None
        if active:
            self.pick.setChecked(False)
        self.corner_changed.emit(None)
        self.picking_changed.emit(active or self.pick.isChecked())
        self._update_pick_feedback()

    def _update_pick_feedback(self) -> None:
        if self._first_corner is not None:
            text = "First corner marked. Pick the opposite corner in the original."
        elif self.pick_box.isChecked():
            text = "Pick the first face-box corner in the original."
        elif self.pick.isChecked():
            text = "Pick the selected anchor in the original."
        else:
            text = (
                "Enter working pixels or pick points in the original. Blank anchors use estimates."
            )
        self.pick_feedback.setText(text)

    def picked(self, x: float, y: float) -> None:
        self.provider.setCurrentIndex(self.provider.findData("manual"))
        if self.pick_box.isChecked():
            if self._first_corner is None:
                self._first_corner = (x, y)
                self.corner_changed.emit(self._first_corner)
                self._update_pick_feedback()
                return
            x0, y0 = self._first_corner
            self.box.setText(
                f"{min(x0, x):.1f}, {min(y0, y):.1f}, {abs(x0 - x):.1f}, {abs(y0 - y):.1f}"
            )
            self.pick_box.setChecked(False)
        elif self.pick.isChecked():
            self.point.setText(f"{x:.1f}, {y:.1f}")
            self.pick.setChecked(False)

    @staticmethod
    def _numbers(text: str, count: int, label: str) -> tuple[float, ...]:
        try:
            values = tuple(float(piece.strip()) for piece in text.split(","))
        except ValueError as exc:
            raise ValueError(f"{label} needs {count} comma-separated numbers.") from exc
        if len(values) != count:
            raise ValueError(f"{label} needs {count} comma-separated numbers.")
        return values

    def choice(self, shape: tuple[int, int]) -> GeometryChoice:
        provider = self.provider.currentData()
        if provider != "manual":
            return GeometryChoice(provider)
        h, w = shape
        if not self.box.text().strip():
            raise ValueError("Enter a manual face box in working-image coordinates.")
        box = clip_bbox_to_image(self._numbers(self.box.text(), 4, "Face box"), h, w)
        self._draft_points[self._anchor_name] = self.point.text()
        points: dict[str, Point] = {}
        for name, text in self._draft_points.items():
            if text.strip():
                x, y = self._numbers(text, 2, name.replace("_", " "))
                if not (0 <= x < w and 0 <= y < h):
                    raise ValueError(
                        f"{name.replace('_', ' ').capitalize()} is outside the working image."
                    )
                points[name] = (x, y)
        return GeometryChoice(provider, box, tuple(sorted(points.items())))
