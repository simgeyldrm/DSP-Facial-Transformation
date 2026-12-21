"""MediaPipe hair perception with source-space DSP refinement."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from dsp_facial_studio.core.hair_matting import color_matte, continue_strands
from dsp_facial_studio.core.image_io import validate_image
from dsp_facial_studio.vision.compute import DEFAULT_COMPUTE, ComputeConfig, ModelSession
from dsp_facial_studio.vision.contracts import FaceGeometry, SegmentationMasks
from dsp_facial_studio.vision.hair_segmenter import HairSegmenter, hair_probability
from dsp_facial_studio.vision.model_registry import (
    ModelIntegrityError,
    ModelSpec,
    default_model_dir,
    verify_model_file,
)
from dsp_facial_studio.vision.onnx_provider import OptionalProviderUnavailableError
from dsp_facial_studio.vision.segmentation import ClassicalSegmentationProvider

REFERENCE = ModelSpec(
    key="selfie_multiclass_reference",
    version="c7b7e9e0",
    filename="selfie_multiclass_256x256.tflite",
    url=(
        "https://huggingface.co/litert-community/MediaPipe-ImageSegmenter-Selfie-Multiclass/"
        "resolve/c7b7e9e0f1e73c10a12114379077b5257e60c25c/selfie_multiclass_256x256.tflite"
    ),
    publisher="Google MediaPipe / LiteRT Community",
    license_name="Apache License 2.0",
    source_repo="https://huggingface.co/litert-community/MediaPipe-ImageSegmenter-Selfie-Multiclass",
    expected_bytes=16_371_837,
    sha256="c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0",
)
EXPORT = ModelSpec(
    key="selfie_multiclass_onnx",
    version="6db8421a",
    filename="selfie_multiclass_256x256.onnx",
    url=(
        "https://huggingface.co/senty-au/selfie_multiclass_256x256-ONNX/"
        "resolve/6db8421a7150ac20558f2c24675078eb3a1a04d0/onnx/model.onnx"
    ),
    publisher="Google MediaPipe (weights) / senty-au (ONNX conversion)",
    license_name="Apache License 2.0",
    source_repo="https://huggingface.co/senty-au/selfie_multiclass_256x256-ONNX",
    expected_bytes=16_454_560,
    sha256="35ec1ecd9ee7f85073c99c00020b7f6751b69506eeacf683bc8665f6117f85b0",
)

CLASSES = ("background", "hair", "body_skin", "face_skin", "clothes", "others")
INPUT_SHAPE = (1, 256, 256, 3)
OUTPUT_SHAPE = (1, 256, 256, len(CLASSES))
_PROVIDER_FAILURES = (OptionalProviderUnavailableError, ModelIntegrityError, OSError, cv2.error)


def model_input(image: np.ndarray) -> np.ndarray:
    """Resize source RGB to the reference NHWC input and normalize to [-1, 1]."""
    validate_image(image, allow_gray=False, require_unit_range=True)
    resized = cv2.resize(image.astype(np.float32, copy=False), (256, 256))
    return (2.0 * resized - 1.0)[None]


def class_probabilities(logits: np.ndarray) -> np.ndarray:
    """Apply per-pixel softmax to the verified export's raw logits."""
    if logits.shape != OUTPUT_SHAPE or logits.dtype != np.float32 or not np.isfinite(logits).all():
        raise OptionalProviderUnavailableError("Invalid multiclass segmentation output.")
    weights = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return weights / weights.sum(axis=-1, keepdims=True)


class SelfieMulticlass:
    """Own a verified ONNX session on the caller's serialized processing lane."""

    def __init__(
        self, model_dir: Path | None = None, *, compute: ComputeConfig = DEFAULT_COMPUTE
    ) -> None:
        path = (model_dir or default_model_dir()) / EXPORT.filename
        verify_model_file(path, EXPORT)
        try:
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            options.inter_op_num_threads = 1
            # This validated graph carries a deprecated but supported Resize attribute.
            options.log_severity_level = 3
            session = ModelSession(path, options, compute)
            (input_tensor,) = session.session.get_inputs()
            (output_tensor,) = session.session.get_outputs()
            if (
                tuple(input_tensor.shape) != INPUT_SHAPE
                or tuple(output_tensor.shape) != OUTPUT_SHAPE
                or input_tensor.type != "tensor(float)"
                or output_tensor.type != "tensor(float)"
            ):
                raise ValueError("Unexpected multiclass tensor signature.")
        except Exception as exc:
            raise OptionalProviderUnavailableError(
                f"Multiclass ONNX startup failed: {exc}"
            ) from exc
        self._session = session
        self._input_name = input_tensor.name

    @property
    def execution(self):
        return self._session.execution

    def logits(self, image: np.ndarray) -> np.ndarray:
        tensor = model_input(image)
        try:
            return self._session.run(None, {self._input_name: tensor})[0]
        except Exception as exc:
            raise OptionalProviderUnavailableError(
                f"Multiclass ONNX inference failed: {exc}"
            ) from exc


@dataclass(frozen=True)
class HairCoverage:
    alpha: np.ndarray
    protected_skin: np.ndarray
    protected_background: np.ndarray
    confidence: float
    raw_hair: np.ndarray
    part_protection: np.ndarray
    skin_override: np.ndarray | None = None
    skin_guard: np.ndarray | None = None


def _guided_hair(guide: np.ndarray, probability: np.ndarray) -> np.ndarray:
    """Local linear guided filter with reflected borders and a variance floor."""
    radius = int(np.clip(round(max(guide.shape) / 200), 2, 6))
    kernel = (2 * radius + 1, 2 * radius + 1)

    def mean(values: np.ndarray) -> np.ndarray:
        return cv2.boxFilter(values, -1, kernel, borderType=cv2.BORDER_REFLECT_101)

    mean_g, mean_p = mean(guide), mean(probability)
    variance = np.maximum(mean(guide * guide) - mean_g * mean_g, 0.0)
    slope = (mean(guide * probability) - mean_g * mean_p) / (variance + 0.0025)
    intercept = mean_p - slope * mean_g
    return np.clip(mean(slope) * guide + mean(intercept), 0.0, 1.0)


def _central_part_protection(
    rgb: np.ndarray,
    guide: np.ndarray,
    skin: np.ndarray,
    box: tuple[float, float, float, float],
    *,
    adaptive: bool = False,
) -> np.ndarray:
    """Attenuate a narrow, bright scalp-like ridge tied to the detected hairline."""
    h, w = guide.shape
    x, y, bw, bh = box
    result = np.zeros_like(guide)
    xs = slice(max(0, int(x + 0.39 * bw)), min(w, int(np.ceil(x + 0.61 * bw))))
    ys = slice(max(0, int(y - 0.42 * bh)), min(h, int(np.ceil(y + 0.08 * bh))))
    local = guide[ys, xs]
    if local.shape[0] < 5 or local.shape[1] < 5:
        return result
    width = 2 * max(2, round(0.033 * bw)) + 1
    opened = cv2.morphologyEx(
        local, cv2.MORPH_OPEN, np.ones((1, width), np.uint8), borderType=cv2.BORDER_REFLECT_101
    )
    ridge = local - opened
    local_rgb = rgb[ys, xs]
    warmth = local_rgb[..., 0] - local_rgb[..., 2]
    local_skin = skin[ys, xs]
    reach = max(1, round(0.012 * bw))
    # At small working scales the ridge flanks cannot reliably be separated
    # from neighboring hair. Retain the earlier narrow rule at that scale.
    extend = adaptive and reach >= 2
    floor, light, shoulder_width = (
        (0.027, 0.16, 0.048)
        if extend
        else (0.035, 0.17, 0.085)
        if adaptive
        else (0.065, 0.23, 0.14)
    )
    candidate = (
        (ridge > floor)
        & (local > light)
        & (warmth > 0.012)
        & (warmth < 0.18)
        & (local_skin > 0.015)
    )
    # Bridge small breaks to find components, then restrict protection to
    # the actual ridge pixels in the strongest component near the skin edge.
    linked = cv2.dilate(candidate.astype(np.uint8), np.ones((2 * reach + 1, 3), np.uint8))
    count, labels = cv2.connectedComponents(linked)
    near_skin = cv2.dilate(
        (local_skin > 0.5).astype(np.uint8), np.ones((4 * reach + 1, 2 * reach + 1), np.uint8)
    )
    attached = np.zeros(count, dtype=bool)
    attached[labels[near_skin > 0]] = True
    attached[0] = False
    score = np.bincount(labels[candidate], weights=ridge[candidate], minlength=count)
    score[~attached] = 0.0
    winner = int(score.argmax())
    if score[winner] > 0.0:
        ramp = np.clip((ridge - floor) / shoulder_width, 0.0, 1.0)
        core = np.where(candidate & (labels == winner), ramp * ramp * (3 - 2 * ramp), 0)
        if extend:
            # Cover the flanks of the same illuminated part. Keep the spread
            # local and require source evidence so it does not erase adjacent hair.
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1, 3))
            adjacent = cv2.dilate(core, kernel, borderType=cv2.BORDER_REFLECT_101)
            shoulder = (
                _ramp(ridge, 0.004, floor) * _ramp(local, 0.13, 0.21) * _ramp(warmth, 0.004, 0.028)
            )
            core = np.maximum(core, 0.90 * adjacent * shoulder)
            # A part can widen near the forehead. Recover the warm flanks
            # only near the attached ridge, using a wider horizontal opening
            # to estimate the local hair floor on both sides.
            wide = cv2.morphologyEx(
                local,
                cv2.MORPH_OPEN,
                np.ones((1, 2 * width + 1), np.uint8),
                borderType=cv2.BORDER_REFLECT_101,
            )
            vicinity = cv2.dilate(
                core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (6 * reach + 1, 2 * reach + 1))
            )
            vicinity = cv2.GaussianBlur(vicinity, (0, 0), reach * 0.6)
            # Contrast relative to the hair floor also covers shaded edges.
            contrast = (local - wide) / (local + wide + 0.04)
            shaded = _ramp(contrast, 0.06, 0.28) * _ramp(warmth / (local + 0.04), 0.06, 0.18)
            broad = np.maximum(
                shaded, _ramp(local - wide, 0.025, 0.12) * _ramp(warmth, 0.015, 0.055)
            )
            broad *= (1 - _ramp(warmth, 0.16, 0.23)) * _ramp(local, 0.12, 0.21)
            # At the forehead the part can fill the entire opening. Blend
            # toward its attached skin only for warm, illuminated pixels.
            root = (
                _ramp(local_skin, 0.02, 0.12)
                * _ramp(warmth, 0.035, 0.085)
                * _ramp(local, 0.17, 0.32)
            )
            core = np.maximum(core, vicinity * np.maximum(broad, root))
        # Search limits are not physical edges. Keep the medial ridge intact
        # and taper peripheral response only against internal ROI boundaries.
        if adaptive:
            rows, cols = np.ogrid[ys.start : ys.stop, xs.start : xs.stop]
            # Soften the binary component decision at strand scale before
            # applying the window. Dense scalp cores remain fully protected.
            sigma = max(0.55, reach * 0.22)
            soft = cv2.GaussianBlur(core, (0, 0), sigma)
            core = np.maximum(soft, core * _ramp(soft, 0.35, 0.80))
            feather = max(2, round(0.045 * bw))
            for grid, limits, extent in ((cols, xs, w), (rows, ys, h)):
                if limits.start > 0:
                    core *= _ramp(grid - limits.start, 0, feather)
                if limits.stop < extent:
                    core *= _ramp(limits.stop - 1 - grid, 0, feather)
        result[ys, xs] = core
    return result


def _ramp(values: np.ndarray, low: float, high: float) -> np.ndarray:
    t = np.clip((values - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def _strand_alpha(guide, probability, detail, hair, skin, part):
    """Local two-layer luminance matting, float32 with reflected image borders.

    Only answer uncertain pixels near supported hair. Weak separation, skin
    and the central part fall back continuously to the semantic estimate.
    """
    radius = int(np.clip(round(max(guide.shape) / 95), 4, 16))

    def mean(x):
        return cv2.boxFilter(x, -1, (2 * radius + 1,) * 2, borderType=cv2.BORDER_REFLECT_101)

    fg = _ramp(probability, 0.60, 0.87)
    bg = 1 - _ramp(probability, 0.12, 0.41)
    f, b = mean(fg), mean(bg)
    front = mean(fg * guide) / np.maximum(f, 1.0e-5)
    back = mean(bg * guide) / np.maximum(b, 1.0e-5)
    diff = front - back
    local = np.clip((guide - back) * diff / (diff * diff + 0.001), 0, 1)
    certainty = _ramp(f, 0.025, 0.22) * _ramp(b, 0.025, 0.2) * _ramp(abs(diff), 0.05, 0.23)
    alpha = _ramp(probability, 0.17, 0.81)
    # Recover fine, foreground-coloured filaments and small interior holes.
    # Both network evidence and local foreground support are required.
    band = _ramp(probability, 0.12, 0.38) * (1 - _ramp(probability, 0.68, 0.86))
    safe = (1 - _ramp(skin, 0.035, 0.2)) * (1 - _ramp(part, 0, 0.1))
    interior = _ramp(f, 0.65, 0.94) * _ramp(hair, 0.46, 0.73)
    # Dark strands often border bright specular hair. Only attenuate the
    # background side when the semantic detail plane also favours background.
    correction = local - alpha
    decrease = (1 - _ramp(detail, 0.23, 0.45)) * (1 - _ramp(hair, 0.20, 0.4))
    estimate = alpha + 0.65 * certainty * np.where(
        correction < 0, correction * decrease, correction
    )
    estimate += 0.65 * interior * (1 - estimate)
    support = band * safe * _ramp(detail, 0.16, 0.43)
    return alpha + support * (estimate - alpha)


def _fused_hair(image, probs, detail, box, guided):
    """Continuous model fusion avoids large support flips at a component threshold."""
    h, w = image.shape[:2]
    background, hair, body, face, clothes, others = np.moveaxis(probs, -1, 0)
    skin = body + face
    detail = cv2.resize(detail, (w, h), interpolation=cv2.INTER_LINEAR)
    protected_skin = (skin >= 0.48) & (skin >= hair + 0.13)
    protected_background = (background >= 0.55) & (background >= hair + 0.17)
    probability = 0.35 * hair + 0.65 * detail
    guide = cv2.cvtColor(image.astype(np.float32, copy=False), cv2.COLOR_RGB2GRAY)
    if guided:
        boundary = np.clip((0.79 - probability) / 0.36, 0.0, 1.0)
        probability += boundary * np.clip(
            _guided_hair(guide, probability) - probability, -0.18, 0.18
        )
    x, y, bw, bh = box
    # Single-subject mask. Smooth spatial bounds minimize influence from other
    # heads while leaving room below the face for long hair.
    rows, cols = np.ogrid[:h, :w]
    horizontal = 1 - _ramp(abs(cols - (x + 0.5 * bw)), 1.38 * bw, 2.1 * bw)
    vertical = (1 - _ramp(y - rows, 1.05 * bh, 1.46 * bh)) * (
        1 - _ramp(rows - y, 2.4 * bh, 3.6 * bh)
    )
    context = _ramp(hair, 0.07, 0.35)
    skin_guard = _ramp(skin, 0.25, 0.48) * _ramp(skin - hair, -0.18, 0.13)
    other = np.maximum.reduce((background, clothes, others))
    background_guard = _ramp(other, 0.45, 0.62) * _ramp(other - hair, 0.02, 0.17)
    background_guard = np.maximum(background_guard, protected_background)
    part = _central_part_protection(image, guide, skin, box, adaptive=True)
    base = (
        _strand_alpha(guide, probability, detail, hair, skin, part)
        if guided
        else _ramp(probability, 0.17, 0.81)
    )
    alpha = (
        base
        * context
        * horizontal
        * vertical
        * (1 - skin_guard)
        * (1 - background_guard)
        * (1 - part)
    ).astype(np.float32)
    if guided:
        # A coarse background decision can swallow an isolated strand.
        # Reconsider only supported mixed pixels, never semantic skin.
        linear = np.where(image <= 0.04045, image / 12.92, ((image + 0.055) / 1.055) ** 2.4).astype(
            np.float32
        )
        local, certainty = color_matte(linear, probability)
        evidence = np.maximum(
            _ramp(detail, 0.06, 0.43) * _ramp(hair, 0.025, 0.20),
            _ramp(hair, 0.23, 0.54) * _ramp(detail, 0.04, 0.14),
        )
        safe = (
            (1 - _ramp(skin, 0.07, 0.20))
            * (1 - _ramp(part, 0, 0.1))
            * (1 - _ramp(clothes + others, 0.1, 0.4))
        )
        recover = local * certainty * evidence * safe * horizontal * vertical
        # Clear colour-consistent background subpixels on the outside of
        # soft boundaries. Do not cut highlights out of opaque hair.
        reject = (
            (1 - _ramp(local, 0.03, 0.28)) * certainty * safe * (1 - _ramp(probability, 0.48, 0.81))
        )
        alpha = np.maximum(alpha * (1 - reject), recover).astype(np.float32)
        # A detail dropout along a lock can leave the multiclass signal
        # intact. Restrict propagation to this disagreement, preserving
        # detail-led wisps on the background side of a boundary.
        support = (
            _ramp(hair, 0.15, 0.55) * _ramp(hair - detail, 0, 0.25) * _ramp(detail, 0.015, 0.06)
        )
        # Mixed backgrounds (e.g. sky and clothing) can invalidate the
        # colour line. Let strong multiclass hair support bridge short gaps
        # unless the local mixture positively identifies background.
        consistent = np.maximum(
            local * np.minimum(1, 2 * certainty / (certainty + 0.5)),
            _ramp(hair, 0.65, 0.90) * (1 - certainty * (1 - local)),
        )
        limit = np.minimum(consistent, 0.84) * support * safe * horizontal * vertical
        # Keep the correction below the opaque interior and bound its
        # gain so a nearly transparent pixel cannot become a solid fringe.
        alpha = continue_strands(image, alpha, np.minimum(limit, 4 * alpha).astype(np.float32))
        # Only a two-sided trimap with independent semantic support can
        # reopen a coarse background pixel.
        protected_background &= (certainty == 0) | (evidence == 0) | (safe == 0)
    alpha[protected_skin | protected_background] = 0
    # Agreement plus low semantic skin is evidence that hair occludes a
    # geometric face region. The renderer can relax only those geometric guards.
    override = (
        _ramp(hair, 0.68, 0.88)
        * _ramp(detail, 0.72, 0.93)
        * (1 - _ramp(skin, 0.035, 0.15))
        * (1 - part)
    )
    active = alpha > 0
    return HairCoverage(
        alpha,
        protected_skin,
        protected_background,
        float(probability[active].mean()) if active.any() else 0.0,
        hair,
        part,
        override,
        skin_guard,
    )


def refine_hair(
    image: np.ndarray,
    probabilities: np.ndarray,
    box: tuple[float, float, float, float],
    *,
    detail: np.ndarray | None = None,
    guided: bool = True,
) -> HairCoverage:
    """Refine interpolated hair probabilities, protecting visible skin and background.

    A weak band may connect to a confident component near the selected head.
    Skin is a semantic proxy for exposed scalp. There is no scalp output class.
    """
    h, w = image.shape[:2]
    probs = cv2.resize(probabilities[0], (w, h), interpolation=cv2.INTER_LINEAR)
    if detail is not None:
        return _fused_hair(image, probs, detail, box, guided)
    background, hair, body, face, clothes, others = np.moveaxis(probs, -1, 0)
    skin = body + face
    protected_skin = (skin >= 0.48) & (skin >= hair + 0.13)
    protected_background = (background >= 0.55) & (background >= hair + 0.17)
    runner = np.maximum.reduce((skin, background, clothes, others))
    eligible = (hair >= 0.18) & (hair >= 0.52 * runner)
    eligible &= ~(protected_skin | protected_background)

    # Seed on confident hair around the crown and temples. Eight-connectivity
    # retains attached thin structures that would be removed by morphological opening.
    x, y, bw, bh = box
    xs = slice(max(0, int(x - 0.55 * bw)), min(w, int(np.ceil(x + 1.55 * bw))))
    ys = slice(max(0, int(y - 1.05 * bh)), min(h, int(np.ceil(y + 0.65 * bh))))
    n_labels, labels = cv2.connectedComponents(eligible.astype(np.uint8), connectivity=8)
    seeds = (hair[ys, xs] >= 0.40) & (hair[ys, xs] >= runner[ys, xs])
    selected = np.zeros(n_labels, dtype=bool)
    selected[labels[ys, xs][seeds]] = True
    selected[0] = False
    support = selected[labels]

    guide = cv2.cvtColor(image.astype(np.float32, copy=False), cv2.COLOR_RGB2GRAY)
    refined = _guided_hair(guide, hair) if guided else hair
    # Keep confident probability cores. Bound edge corrections so the guide
    # cannot create hair from image gradients or erase strong model responses.
    boundary = np.clip((0.79 - hair) / 0.36, 0.0, 1.0)
    adjusted = hair + boundary * np.clip(refined - hair, -0.18, 0.18)
    alpha = np.clip((adjusted - 0.18) / 0.64, 0.0, 1.0)
    alpha *= alpha * (3.0 - 2.0 * alpha)
    alpha[~support] = 0.0
    part_protection = _central_part_protection(image, guide, skin, box)
    alpha *= 1.0 - part_protection
    confidence = float(np.mean(hair[support])) if support.any() else 0.0
    return HairCoverage(
        alpha, protected_skin, protected_background, confidence, hair, part_protection
    )


class HybridHairSegmentationProvider(ClassicalSegmentationProvider):
    """Replace the hair stage only and fall back to the complete classical masks."""

    name = "selfie_multiclass_256"
    is_ml = True

    def __init__(
        self, model_dir: Path | None = None, *, compute: ComputeConfig = DEFAULT_COMPUTE
    ) -> None:
        self._compute = compute
        self._model_dir = model_dir
        self._model: SelfieMulticlass | None = None
        self._detail: HairSegmenter | None = None
        self._failure: str | None = None
        self._detail_failure: str | None = None

    def hair_coverage(self, image: np.ndarray, geometry: FaceGeometry) -> HairCoverage:
        rgb, probs = self._predict(image, geometry)
        return refine_hair(rgb, probs, geometry.bbox)

    @property
    def execution(self):
        return self._model.execution if self._model is not None else None

    def _predict(self, image, geometry):
        if image.shape[:2] != geometry.image_shape:
            raise ValueError("Image and geometry dimensions differ.")
        if self._model is None:
            self._model = SelfieMulticlass(self._model_dir, **self._compute.kwargs())
        rgb = np.repeat(image[:, :, None], 3, axis=2) if image.ndim == 2 else image
        return rgb, class_probabilities(self._model.logits(rgb))

    def segment(self, img_rgb: np.ndarray, geometry: FaceGeometry) -> SegmentationMasks:
        return self._segment_with_hair(img_rgb, geometry, use_detail=False)

    def segment_advanced(self, img_rgb: np.ndarray, geometry: FaceGeometry) -> SegmentationMasks:
        return self._segment_with_hair(img_rgb, geometry, use_detail=True)

    def _segment_with_hair(self, img_rgb, geometry, *, use_detail):
        if self._failure is None:
            try:
                rgb, probs = self._predict(img_rgb, geometry)
            except _PROVIDER_FAILURES as exc:
                self._failure = str(exc)
                self.close()
            else:
                detail = self._detail_probability(rgb) if use_detail else None
                hair = refine_hair(rgb, probs, geometry.bbox, detail=detail)
                return self._with_coverage(
                    img_rgb,
                    geometry,
                    hair,
                    detail_used=detail is not None,
                    fallback=self._detail_failure if use_detail else None,
                )
        baseline = ClassicalSegmentationProvider().segment(img_rgb, geometry)
        warning = f"Multiclass hair unavailable. Using classical segmentation. {self._failure}"
        return replace(
            baseline,
            metadata={
                **baseline.metadata,
                "segmentation_fallback": warning,
                "warnings": (*baseline.metadata["warnings"], warning),
            },
        )

    def _detail_probability(self, image: np.ndarray) -> np.ndarray | None:
        if self._detail_failure is None:
            try:
                if self._detail is None:
                    self._detail = HairSegmenter(self._model_dir, compute=self._compute)
                return hair_probability(self._detail.logits(image))
            except _PROVIDER_FAILURES as exc:
                self._detail = None
                self._detail_failure = (
                    f"HairSegmenter 512 unavailable. Using SelfieMulticlass 256. {exc}"
                )
        return None

    def _with_coverage(self, image, geometry, hair, *, detail_used=False, fallback=None):
        masks = self._segment(image, geometry, hair_override=(hair.alpha, hair.confidence))
        execution = tuple(
            status
            for model in (self._model, self._detail if detail_used else None)
            if (status := getattr(model, "execution", None))
        )
        masks.metadata.update(
            hair_model="HairSegmenter 512 + SelfieMulticlass 256"
            if detail_used
            else "SelfieMulticlass 256",
            model_execution=execution,
        )
        if hair.skin_override is not None:
            masks.metadata["hair_skin_override"] = hair.skin_override
        if fallback:
            masks.metadata["segmentation_fallback"] = fallback
        return masks

    def close(self) -> None:
        self._model = None
        self._detail = None
