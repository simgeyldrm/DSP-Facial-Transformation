"""Pinned MediaPipe HairSegmenter 512 for still images."""

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from dsp_facial_studio.core.image_io import validate_image
from dsp_facial_studio.vision.compute import (
    DEFAULT_COMPUTE,
    ComputeConfig,
    InferenceStatus,
    ModelSession,
)
from dsp_facial_studio.vision.model_registry import ModelSpec, default_model_dir, verify_model_file
from dsp_facial_studio.vision.onnx_provider import OptionalProviderUnavailableError

HAIR_REFERENCE = ModelSpec(
    key="hair_segmenter_reference",
    version="google-v1",
    filename="hair_segmenter_512.tflite",
    url="https://storage.googleapis.com/mediapipe-models/image_segmenter/hair_segmenter/float32/1/hair_segmenter.tflite",
    publisher="Google MediaPipe",
    license_name="Apache License 2.0",
    source_repo="https://huggingface.co/litert-community/MediaPipe-ImageSegmenter-Hair",
    expected_bytes=781_618,
    sha256="2628cf3ce5f695f604cbea2841e00befcaa3624bf80caf3664bef2656d59bf84",
)
INPUT_SHAPE = (1, 512, 512, 4)
OUTPUT_SHAPE = (1, 512, 512, 2)
HAIR_EXPORT = replace(
    HAIR_REFERENCE,
    key="hair_segmenter_onnx",
    version="google-v1-local-onnx",
    filename="hair_segmenter_512.onnx",
    expected_bytes=750_237,
    sha256="b020ed63cff303d8335dd3bb74f274a980cd3f5dee5903775cf44f81936faf21",
)


def hair_model_input(image: np.ndarray) -> np.ndarray:
    """Stretch unit RGB to model coordinates and use zero previous alpha for independent stills."""
    validate_image(image, allow_gray=False, require_unit_range=True)
    tensor = np.zeros(INPUT_SHAPE, np.float32)
    tensor[0, ..., :3] = cv2.resize(image, (512, 512), interpolation=cv2.INTER_LINEAR)
    return tensor


def hair_probability(logits: np.ndarray) -> np.ndarray:
    """Return the hair softmax probability from the background and hair logits."""
    if logits.shape != OUTPUT_SHAPE or logits.dtype != np.float32 or not np.isfinite(logits).all():
        raise OptionalProviderUnavailableError("Invalid HairSegmenter 512 output.")
    delta = np.clip(logits[0, ..., 0] - logits[0, ..., 1], -80, 80)
    return 1 / (1 + np.exp(delta))


class HairSegmenter:
    """Persistent inference on the caller's serialized Still Studio worker."""

    def __init__(
        self, model_dir: Path | None = None, *, compute: ComputeConfig = DEFAULT_COMPUTE
    ) -> None:
        path = (model_dir or default_model_dir()) / HAIR_EXPORT.filename
        verify_model_file(path, HAIR_EXPORT)
        try:
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            options.inter_op_num_threads = 1
            options.log_severity_level = 3
            self.session = ModelSession(path, options, compute)
        except Exception as exc:
            raise OptionalProviderUnavailableError(
                f"HairSegmenter 512 startup failed: {exc}"
            ) from exc

    @property
    def execution(self) -> InferenceStatus:
        return self.session.execution

    def logits(self, image: np.ndarray) -> np.ndarray:
        tensor = hair_model_input(image)
        try:
            return self.session.run(None, {"rgba": tensor})[0]
        except Exception as exc:
            raise OptionalProviderUnavailableError(
                f"HairSegmenter 512 inference failed: {exc}"
            ) from exc
