"""Computer vision, facial geometry, segmentation, and evaluation modules."""

from dsp_facial_studio.vision.classical import (
    ClassicalHaarGeometryProvider,
    ManualGeometryProvider,
)
from dsp_facial_studio.vision.contracts import (
    FaceGeometry,
    GeometryProvider,
    LandmarkSource,
    SegmentationMasks,
    SegmentationProvider,
)
from dsp_facial_studio.vision.evaluation import (
    MaskEvaluationReport,
    background_leakage_ratio,
    evaluate_mask_against_reference,
    false_positive_outside_region,
    mask_dice,
    mask_iou,
    mask_precision_recall,
    normalized_landmark_error,
    soft_dice,
)
from dsp_facial_studio.vision.onnx_provider import (
    OnnxFaceLandmarkerProvider,
    OptionalProviderUnavailableError,
    is_onnx_available,
)
from dsp_facial_studio.vision.segmentation import ClassicalSegmentationProvider

__all__ = [
    "ClassicalHaarGeometryProvider",
    "ClassicalSegmentationProvider",
    "FaceGeometry",
    "GeometryProvider",
    "LandmarkSource",
    "ManualGeometryProvider",
    "MaskEvaluationReport",
    "OnnxFaceLandmarkerProvider",
    "OptionalProviderUnavailableError",
    "SegmentationMasks",
    "SegmentationProvider",
    "background_leakage_ratio",
    "evaluate_mask_against_reference",
    "false_positive_outside_region",
    "is_onnx_available",
    "mask_dice",
    "mask_iou",
    "mask_precision_recall",
    "normalized_landmark_error",
    "soft_dice",
]
