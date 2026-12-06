"""Verified model registry and fail-closed SHA-256 integrity verification.

Upstream Model Attribution & Licensing
--------------------------------------
1. YuNet Face Detector (``face_detection_yunet_2023mar.onnx``):
   - Publisher / Authors: Shiqi Yu / OpenCV Zoo (``opencv/opencv_zoo``)
   - License: MIT License (``Copyright (c) 2020 Shiqi Yu``)
   - Immutable Revision: ``f12e12798e8314f7c074a6656816c048dcc95b7a``
2. MediaPipe Face Landmarker ONNX (``face_landmarker_Nx3x256x256.onnx``):
   - Original Weights: Google AI Edge MediaPipe (``face_landmarker.task`` v2)
   - ONNX Export: Yakhyokhuja Valikhujaev (``yakhyo/mediapipe-face-mesh-onnx``, release ``weights``)
   - License: Apache License 2.0
"""

from __future__ import annotations

import hashlib
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path


class ModelIntegrityError(ValueError):
    """Raised when a downloaded or cached model fails size or SHA-256 verification."""


@dataclass(frozen=True)
class ModelSpec:
    """Metadata, licensing, and pinned SHA-256 record for an optional ONNX model."""

    key: str
    version: str
    filename: str
    url: str
    publisher: str
    license_name: str
    source_repo: str
    expected_bytes: int
    sha256: str

    def __post_init__(self) -> None:
        if not self.url.startswith("https://"):
            raise ValueError(f"Model URL must use HTTPS, got {self.url}.")
        if self.expected_bytes <= 0:
            raise ValueError(f"expected_bytes must be > 0 for '{self.key}'.")
        if len(self.sha256) != 64 or any(c not in "0123456789abcdef" for c in self.sha256.lower()):
            raise ValueError(f"Invalid SHA-256 hex digest for '{self.key}'.")


# Pinned expected sizes and SHA-256 checksums verified from official upstream metadata:
# - yunet: OpenCV Zoo Git LFS pointer at commit f12e12798e8314f7c074a6656816c048dcc95b7a
# - face_landmarker: yakhyo/mediapipe-face-mesh-onnx GitHub Release API asset digest & size
MODEL_REGISTRY: dict[str, ModelSpec] = {
    "yunet": ModelSpec(
        key="yunet",
        version="2023mar-f12e127",
        filename="face_detection_yunet_2023mar.onnx",
        url=(
            "https://github.com/opencv/opencv_zoo/raw/"
            "f12e12798e8314f7c074a6656816c048dcc95b7a/models/"
            "face_detection_yunet/face_detection_yunet_2023mar.onnx"
        ),
        publisher="OpenCV Zoo (Shiqi Yu / libfacedetection.train)",
        license_name="MIT License",
        source_repo="https://github.com/opencv/opencv_zoo/tree/f12e12798e8314f7c074a6656816c048dcc95b7a/models/face_detection_yunet",
        expected_bytes=232589,
        sha256="8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
    "face_landmarker": ModelSpec(
        key="face_landmarker",
        version="mediapipe-face-landmarker-v2-256x256",
        filename="face_landmarker_Nx3x256x256.onnx",
        url=(
            "https://github.com/yakhyo/mediapipe-face-mesh-onnx/releases/download/"
            "weights/face_landmarker_Nx3x256x256.onnx"
        ),
        publisher="Google MediaPipe (weights) / yakhyo/mediapipe-face-mesh-onnx (ONNX export)",
        license_name="Apache License 2.0",
        source_repo="https://github.com/yakhyo/mediapipe-face-mesh-onnx",
        expected_bytes=4864717,
        sha256="111795f8703cdeb6d0c68a9f3cc966a0f23f8786bb00f4577a11f461fc4276ac",
    ),
}


def default_model_dir() -> Path:
    """Return the gitignored local model cache directory under the repository root."""
    return Path(__file__).resolve().parents[3] / "models"


def sha256_file(path: Path) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a local file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest().lower()


def verify_model_file(path: Path, spec: ModelSpec) -> None:
    """Verify exact byte size and SHA-256 checksum; raise ModelIntegrityError on mismatch."""
    if not path.is_file():
        raise FileNotFoundError(f"Model file does not exist: {path}")
    actual_size = path.stat().st_size
    if actual_size != spec.expected_bytes:
        raise ModelIntegrityError(
            f"Size mismatch for {spec.filename}: got {actual_size} bytes, "
            f"expected {spec.expected_bytes} bytes."
        )
    actual_hash = sha256_file(path)
    if actual_hash != spec.sha256.lower():
        raise ModelIntegrityError(
            f"SHA-256 mismatch for {spec.filename}: got {actual_hash}, expected {spec.sha256}."
        )


def ensure_model_file(
    key: str,
    *,
    model_dir: Path | None = None,
    allow_download: bool = False,
    timeout_seconds: float = 30.0,
) -> Path:
    """Locate and verify a cached ONNX model; download atomically only when permitted.

    Security guarantees:
    - Uses unique temporary filenames to avoid concurrent download collisions.
    - Aborts streaming immediately if downloaded bytes exceed ``spec.expected_bytes``.
    - Verifies exact byte size and SHA-256 before atomic rename to ``target_path``.
    - Deletes temporary files on any failure and never returns unverified cached files.
    """
    if key not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model key '{key}'.")
    spec = MODEL_REGISTRY[key]
    target_dir = model_dir if model_dir is not None else default_model_dir()
    target_path = target_dir / spec.filename

    if target_path.is_file():
        verify_model_file(target_path, spec)
        return target_path

    if not allow_download:
        raise FileNotFoundError(
            f"Model '{spec.filename}' not found at {target_path} and allow_download is False."
        )

    target_dir.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target_dir,
            prefix=f".{spec.filename}.",
            suffix=".tmp",
            delete=False,
        ) as out_file:
            tmp_path = Path(out_file.name)
            downloaded = 0
            with urllib.request.urlopen(spec.url, timeout=timeout_seconds) as response:
                while True:
                    chunk = response.read(65536)
                    if not chunk:
                        break
                    downloaded += len(chunk)
                    if downloaded > spec.expected_bytes:
                        raise ModelIntegrityError(
                            f"Download aborted for {spec.filename}: stream exceeded "
                            f"expected {spec.expected_bytes} bytes."
                        )
                    out_file.write(chunk)
        verify_model_file(tmp_path, spec)
        tmp_path.replace(target_path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)

    return target_path
