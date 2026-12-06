"""Image loading, color-channel conversion, and normalization utilities.

Canonical Internal Image Conventions
------------------------------------
- Color images: ``numpy.ndarray`` with ``dtype=np.float32``, shape ``(H, W, 3)``,
  channel order **RGB**, and normalized intensity range ``[0.0, 1.0]``.
- Grayscale images: ``numpy.ndarray`` with ``dtype=np.float32``, shape ``(H, W)``,
  and normalized intensity range ``[0.0, 1.0]``.
- All conversions check finiteness (rejecting NaN/Inf) and validate shapes.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

_BT601_WEIGHTS = np.array([0.299, 0.587, 0.114], dtype=np.float64)


def validate_image(
    img: np.ndarray,
    *,
    allow_gray: bool = True,
    allow_rgb: bool = True,
    require_unit_range: bool = False,
) -> np.ndarray:
    """Validate image type, shape, finiteness, and optional [0, 1] range."""
    if not isinstance(img, np.ndarray):
        raise TypeError(f"Expected numpy.ndarray, got {type(img).__name__}.")
    if img.size == 0:
        raise ValueError("Image array must not be empty.")
    if img.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D image array, got {img.ndim}D shape {img.shape}.")
    if img.ndim == 2 and not allow_gray:
        raise ValueError("Expected 3-channel RGB image, got 2D grayscale array.")
    if img.ndim == 3:
        if not allow_rgb:
            raise ValueError("Expected 2D grayscale image, got 3D array.")
        if img.shape[2] != 3:
            raise ValueError(f"Expected 3 channels (RGB/BGR), got shape {img.shape}.")
    if not np.issubdtype(img.dtype, np.number) and img.dtype != np.bool_:
        raise TypeError(f"Unsupported image dtype: {img.dtype}.")
    if np.issubdtype(img.dtype, np.floating) and not np.all(np.isfinite(img)):
        raise ValueError("Image contains NaN or Inf values.")
    if require_unit_range:
        min_val = float(np.min(img))
        max_val = float(np.max(img))
        if min_val < 0.0 or max_val > 1.0:
            raise ValueError(f"Expected image values in [0.0, 1.0], got [{min_val}, {max_val}].")
    return img


def normalize_image(img: np.ndarray, *, clip: bool = True) -> np.ndarray:
    """Normalize an integer or floating image to contiguous float32 in [0.0, 1.0].

    Parameters
    ----------
    img:
        Input array of shape ``(H, W)``, ``(H, W, 1)``, or ``(H, W, 3)``.
        Supports ``uint8`` (divided by 255), ``uint16`` (divided by 65535),
        ``bool``, and floating dtypes.
    clip:
        When True, clips floating-point values to ``[0.0, 1.0]``.
    """
    if not isinstance(img, np.ndarray):
        raise TypeError(f"Expected numpy.ndarray, got {type(img).__name__}.")
    if img.size == 0:
        raise ValueError("Image array must not be empty.")
    if img.ndim == 3 and img.shape[2] == 1:
        img = img[:, :, 0]
    validate_image(img, allow_gray=True, allow_rgb=True, require_unit_range=False)

    if img.dtype == np.uint8:
        out = img.astype(np.float32) / np.float32(255.0)
    elif img.dtype == np.uint16:
        out = img.astype(np.float32) / np.float32(65535.0)
    elif img.dtype == np.bool_:
        out = img.astype(np.float32)
    elif np.issubdtype(img.dtype, np.floating):
        out = img.astype(np.float32, copy=True)
    else:
        raise TypeError(
            f"Unsupported integer dtype {img.dtype}; convert explicitly to "
            "float32, uint8, or uint16."
        )

    if clip:
        np.clip(out, 0.0, 1.0, out=out)
    return np.ascontiguousarray(out, dtype=np.float32)


def bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    """Convert a 3-channel BGR image to RGB while preserving dtype and values."""
    validate_image(img, allow_gray=False, allow_rgb=True)
    return np.ascontiguousarray(img[:, :, ::-1])


def rgb_to_bgr(img: np.ndarray) -> np.ndarray:
    """Convert a 3-channel RGB image to BGR while preserving dtype and values."""
    validate_image(img, allow_gray=False, allow_rgb=True)
    return np.ascontiguousarray(img[:, :, ::-1])


def to_luma_raw(img: np.ndarray) -> np.ndarray:
    """Compute unclipped ITU-R BT.601 luminance ``0.299*R + 0.587*G + 0.114*B`` in float64.

    Intended for signed signals such as high-pass residuals where negative values
    must be preserved for spectral analysis.
    """
    validate_image(img, allow_gray=True, allow_rgb=True, require_unit_range=False)
    if img.ndim == 2:
        return np.ascontiguousarray(img, dtype=np.float64)
    luma = np.tensordot(img.astype(np.float64), _BT601_WEIGHTS, axes=([2], [0]))
    return np.ascontiguousarray(luma, dtype=np.float64)


def to_grayscale(img: np.ndarray) -> np.ndarray:
    """Convert an RGB or grayscale image to normalized 2D float32 luminance in [0, 1].

    Uses ITU-R BT.601 luma weights ``Y = 0.299*R + 0.587*G + 0.114*B``.
    """
    norm = normalize_image(img, clip=True)
    if norm.ndim == 2:
        return norm
    luma = np.tensordot(norm.astype(np.float64), _BT601_WEIGHTS, axes=([2], [0]))
    np.clip(luma, 0.0, 1.0, out=luma)
    return np.ascontiguousarray(luma, dtype=np.float32)


def load_image(path: str | Path, *, max_dimension: int | None = None) -> np.ndarray:
    """Load an image file as canonical RGB float32 in [0.0, 1.0].

    Parameters
    ----------
    path:
        Path to a readable image file (e.g., JPEG, PNG).
    max_dimension:
        Optional positive integer bounding ``max(height, width)`` via area downsampling.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Image file not found: {file_path}")
    if max_dimension is not None and max_dimension <= 0:
        raise ValueError(f"max_dimension must be positive, got {max_dimension}.")

    raw_bytes = np.fromfile(file_path, dtype=np.uint8)
    if raw_bytes.size == 0:
        raise ValueError(f"Image file is empty: {file_path}")

    decoded = cv2.imdecode(raw_bytes, cv2.IMREAD_UNCHANGED)
    if decoded is None:
        raise ValueError(f"Failed to decode image file: {file_path}")

    if decoded.ndim == 2:
        rgb = np.repeat(decoded[:, :, np.newaxis], 3, axis=2)
    elif decoded.ndim == 3 and decoded.shape[2] == 3:
        rgb = bgr_to_rgb(decoded)
    elif decoded.ndim == 3 and decoded.shape[2] == 4:
        rgb = bgr_to_rgb(decoded[:, :, :3])
    else:
        raise ValueError(f"Unsupported decoded image shape {decoded.shape} for {file_path}")

    return fit_image_dimensions(normalize_image(rgb, clip=True), max_dimension)


def fit_image_dimensions(image: np.ndarray, max_dimension: int | None = None) -> np.ndarray:
    """Fit a canonical RGB image within a longest-side limit using area sampling."""
    if max_dimension is not None:
        if max_dimension <= 0:
            raise ValueError("max_dimension must be positive.")
        height, width = image.shape[:2]
        longest = max(height, width)
        if longest > max_dimension:
            scale = max_dimension / float(longest)
            new_w = max(1, int(round(width * scale)))
            new_h = max(1, int(round(height * scale)))
            resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
            image = np.clip(resized, 0.0, 1.0).astype(np.float32, copy=False)
    return np.ascontiguousarray(image, dtype=np.float32)
