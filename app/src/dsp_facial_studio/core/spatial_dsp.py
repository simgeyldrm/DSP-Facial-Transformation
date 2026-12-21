"""Classical spatial DSP filtering: separable Gaussian, high-pass, and high-boost.

Mathematical & Numerical Conventions
------------------------------------
- Kernels are synthesized in ``float64`` and normalized so ``sum(kernel) == 1.0``.
- Convolution is separable (1D vertical then 1D horizontal) via
  ``scipy.ndimage.convolve1d``, reducing complexity from ``O(K^2 H W)`` to
  ``O(2 K H W)``.
- Default boundary mode is ``"reflect"`` (mirror reflection around border pixels;
  ``"nearest"`` replicates edge pixels, matching MATLAB ``imfilter(..., 'replicate')``).
  Both modes preserve constant signals ``f(x, y) = c`` without border attenuation.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import convolve1d

from dsp_facial_studio.core.image_io import normalize_image

VALID_BOUNDARY_MODES = frozenset({"reflect", "nearest", "constant"})


def _validate_sigma(sigma: float) -> float:
    if isinstance(sigma, bool) or not isinstance(sigma, (int, float, np.floating, np.integer)):
        raise TypeError(f"sigma must be a real number, got {type(sigma).__name__}.")
    sigma_f = float(sigma)
    if not math.isfinite(sigma_f) or sigma_f < 0.0:
        raise ValueError(f"sigma must be finite and >= 0, got {sigma_f}.")
    return sigma_f


def _validate_boundary(boundary: str) -> str:
    if boundary not in VALID_BOUNDARY_MODES:
        raise ValueError(
            f"Unsupported boundary mode '{boundary}'. Choose from {sorted(VALID_BOUNDARY_MODES)}."
        )
    return boundary


def gaussian_kernel_1d(sigma: float, *, truncate: float = 3.0) -> np.ndarray:
    """Return a normalized 1D Gaussian kernel in float64 with odd length."""
    sigma_f = _validate_sigma(sigma)
    if sigma_f == 0.0:
        raise ValueError("gaussian_kernel_1d requires sigma > 0 (sigma=0 is the identity delta).")
    if truncate <= 0.0 or not math.isfinite(truncate):
        raise ValueError(f"truncate must be finite and > 0, got {truncate}.")

    radius = max(1, int(math.ceil(truncate * sigma_f)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (x / sigma_f) ** 2)
    kernel /= np.sum(kernel)
    return kernel


def gaussian_kernel_2d(sigma: float, *, truncate: float = 3.0) -> np.ndarray:
    """Return the separable 2D outer-product Gaussian kernel in float64."""
    k1d = gaussian_kernel_1d(sigma, truncate=truncate)
    return np.outer(k1d, k1d)


def gaussian_blur(
    img: np.ndarray,
    sigma: float,
    *,
    truncate: float = 3.0,
    boundary: str = "reflect",
) -> np.ndarray:
    """Apply separable 2D Gaussian low-pass filtering to a 2D or 3D image.

    When ``sigma == 0.0``, returns an exact ``float32`` identity copy.
    """
    sigma_f = _validate_sigma(sigma)
    mode = _validate_boundary(boundary)
    src = normalize_image(img, clip=False)

    if sigma_f == 0.0:
        return np.ascontiguousarray(src, dtype=np.float32)

    kernel = gaussian_kernel_1d(sigma_f, truncate=truncate)
    work = src.astype(np.float64)
    blurred_y = convolve1d(work, kernel, axis=0, mode=mode)
    blurred_xy = convolve1d(blurred_y, kernel, axis=1, mode=mode)
    return np.ascontiguousarray(blurred_xy, dtype=np.float32)


def high_pass_residual(
    img: np.ndarray,
    sigma: float,
    *,
    truncate: float = 3.0,
    boundary: str = "reflect",
) -> np.ndarray:
    """Extract the signed high-pass residual ``I_hp = I - G_sigma * I``.

    The residual is intentionally **not** clipped to ``[0, 1]`` so that exact
    additive reconstruction ``gaussian_blur(I) + high_pass_residual(I) == I`` holds.
    """
    sigma_f = _validate_sigma(sigma)
    mode = _validate_boundary(boundary)
    src = normalize_image(img, clip=False)

    if sigma_f == 0.0:
        return np.zeros_like(src, dtype=np.float32)

    low_pass = gaussian_blur(src, sigma_f, truncate=truncate, boundary=mode).astype(np.float64)
    residual = src.astype(np.float64) - low_pass
    return np.ascontiguousarray(residual, dtype=np.float32)


def high_boost_filter(
    img: np.ndarray,
    sigma: float,
    boost_gain: float = 1.0,
    *,
    truncate: float = 3.0,
    boundary: str = "reflect",
    clip: bool = True,
) -> np.ndarray:
    """Apply high-boost filtering ``I_hb = I + k * (I - G_sigma * I)``.

    Parameters
    ----------
    img:
        Normalized grayscale or RGB image.
    sigma:
        Gaussian standard deviation (``sigma == 0`` yields identity).
    boost_gain:
        Non-negative high-frequency gain ``k >= 0`` (``k == 0`` yields identity).
    clip:
        When True, clips output to ``[0.0, 1.0]`` for valid image display.
    """
    if isinstance(boost_gain, bool) or not isinstance(
        boost_gain, (int, float, np.floating, np.integer)
    ):
        raise TypeError(f"boost_gain must be a real number, got {type(boost_gain).__name__}.")
    gain = float(boost_gain)
    if not math.isfinite(gain) or gain < 0.0:
        raise ValueError(f"boost_gain must be finite and >= 0, got {gain}.")

    sigma_f = _validate_sigma(sigma)
    mode = _validate_boundary(boundary)
    src = normalize_image(img, clip=False)

    if sigma_f == 0.0 or gain == 0.0:
        out = src.astype(np.float32, copy=True)
    else:
        residual = high_pass_residual(src, sigma_f, truncate=truncate, boundary=mode).astype(
            np.float64
        )
        boosted = src.astype(np.float64) + gain * residual
        out = boosted.astype(np.float32)

    if clip:
        np.clip(out, 0.0, 1.0, out=out)
    return np.ascontiguousarray(out, dtype=np.float32)
