"""Pure scientific DSP core independent of GUI frameworks."""

from dsp_facial_studio.core.image_io import (
    bgr_to_rgb,
    load_image,
    normalize_image,
    rgb_to_bgr,
    to_grayscale,
    to_luma_raw,
    validate_image,
)
from dsp_facial_studio.core.spatial_dsp import (
    gaussian_blur,
    gaussian_kernel_1d,
    gaussian_kernel_2d,
    high_boost_filter,
    high_pass_residual,
)
from dsp_facial_studio.core.spectral import (
    SpectralEnergyReport,
    comparable_log_spectra,
    compute_fft2,
    reconstruct_ifft2,
    spectral_energy_metrics,
)

__all__ = [
    "SpectralEnergyReport",
    "bgr_to_rgb",
    "comparable_log_spectra",
    "compute_fft2",
    "gaussian_blur",
    "gaussian_kernel_1d",
    "gaussian_kernel_2d",
    "high_boost_filter",
    "high_pass_residual",
    "load_image",
    "normalize_image",
    "reconstruct_ifft2",
    "rgb_to_bgr",
    "spectral_energy_metrics",
    "to_grayscale",
    "to_luma_raw",
    "validate_image",
]
