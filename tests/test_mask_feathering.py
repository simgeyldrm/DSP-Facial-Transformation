"""Compare padded mask filtering to the full-frame reference."""

import numpy as np
import pytest

from dsp_facial_studio.core.spatial_dsp import gaussian_blur
from dsp_facial_studio.vision.segmentation import _feather_mask


@pytest.mark.parametrize("sigma", [0.0, 0.28, 0.8, 2.0, 5.7, 17.0])
@pytest.mark.parametrize(
    "region",
    [
        None,
        (slice(None), slice(None)),
        (slice(74, 75), slice(79, 80)),
        (slice(20, 100), slice(15, 100)),
        (slice(0, 25), slice(20, 32)),
        (slice(111, 129), slice(97, 131)),
        (slice(0, 30), slice(0, 40)),
        (slice(15, 44), slice(0, 1)),
        (slice(100, 129), slice(149, 173)),
    ],
    ids=["empty", "full", "pixel", "large", "top", "bottom", "top-left", "left", "bottom-right"],
)
def test_padded_feathering_matches_full_frame(region, sigma: float) -> None:
    mask = np.zeros((129, 173), dtype=np.float32)
    if region is not None:
        mask[region] = 1.0
    actual = _feather_mask(mask, sigma)
    expected = gaussian_blur(mask, sigma)
    assert actual.shape == mask.shape
    assert actual.dtype == np.float32
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


@pytest.mark.parametrize("sigma", [0.42, 1.9, 9.2])
def test_padded_feathering_matches_soft_and_disconnected_mask(sigma: float) -> None:
    rng = np.random.default_rng(41)
    mask = np.zeros((61, 126), dtype=np.float32)
    mask[:7, 25:55] = rng.random((7, 30), dtype=np.float32)
    mask[30:40, 60:71] = rng.random((10, 11), dtype=np.float32)
    mask[40, 89] = np.finfo(np.float32).tiny
    np.testing.assert_array_equal(
        _feather_mask(mask, sigma).view(np.uint32), gaussian_blur(mask, sigma).view(np.uint32)
    )
