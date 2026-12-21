"""Deterministic tests for image loading, color conversion, and normalization."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from dsp_facial_studio.core.image_io import (
    bgr_to_rgb,
    load_image,
    normalize_image,
    rgb_to_bgr,
    to_grayscale,
    validate_image,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PATH = REPO_ROOT / "sample.png"


def test_load_sample_image_conventions() -> None:
    img = load_image(SAMPLE_PATH, max_dimension=800)
    assert img.dtype == np.float32
    assert img.ndim == 3
    assert img.shape[2] == 3
    assert max(img.shape[:2]) == 800
    assert img.flags["C_CONTIGUOUS"]
    assert float(img.min()) >= 0.0
    assert float(img.max()) <= 1.0
    assert np.all(np.isfinite(img))


def test_load_sample_full_resolution() -> None:
    img = load_image(SAMPLE_PATH)
    assert img.shape == (1536, 1024, 3)
    assert img.dtype == np.float32


def test_bgr_rgb_roundtrip_and_channel_swap() -> None:
    rgb = np.array([[[1.0, 0.5, 0.0]]], dtype=np.float32)
    bgr = rgb_to_bgr(rgb)
    assert np.allclose(bgr, [[[0.0, 0.5, 1.0]]], atol=1e-7)
    back = bgr_to_rgb(bgr)
    assert np.array_equal(back, rgb)


def test_normalize_image_dtypes() -> None:
    u8 = np.array([[0, 255]], dtype=np.uint8)
    n_u8 = normalize_image(u8)
    assert n_u8.dtype == np.float32
    assert np.allclose(n_u8, [[0.0, 1.0]], atol=1e-7)

    u16 = np.array([[0, 65535]], dtype=np.uint16)
    n_u16 = normalize_image(u16)
    assert n_u16.dtype == np.float32
    assert np.allclose(n_u16, [[0.0, 1.0]], atol=1e-7)

    f64 = np.array([[-0.5, 0.25, 1.5]], dtype=np.float64)
    n_f64 = normalize_image(f64, clip=True)
    assert n_f64.dtype == np.float32
    assert np.allclose(n_f64, [[0.0, 0.25, 1.0]], atol=1e-7)


def test_to_grayscale_bt601_weights() -> None:
    rgb = np.zeros((1, 3, 3), dtype=np.float32)
    rgb[0, 0] = [1.0, 0.0, 0.0]
    rgb[0, 1] = [0.0, 1.0, 0.0]
    rgb[0, 2] = [0.0, 0.0, 1.0]
    gray = to_grayscale(rgb)
    assert gray.shape == (1, 3)
    assert gray.dtype == np.float32
    # float32 tolerance ~1e-6
    assert np.allclose(gray[0], [0.299, 0.587, 0.114], atol=1e-6)


def test_invalid_inputs_raise() -> None:
    with pytest.raises(FileNotFoundError):
        load_image(REPO_ROOT / "nonexistent_file_123.jpg")
    with pytest.raises(ValueError):
        load_image(SAMPLE_PATH, max_dimension=0)
    with pytest.raises(TypeError):
        validate_image([[1, 2]])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        validate_image(np.empty((0, 3), dtype=np.float32))
    with pytest.raises(ValueError):
        validate_image(np.array([[np.nan, 0.5]], dtype=np.float32))
    with pytest.raises(ValueError):
        validate_image(np.zeros((4, 4, 4), dtype=np.float32))
    with pytest.raises(ValueError):
        bgr_to_rgb(np.zeros((4, 4), dtype=np.float32))
    with pytest.raises(ValueError):
        validate_image(np.array([[1.2]], dtype=np.float32), require_unit_range=True)


@pytest.mark.parametrize(
    ("filename", "shape"),
    [
        ("portrait.png", (1536, 1024, 3)),
        ("curly.png", (1448, 1086, 3)),
        ("dark.png", (1536, 1024, 3)),
        ("signal-chart.png", (512, 800, 3)),
    ],
)
def test_public_sample_inventory(filename, shape):
    package = REPO_ROOT / "app"
    sample = package / filename
    inventory = json.loads((REPO_ROOT / "inventory.json").read_bytes())
    assert load_image(sample).shape == shape
    assert hashlib.sha256(sample.read_bytes()).hexdigest() == inventory[f"app/{filename}"]
    if filename == "portrait.png":
        assert sample.read_bytes() == SAMPLE_PATH.read_bytes()
