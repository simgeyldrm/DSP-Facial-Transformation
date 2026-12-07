"""Validation and traceability of the local tint swatches."""

from collections import Counter
from dataclasses import replace

import pytest

from dsp_facial_studio.effects import LipstickParams, TintParams
from dsp_facial_studio.effects.catalog import PRESETS, get_preset, validate_catalog


def test_catalog_retains_original_tint_colors_and_order() -> None:
    assert Counter(p.effect_type for p in PRESETS) == {
        "lipstick": 4,
        "eyeshadow": 3,
        "blush": 2,
        "hair_tint": 6,
    }
    expected = {
        "lipstick.classic-red": (0.72, 0.10, 0.15),
        "lipstick.nude-pink": (0.80, 0.50, 0.52),
        "lipstick.burgundy": (0.42, 0.06, 0.14),
        "lipstick.coral": (0.93, 0.42, 0.36),
        "eyeshadow.plum": (0.60, 0.40, 0.55),
        "eyeshadow.bronze": (0.75, 0.50, 0.30),
        "eyeshadow.smoky-gray": (0.45, 0.45, 0.50),
        "blush.rose": (0.90, 0.45, 0.50),
        "blush.peach": (0.98, 0.60, 0.45),
        "hair.honey-blonde": (0.78, 0.58, 0.32),
        "hair.auburn": (0.70, 0.22, 0.10),
        "hair.ash-blonde": (0.80, 0.74, 0.60),
        "hair.black": (0.08, 0.07, 0.07),
        "hair.copper": (0.74, 0.37, 0.19),
        "hair.silver": (0.73, 0.75, 0.78),
    }
    assert tuple(p.identifier for p in PRESETS) == tuple(expected)
    assert {p.identifier: p.target_rgb for p in PRESETS} == expected
    assert isinstance(get_preset("lipstick.classic-red").parameters(), LipstickParams)
    assert get_preset("hair.auburn").parameters() == TintParams((0.70, 0.22, 0.10), 0.90)
    assert get_preset("eyeshadow.plum").parameters(0).intensity == 0.0
    with pytest.raises(KeyError):
        get_preset("hair.missing")


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"identifier": "Duplicate ID"}, "identifier"),
        ({"display_name": " "}, "display name"),
        ({"effect_type": "aging"}, "effect type"),
        ({"target_rgb": (0.4, 0.2)}, "three channels"),
        ({"target_rgb": (float("inf"), 0.3, 0.2)}, "target_rgb"),
        ({"default_intensity": 1.1}, "intensity"),
    ],
)
def test_malformed_preset_fields_are_rejected(change: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        replace(PRESETS[0], **change)


def test_catalog_rejects_duplicate_and_malformed_entries() -> None:
    with pytest.raises(ValueError, match="Duplicate preset identifier"):
        validate_catalog([PRESETS[0], replace(PRESETS[0], display_name="Another")])
    with pytest.raises(TypeError, match="EffectPreset"):
        validate_catalog([{"identifier": "lipstick.bad"}])
