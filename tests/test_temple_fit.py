"""Head-local ear measurements and independent hook deformation. No camera."""

import os
from dataclasses import replace

import cv2
import numpy as np
import pytest

from dsp_facial_studio.effects.acetate import FrameDimensions
from dsp_facial_studio.effects.gl_eyewear import (
    _fit_vertices,
    _seat_frame,
    _seat_offsets,
    load_assets,
)
from dsp_facial_studio.effects.temple_fit import (
    EarFit,
    arm_contacts,
    fit_hooks,
    fit_offsets,
    locate_rest,
)
from test_gpu_eyewear import pose


def at(yaw):
    r = cv2.Rodrigues(np.array([0.0, np.deg2rad(yaw), 0.0]))[0]
    return replace(pose((480, 640)), rotation=r, yaw_deg=yaw)


def mark(p, point):
    return p, tuple(p.project(np.array([point]))[0][0])


def test_measurement_roundtrip_and_single_view_prior(tmp_path):
    point = (8.2, -0.35, 9.2)
    pair = [mark(at(yaw), point) for yaw in (0, 32)]
    solved = locate_rest(pair)
    np.testing.assert_allclose(solved, point, atol=1.0e-10)
    mono = locate_rest(pair[:1])
    assert mono[2] == 8.25
    np.testing.assert_allclose(mark(at(0), mono)[1], pair[0][1])
    fit = EarFit(right=solved, right_hook=(1.0, 2.0, -1.0))
    path = tmp_path / "ear-fit.json"
    fit.save(path)
    assert EarFit.load(path) == fit
    with pytest.raises(FileExistsError):
        fit.save(path)
    with pytest.raises(ValueError):
        locate_rest([pair[0]] * 2)
    with pytest.raises(ValueError):
        locate_rest([pair[0], mark(at(32), (8.0, 1.0, 9.0))])
    with pytest.raises(ValueError):
        EarFit(left=solved)
    with pytest.raises(ValueError):
        EarFit(right=solved, right_hook=(np.nan, 0, 0))
    with pytest.raises(ValueError):
        EarFit(right=solved, left_hook=(1.0, 0.0, 0.0))


@pytest.mark.parametrize("style", ["acetate", "metal"])
def test_contact_and_curve_independence(style):
    solid = load_assets()[style][0]
    contacts = arm_contacts(solid)
    fit = EarFit(left=(-7.5, -0.2, 7.8), left_hook=(2.0, -2.0, 3.0))
    updated = fit_hooks(solid, fit)
    assert not np.shares_memory(updated, solid)
    keep = (solid[:, 0] > 0) | (solid[:, 2] <= 7)
    np.testing.assert_array_equal(updated[keep], solid[keep])
    np.testing.assert_allclose(arm_contacts(updated), contacts)
    changed = np.any(updated != solid, axis=1)
    assert changed.any() and not solid.flags.writeable
    np.testing.assert_allclose(np.linalg.norm(updated[changed, 3:6], axis=1), 1, atol=1e-5)
    tip = np.argmax(np.where(solid[:, 0] < 0, solid[:, 2], 0))
    np.testing.assert_allclose(updated[tip, :3] - solid[tip, :3], [0.2, -0.2, 0.3], atol=1.0e-6)
    p = at(-25)
    offsets = _seat_offsets(style, p, 1.0, FrameDimensions())
    np.testing.assert_array_equal(
        fit_offsets(offsets, contacts, fit, _seat_frame(style, p.eyewear_fit, 1.0), 1.0)[1],
        offsets[1],
    )


@pytest.mark.parametrize("style", ["acetate", "metal"])
@pytest.mark.parametrize("angle", [0, 30, 45, 60, 90])
def test_yaw_does_not_move_personalized_contact(style, angle):
    fit = EarFit((-8.1, -0.24, 8.5), (7.9, -0.7, 9.2))
    contacts = arm_contacts(load_assets()[style][0])
    p = replace(at(angle), eyewear_fit=(0.96, -0.14, 0.15, 0.0))
    for scale in (0.8, 1.0, 1.2):
        tuning = _seat_frame(style, p.eyewear_fit, scale)
        offsets = fit_offsets(
            _seat_offsets(style, p, scale, FrameDimensions()), contacts, fit, tuning, scale
        )
        warped = _fit_vertices(contacts, tuning, scale) + offsets
        np.testing.assert_allclose(warped, [fit.left, fit.right], atol=1.0e-6)
        # Independent OpenCV projection, including perspective.
        expected = cv2.projectPoints(
            np.array([fit.left, fit.right]),
            cv2.Rodrigues(p.rotation)[0],
            p.translation,
            p.camera,
            None,
        )[0]
        np.testing.assert_allclose(p.project(warped)[0], expected[:, 0], atol=1.0e-5)


@pytest.mark.skipif(os.getenv("DSP_TEST_NATIVE_GL") != "1", reason="Opt-in native GL")
def test_gpu_contact_and_profile_depth():
    from PySide6.QtWidgets import QApplication

    from dsp_facial_studio.effects.gl_eyewear import _TRANSFORM, OpenGLEyewear, make_surface
    from dsp_facial_studio.effects.glasses import GlassesSettings

    app = QApplication.instance() or QApplication([])
    surface = make_surface()
    fit = EarFit(right=(8.9, -0.4, 8.9), right_hook=(1.5, -1.0, 2.0))
    r = OpenGLEyewear(surface, ear_fit=fit)
    try:
        img = np.full((480, 640, 3), 0.6, np.float32)
        for style, name in [("acetate", "black"), ("metal", "gold")]:
            p = at(28)
            res = r.render(img, p, GlassesSettings(f"glasses.{name}-frame"))
            x, y = np.rint(mark(p, fit.right)[1]).astype(int)
            assert res.alpha[y - 5 : y + 3, x - 3 : x + 3].max() > 0.5
            np.testing.assert_array_equal(res.image[res.alpha == 0], img[res.alpha == 0])
            # Diagnostic projection only. Production pose gates remain in place.
            p = at(90)
            roi = (slice(0, 480), slice(0, 640))
            layer = r._raster(
                style,
                roi,
                p,
                _TRANSFORM,
                _seat_frame(style, p.eyewear_fit, 1.0),
                1.0,
                np.zeros(p.shape),
                None,
            )
            # The near arm is visible, the descending far hook behind the
            # sagittal depth proxy must not show below it.
            assert layer[215:248, 394:448, 3].max() > 0.5
            assert layer[248:270, 423:464, 3].max() < 0.1
    finally:
        r.close()
        surface.destroy()
        app.processEvents()
