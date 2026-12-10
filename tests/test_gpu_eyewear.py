"""Asset, fallback and native OpenGL render ownership checks."""

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from dsp_facial_studio.effects import gl_eyewear
from dsp_facial_studio.effects.glasses import GlassesSettings
from dsp_facial_studio.effects.pose_glasses import render_pose_glasses
from dsp_facial_studio.vision.head_pose import HeadPose, camera_matrix


def pose(shape):
    return HeadPose(
        np.eye(3),
        np.array([0.0, 0.0, 45.0]),
        camera_matrix(shape),
        shape,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    )


def test_assets_have_separate_solid_and_lens_geometry():
    assets = gl_eyewear.load_assets()
    assert set(assets) == {"acetate", "metal"}
    for solid, lens in assets.values():
        assert len(lens) >= 30 and len(solid) >= 100
        assert solid.shape[1] == lens.shape[1] == 7
        np.testing.assert_array_equal(lens[:, -1], 2)
        assert not solid.flags.writeable and not lens.flags.writeable


def test_missing_context_preserves_cpu_renderer():
    image = np.full((320, 300, 3), 0.5, dtype=np.float32)
    fitted = pose(image.shape[:2])
    settings = GlassesSettings("glasses.black-frame")
    expected = render_pose_glasses(image, fitted, settings)
    renderer = gl_eyewear.EyewearRenderer(None, requested="opengl")
    actual = renderer.render(image, fitted, settings)
    assert expected.fit is not None
    assert actual.renderer == "Procedural CPU glasses"
    assert "No Qt OpenGL surface" in actual.warning
    np.testing.assert_array_equal(expected.image, actual.image)
    np.testing.assert_array_equal(expected.alpha, actual.alpha)


def test_placement_rejection_does_not_disable_opengl(monkeypatch):
    class Renderer:
        def __init__(self, surface):
            self.closed = False

        def render(self, *args, **kwargs):
            raise gl_eyewear.EyewearPlacementError("Obstructed.")

        def close(self):
            self.closed = True

    monkeypatch.setattr(gl_eyewear, "OpenGLEyewear", Renderer)
    renderer = gl_eyewear.EyewearRenderer(object(), requested="opengl")
    img = np.full((320, 300, 3), 0.5, dtype=np.float32)
    result = renderer.render(img, pose(img.shape[:2]), GlassesSettings("glasses.gold-frame"))
    assert result.fit is not None
    assert result.renderer == "Procedural CPU glasses"
    assert "Obstructed" in result.warning and renderer.failure is None and not renderer.gpu.closed
    resource = renderer.gpu
    renderer.close()
    assert resource.closed


@pytest.mark.skipif(os.getenv("DSP_TEST_NATIVE_GL") != "1", reason="native GPU lane is opt-in")
def test_native_context_retires_on_its_render_thread():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    surface = gl_eyewear.make_surface()
    assert surface is not None
    image = np.full((480, 480, 3), 0.48, dtype=np.float32)

    def draw():
        gl = gl_eyewear.OpenGLEyewear(surface)
        try:
            for style in ("glasses.black-frame", "glasses.gold-frame"):
                settings = GlassesSettings(style)
                before = gl.render(image, pose(image.shape[:2]), settings)
                after = gl.render(image, pose(image.shape[:2]), settings)
                assert before.fit is not None
                np.testing.assert_array_equal(before.image, after.image)
                np.testing.assert_array_equal(before.alpha, after.alpha)
                outside = before.alpha == 0
                np.testing.assert_array_equal(before.image[outside], image[outside])
                moved = gl.render(
                    image,
                    pose(image.shape[:2]),
                    settings,
                    screen_transform=np.array(((1.0, 0.0, 12.0), (0.0, 1.0, -6.0))),
                )
                np.testing.assert_allclose(
                    np.subtract(moved.fit.midpoint, before.fit.midpoint), (12, -6), atol=0.01
                )
                hair = np.zeros(image.shape[:2], np.float32)
                hair[200:280, 160:215] = 1
                occluded = gl.render(image, pose(image.shape[:2]), settings, hair_alpha=hair)
                assert np.count_nonzero(occluded.alpha[hair > 0] < before.alpha[hair > 0]) > 30
                off_support = occluded.alpha == 0
                np.testing.assert_array_equal(occluded.image[off_support], image[off_support])
        finally:
            gl.close()
        assert not gl.buffers and gl.ctx is None and gl.supersampled is None and gl.vao is None

    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            for _ in range(2):
                pool.submit(draw).result(timeout=15)
    finally:
        surface.destroy()
        app.processEvents()
