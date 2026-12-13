"""Asset, fallback and native OpenGL render ownership checks."""

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import cv2
import numpy as np
import pytest

from dsp_facial_studio.effects import gl_eyewear
from dsp_facial_studio.effects.glasses import GlassesSettings
from dsp_facial_studio.effects.pose_glasses import render_pose_glasses
from dsp_facial_studio.vision.head_pose import HeadPose, camera_matrix, reference_point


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


def test_required_and_optional_uniforms():
    class Program:
        def isLinked(self):
            return True

        def uniformLocation(self, name):
            return 0 if name == "archShift" else -1

    assert gl_eyewear._uniforms(Program(), ("archShift",), ("unused",)) == {"archShift": 0}
    with pytest.raises(RuntimeError, match="missing"):
        gl_eyewear._uniforms(Program(), ("missing",))


def test_pad_assembly_sits_behind_acetate_lenses():
    solid, lenses = gl_eyewear.load_assets()["acetate"]
    # Compare at the saddle. The tilted lower outside corner of a curved
    # lens is farther back than the inner edge at nose height.
    nose = lenses[(abs(lenses[:, 0]) < 1.25) & (abs(lenses[:, 1]) < 0.8)]
    assert solid[solid[:, 6] == 3, 2].min() > nose[:, 2].max()


def test_assets_have_separate_solid_and_lens_geometry():
    assets = gl_eyewear.load_assets()
    assert set(assets) == {"acetate", "metal"}
    for solid, lens in assets.values():
        assert len(lens) >= 30 and len(solid) >= 100
        assert solid.shape[1] == lens.shape[1] == 7
        np.testing.assert_array_equal(lens[:, -1], 2)
        assert not solid.flags.writeable and not lens.flags.writeable


@pytest.mark.parametrize("style", ["metal", "acetate"])
@pytest.mark.parametrize("scale", [0.8, 1.0, 1.2])
@pytest.mark.parametrize("shift", [-1.0, 0.0, 1.0])
def test_arm_fit_respects_arch_without_moving_lenses(style, scale, shift):
    fit = (1 + shift * 0.07, shift, 0.1, 0.0)
    tuning = gl_eyewear._arm_fit(style, fit, scale)
    solid, lens = gl_eyewear.load_assets()[style]
    points = solid[:, :3]
    z = points[:, 2]
    start = z[z >= reference_point(356)[2]].min()
    section = points[(z >= start) & (z < start + 0.25)]
    fitted = gl_eyewear._fit_vertices(section, tuning, scale)
    assert abs(fitted[:, 0]).min() == pytest.approx(reference_point(356)[0] + shift, abs=0.001)
    np.testing.assert_allclose(
        gl_eyewear._fit_vertices(lens[:, :3], tuning, scale),
        gl_eyewear._fit_vertices(lens[:, :3], fit, scale),
    )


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
                # The old unsigned PySide scalar overload truncated -1.02
                # and threw, or left GL_INVALID_OPERATION for positive values.
                narrow = replace(pose(image.shape[:2]), eyewear_fit=(0.93, -1.02, 0.0, 0.0))
                assert gl.render(image, narrow, settings).fit is not None
                assert gl.ctx.makeCurrent(surface)
                assert gl.gl.glGetError() == 0
                gl.ctx.doneCurrent()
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
                # On a neutral background, the near arm must reach the projected
                # temple and the far arm must not peek through the eye socket.
                side_image = np.full((480, 640, 3), 0.52, np.float32)
                for angle in (-28, -24, -20, 20, 24, 28):
                    rotation = cv2.Rodrigues(np.array([0.0, np.radians(angle), 0.0]))[0]
                    angled = replace(pose(side_image.shape[:2]), rotation=rotation, yaw_deg=angle)
                    side = gl.render(side_image, angled, settings)
                    p = reference_point(356 if angle > 0 else 127)
                    p[1] = -0.8 if "black" in style else -1.15
                    x, y = np.rint(angled.project(p[None])[0][0]).astype(int)
                    assert np.count_nonzero(side.alpha[y - 6 : y + 7, x - 5 : x + 6] > 0.25) > 10
                rotation = cv2.Rodrigues(np.array([0.0, np.radians(32.0), 0.0]))[0]
                # The new aperture clears 32 degrees. Gold still intersects.
                at32 = replace(angled, rotation=rotation, yaw_deg=32.0)
                if "black" in style:
                    fitted = gl.render(side_image, at32, settings)
                    eyes = at32.project(gl_eyewear.POSE_POINTS[:4])[0]
                    assert gl_eyewear._pupils_visible(
                        fitted.alpha, (slice(0, 480), slice(0, 640)), eyes
                    )
                else:
                    with pytest.raises(gl_eyewear.EyewearPlacementError, match="obstructs"):
                        gl.render(side_image, at32, settings)
                obstruction = 38.0 if "black" in style else 34.0
                rotation = cv2.Rodrigues(np.array([0.0, np.radians(obstruction), 0.0]))[0]
                with pytest.raises(gl_eyewear.EyewearPlacementError, match="obstructs"):
                    gl.render(
                        side_image,
                        replace(angled, rotation=rotation, yaw_deg=obstruction),
                        settings,
                    )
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
