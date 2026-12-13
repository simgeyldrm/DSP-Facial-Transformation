"""Head occlusion and calibration regressions, synthetic pinhole views only."""

import os
from dataclasses import replace

import cv2
import numpy as np
import pytest

from dsp_facial_studio.effects import gl_eyewear as gl
from dsp_facial_studio.effects.temple_fit import EarFit, arm_contacts, split_contacts
from dsp_facial_studio.vision.head_pose import reference_point
from test_gpu_eyewear import pose


def test_closed_surface_matches_pose_anchors():
    mesh = gl._head_surface()
    assert not mesh.flags.writeable and mesh.dtype == np.float32
    vertices, indices = np.unique(mesh.reshape(-1, 3), axis=0, return_inverse=True)
    for point in gl.POSE_POINTS:
        assert np.linalg.norm(vertices - point, axis=1).min() < 1e-6
    triangles = indices.reshape(-1, 3)
    edges = np.stack((triangles, np.roll(triangles, 1, axis=1)), axis=-1).reshape(-1, 2)
    _, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    np.testing.assert_array_equal(counts, 2)


@pytest.mark.parametrize("style", ["acetate", "metal"])
def test_calibrated_contact_is_an_actual_vertex_and_other_arm_unchanged(style):
    stock = gl.load_assets()[style][0]
    fit = EarFit(right=(8.1, -0.3, 8.8))
    mesh = split_contacts(stock, fit)
    np.testing.assert_array_equal(mesh[mesh[:, 0] < 0], stock[stock[:, 0] < 0])
    contact = arm_contacts(stock)[1]
    assert np.linalg.norm(mesh[:, :3] - contact, axis=1).min() < 1e-6
    triangles = mesh.reshape(-1, 3, 7)
    z = triangles[triangles[:, :, 0].mean(1) > 0, :, 2]
    assert not np.any((z.min(1) < 7) & (z.max(1) > 7))
    fixed = gl._depth_vertices(fit)
    assert np.linalg.norm(fixed[fixed[:, 6] == -2, :3] - fit.right, axis=1).min() < 1e-6


def _quad(p, xy, depth):
    # Unproject a small, camera-facing square to the head coordinate system.
    corners = xy + np.array([[-2, -2], [2, -2], [2, 2], [-2, 2]])
    rays = (corners - p.camera[:2, 2]) / p.camera[0, 0]
    vertices = (np.column_stack((rays, np.ones(4))) * depth - p.translation) @ p.rotation
    normal = np.tile(-p.rotation[2], (4, 1))
    return np.column_stack((vertices, normal, np.zeros(4)))[[0, 1, 2, 0, 2, 3]].astype("f")


@pytest.mark.skipif(os.getenv("DSP_TEST_NATIVE_GL") != "1", reason="Opt-in native GL")
def test_depth_prepass_rejects_behind_nose_and_far_temple_but_keeps_front():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    surface = gl.make_surface()
    gpu = gl.OpenGLEyewear(surface)
    draw = gpu._draw

    def isolated(key):
        if not key.endswith("lens"):
            draw("probe" if key.endswith("frame") else key)

    gpu._draw = isolated
    try:
        for yaw in (-45, -43, -30, -15, 0, 15, 30, 43, 45):
            rot = cv2.Rodrigues(np.array([0.0, np.radians(yaw), 0.0]))[0]
            p = replace(pose((480, 640)), rotation=rot, yaw_deg=yaw)
            # Probe just inside the ridge and on the far lateral wall.
            for anchor in [reference_point(197), reference_point(127 if yaw >= 0 else 356)]:
                xy, z = p.project(anchor[None])
                x, y = np.rint(xy[0]).astype(int)
                for depth, expected in [(z[0] + 0.45, 0.0), (p.translation[2] - 11, 1.0)]:
                    gpu.ctx.makeCurrent(surface)
                    if "probe" in gpu.buffers:
                        gpu.buffers["probe"][0].destroy()
                    gpu.buffers["probe"] = gpu._upload(_quad(p, xy[0], depth))
                    gpu.ctx.doneCurrent()
                    roi = (slice(y - 3, y + 4), slice(x - 3, x + 4))
                    layer = gpu._raster(
                        "metal",
                        roi,
                        p,
                        gl._TRANSFORM,
                        (1.0, 0.0, 0.0, 0.0),
                        1.0,
                        np.zeros((7, 7)),
                        None,
                    )
                    assert layer[3, 3, 3] == expected, (yaw, anchor, depth)
    finally:
        gpu.close()
        surface.destroy()
        app.processEvents()


@pytest.mark.skipif(os.getenv("DSP_TEST_NATIVE_GL") != "1", reason="Opt-in native GL")
def test_native_hook_shape_and_lens_depth_state():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    surface = gl.make_surface()
    fit = EarFit(right=(8.35, -0.5, 8.7), right_hook=(2.0, 1.0, 2.0))
    gpu = gl.OpenGLEyewear(surface, ear_fit=fit)
    draw = gpu._draw
    states = []

    def isolate(key):
        states.append((bool(gpu.gl.glGetIntegerv(0x0B72)), bool(gpu.gl.glIsEnabled(0x0BE2))))
        if key.endswith("frame"):
            draw("hook")

    gpu._draw = isolate
    try:
        p = replace(
            pose((480, 640)), rotation=cv2.Rodrigues(np.array([0.0, np.radians(35), 0.0]))[0]
        )
        for style, (stock, _) in gl.load_assets().items():
            mesh = split_contacts(gl.fit_hooks(stock, fit), fit).reshape(-1, 3, 7)
            hook = mesh[(mesh[:, :, 0].min(1) > 0) & (mesh[:, :, 2].min(1) >= 7)]
            gpu.ctx.makeCurrent(surface)
            if "hook" in gpu.buffers:
                gpu.buffers["hook"][0].destroy()
            gpu.buffers["hook"] = gpu._upload(np.ascontiguousarray(hook.reshape(-1, 7)))
            gpu.ctx.doneCurrent()
            masks = []
            for size, width in [(0.8, 0.95), (1.2, 1.05)]:
                states.clear()
                roi = (slice(190, 330), slice(430, 630))
                layer = gpu._raster(
                    style,
                    roi,
                    p,
                    gl._TRANSFORM,
                    gl._seat_frame(style, (width, 0, 0, 0), size),
                    size,
                    np.zeros((140, 200)),
                    None,
                )
                assert states == [(True, False), (True, False), (False, True)]
                masks.append(layer[:, :, 3])
            assert np.count_nonzero(masks[0]) > 100
            # Allow one supersampled edge pixel for float32 rounding.
            assert np.abs(masks[0] - masks[1]).sum() <= 0.26
    finally:
        gpu.close()
        surface.destroy()
        app.processEvents()


@pytest.mark.parametrize("angle", [-40, -30, -15, 15, 30, 40])
def test_nose_shape_uses_relative_depth_and_preserves_pose(angle):
    from dsp_facial_studio.vision import head_pose as hp

    p = replace(
        pose((480, 640)), rotation=cv2.Rodrigues(np.array([0.0, np.radians(angle), 0.0]))[0]
    )
    # Synthetic sidewall-anchored ridge deformation, unrelated to PnP.
    delta = np.array([[0.0, 0.0, 0.0], [0.07, 0.0, 0.05], [0.0, 0.0, -0.1]])
    delta[0, 2] = -delta[2, 2] * reference_point(122)[1]
    points = hp._NOSE_POINTS + hp._NOSE_BASIS @ delta
    cloud = np.zeros((478, 3))
    for ids, xyz in [(hp._DEPTH_IDS, hp._DEPTH_POINTS), (hp._NOSE_IDS, points)]:
        xy, z = p.project(xyz)
        cloud[ids] = np.column_stack((xy, (z - 42.0) * p.camera[0, 0] / 45.0))
    face, relief = hp._nasal_surface(p, cloud)
    np.testing.assert_allclose(face, delta, atol=1.0e-6)
    np.testing.assert_allclose(relief, 0.0, atol=1e-6)
    assert not face.flags.writeable
    cloud[:, 2] = cloud[:, 2] * 1.15 + 240
    np.testing.assert_allclose(hp._nasal_surface(p, cloud)[0], delta, atol=1.0e-6)
    cloud[197, 2] += 100.0
    assert hp._nasal_surface(p, cloud) is None
    cloud[:, 2] = 0.0
    assert hp._nasal_surface(p, cloud) is None
    assert hp._nasal_surface(p, cloud[:, :2]) is None


@pytest.mark.parametrize("angle", [-40, -30, -15, 15, 30, 40])
def test_signed_nasal_relief_keeps_ridge_and_sidewall_depth(angle):
    from dsp_facial_studio.vision import head_pose as hp

    p = replace(
        pose((480, 640)), rotation=cv2.Rodrigues(np.array([0.0, np.radians(angle), 0.0]))[0]
    )
    cloud = np.zeros((478, 3))
    local = hp._NASAL_VERTICES.copy()
    for vertex, dz in [(197, -0.12), (196, 0.08), (419, 0.09), (248, -0.06)]:
        local[hp.NASAL_IDS.index(vertex), 2] += dz
    for ids, xyz in [(hp._DEPTH_IDS, hp._DEPTH_POINTS), (list(hp.NASAL_IDS), local)]:
        xy, z = p.project(xyz)
        cloud[ids] = np.column_stack((xy, (z - 43) * p.camera[0, 0] / 45))
    plane, relief = hp._nasal_surface(p, cloud)
    recovered = hp._NASAL_VERTICES[:, 2] + hp._NASAL_XY @ plane[:, 2] + relief
    np.testing.assert_allclose(recovered, local[:, 2], atol=1.0e-6)
    cloud[248, 2] = np.nan
    cloud[3, 2] += 80
    fallback, masked = hp._nasal_surface(p, cloud)
    np.testing.assert_array_equal(fallback, plane)
    for i in [3, 248]:
        assert masked[hp.NASAL_IDS.index(i)] == 0


@pytest.mark.skipif(os.getenv("DSP_TEST_NATIVE_GL") != "1", reason="Opt-in native GL")
def test_rim_depth_changes_both_ways_and_resets_on_fallback():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    surface = gl.make_surface()
    gpu = gl.OpenGLEyewear(surface)
    draw = gpu._draw
    p = pose((480, 640))
    xyz = reference_point(197)
    xy, z = p.project(xyz[None])
    x, y = np.rint(xy[0]).astype(int)
    roi = (slice(y - 4, y + 5), slice(x - 4, x + 5))

    def probe(key):
        if key == "face":
            draw(key)
        elif key.endswith("frame"):
            draw("probe")

    gpu._draw = probe
    try:
        for distance in [-0.09, 0.09]:
            gpu.ctx.makeCurrent(surface)
            if "probe" in gpu.buffers:
                gpu.buffers["probe"][0].destroy()
            gpu.buffers["probe"] = gpu._upload(_quad(p, xy[0], z[0] + distance))
            gpu.ctx.doneCurrent()
            relief = np.zeros(len(gl.NASAL_IDS))
            relief[gl.NASAL_IDS.index(197)] = distance * 3
            moved = replace(p, nasal_surface=np.zeros((3, 3)), nasal_relief=tuple(relief))
            for sample, visible in [(p, distance < 0), (moved, distance > 0), (p, distance < 0)]:
                layer = gpu._raster(
                    "metal", roi, sample, gl._TRANSFORM, (1, 0, 0, 0), 1.0, np.zeros((9, 9)), None
                )
                assert layer[4, 4, 3] == float(visible)
    finally:
        gpu.close()
        surface.destroy()
        app.processEvents()


def test_pinna_is_local_to_rest_and_does_not_extend_along_shaft():
    from dsp_facial_studio.effects.temple_fit import ear_surface

    left, right = ear_surface(-1), ear_surface(1)
    np.testing.assert_allclose(left, right * [-1, 1, 1])
    assert right[:, :, 2].min() == 0
    assert right[:, :, 2].max() <= 4.1
    assert np.linalg.norm(right, axis=-1).min() == 0
    assert np.all(
        np.linalg.norm(np.cross(right[:, 1] - right[:, 0], right[:, 2] - right[:, 0]), axis=1) > 0
    )
    fixed = gl._depth_vertices(EarFit(left=(-8.0, -0.5, 8.0)))
    assert -4 in fixed[:, 6] and -3 not in fixed[:, 6]


@pytest.mark.skipif(os.getenv("DSP_TEST_NATIVE_GL") != "1", reason="Opt-in native GL")
@pytest.mark.parametrize("fit", [None, EarFit((-8.5, -0.2, 8.2), (8.9, -0.4, 8.8))])
def test_ear_depth_blocks_distal_tip_and_preserves_anterior_arm(fit):
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    surface = gl.make_surface()
    gpu = gl.OpenGLEyewear(surface, ear_fit=fit)
    draw = gpu._draw

    def isolate(key):
        if key == "face":
            draw(key)
        elif key.endswith("frame"):
            draw(component)

    gpu._draw = isolate
    try:
        roi = (slice(130, 340), slice(0, 640))
        for style, (solid, _) in gl.load_assets().items():
            if fit:
                solid = split_contacts(solid, fit)
            triangles = solid.reshape(-1, 3, 7)
            for side in [-1, 1]:
                arm = triangles[side * triangles[:, :, 0].mean(1) > 5]
                for key, section in [
                    ("tip", arm[:, :, 2].mean(1) >= 10),
                    ("shaft", (arm[:, :, 2].min(1) > 0) & (arm[:, :, 2].max(1) <= 7)),
                ]:
                    gpu.ctx.makeCurrent(surface)
                    if key in gpu.buffers:
                        gpu.buffers[key][0].destroy()
                    gpu.buffers[key] = gpu._upload(
                        np.ascontiguousarray(arm[section].reshape(-1, 7))
                    )
                    gpu.ctx.doneCurrent()
                for angle in [15, 30, 40]:
                    p = replace(
                        pose((480, 640)),
                        rotation=cv2.Rodrigues(np.array([0.0, side * np.radians(angle), 0.0]))[0],
                    )
                    for component in ["tip", "shaft"]:
                        layer = gpu._raster(
                            style,
                            roi,
                            p,
                            gl._TRANSFORM,
                            gl._seat_frame(style, p.eyewear_fit, 1.0),
                            1.0,
                            np.zeros((210, 640)),
                            None,
                        )
                        if component == "tip":
                            assert not layer.any(), (style, side, angle)
                        else:
                            assert np.count_nonzero(layer[:, :, 3] > 0.25) > 50
    finally:
        gpu.close()
        surface.destroy()
        app.processEvents()
