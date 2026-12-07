"""Hybrid pose/occlusion invariants on deterministic projected landmarks."""

from dataclasses import replace

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from dsp_facial_studio.camera import LiveFrame
from dsp_facial_studio.effects import pose_glasses
from dsp_facial_studio.effects.catalog import get_glasses_preset
from dsp_facial_studio.effects.composition import EffectComposer, EffectRecipe
from dsp_facial_studio.effects.eyewear_mesh import NOSE_CONTACTS, eyewear_mesh
from dsp_facial_studio.effects.glasses import EyeAnchors, GlassesSettings, render_glasses
from dsp_facial_studio.effects.pose_glasses import render_pose_glasses
from dsp_facial_studio.live_analysis import ProjectedAnalysis, TemporalPolicy, project_analysis
from dsp_facial_studio.live_session import LiveRecipe, LiveRenderer
from dsp_facial_studio.vision import ManualGeometryProvider
from dsp_facial_studio.vision.head_pose import (
    POSE_IDS,
    POSE_POINTS,
    camera_matrix,
    fit_geometry_pose,
    solve_head_pose,
)

SHAPE = (420, 400)
SETTINGS = GlassesSettings("glasses.black-frame", allow_estimated=True)


def fixture(roll=0, yaw=0, pitch=0):
    rvec = Rotation.from_euler("xyz", [pitch, yaw, roll], degrees=True).as_rotvec()
    pixels, _ = cv2.projectPoints(
        POSE_POINTS, rvec, np.array([0.5, -1.5, 45.0]), camera_matrix(SHAPE), None
    )
    return pixels[:, 0]


@pytest.mark.parametrize("angles", [(0, 0, 0), (20, 0, 0), (0, 36, 0), (0, 0, -23)])
def test_pose_recovers_known_synthetic_rotation_and_geometry(angles):
    points = fixture(*angles)
    pose, reason = solve_head_pose(points, SHAPE, 0.95)
    assert pose is not None, reason
    assert (pose.roll_deg, pose.yaw_deg, pose.pitch_deg) == pytest.approx(angles, abs=1e-6)
    assert pose.rms_px < 1e-6 and pose.bridge_error_px < 1e-6
    projected, depth = pose.project(POSE_POINTS)
    np.testing.assert_allclose(projected, points, atol=1e-6)
    assert np.all(depth > 0) and not pose.rotation.flags.writeable


@pytest.mark.parametrize("fault", ["confidence", "clipped", "bad-bridge", "yaw", "collapse"])
def test_pose_rejects_unreliable_observations(fault):
    points = fixture(yaw=54 if fault == "yaw" else 0)
    confidence = 0.4 if fault == "confidence" else 0.95
    if fault == "clipped":
        points[0, 0] = 0
    if fault == "bad-bridge":
        points[4] += (25, -15)
    if fault == "collapse":
        points[:] = points[0]
    pose, warning = solve_head_pose(points, SHAPE, confidence)
    assert pose is None and warning


def test_render_is_deterministic_transmissive_and_exact_outside_support():
    image = np.random.default_rng(20).random((*SHAPE, 3), dtype=np.float32)
    original = image.copy()
    pose, _ = solve_head_pose(fixture(yaw=27, pitch=8), SHAPE, 0.95)
    output = render_pose_glasses(image, pose, SETTINGS)
    replay = render_pose_glasses(image, pose, SETTINGS)
    assert output.fit is not None and output.alpha.max() <= SETTINGS.opacity + 1e-6
    assert np.any((output.alpha > 0.035) & (output.alpha < 0.1))
    assert np.isfinite(output.image).all() and output.image.dtype == np.float32
    np.testing.assert_array_equal(output.alpha, replay.alpha)
    np.testing.assert_array_equal(output.image, replay.image)
    np.testing.assert_array_equal(image, original)
    np.testing.assert_array_equal(output.image[output.alpha == 0], image[output.alpha == 0])
    off = render_pose_glasses(image, pose, replace(SETTINGS, opacity=0))
    np.testing.assert_array_equal(off.image, image)
    assert not off.alpha.any()


def test_face_depth_hides_rear_parts_at_yaw(monkeypatch):
    image = np.full((*SHAPE, 3), 0.72, dtype=np.float32)
    pose, _ = solve_head_pose(fixture(yaw=38), SHAPE, 0.95)
    occluded = render_pose_glasses(image, pose, SETTINGS)
    monkeypatch.setattr(pose_glasses, "_FACE", np.empty((0, 3, 3)))
    unoccluded = render_pose_glasses(image, pose, SETTINGS)
    assert occluded.fit is not None and unoccluded.fit is not None
    assert np.count_nonzero(occluded.alpha + 0.1 < unoccluded.alpha) > 20


@pytest.mark.parametrize("preset", ["glasses.black-frame", "glasses.gold-frame"])
@pytest.mark.parametrize(("roll", "yaw"), [(18, 0), (0, 36), (0, -36)])
def test_mesh_styles_have_depth_and_keep_the_pupil_region_clear(preset, roll, yaw):
    mesh = eyewear_mesh(get_glasses_preset(preset), 1.0)
    assert np.ptp(mesh.faces[..., 2]) > 7.0
    assert not mesh.faces.flags.writeable
    np.testing.assert_allclose(np.linalg.norm(mesh.normals, axis=1), 1.0, atol=1e-12)
    points = fixture(roll=roll, yaw=yaw)
    pose, _ = solve_head_pose(points, SHAPE, 0.96)
    image = np.full((*SHAPE, 3), 0.55, dtype=np.float32)
    output = render_pose_glasses(image, pose, GlassesSettings(preset))
    assert output.fit is not None
    for x, y in np.rint(points[:4].reshape(2, 2, 2).mean(axis=1)).astype(int):
        pupil = output.alpha[y - 1 : y + 2, x - 1 : x + 2]
        assert 0 < pupil.min() <= pupil.max() < 0.05
    np.testing.assert_array_equal(output.image[output.alpha == 0], image[output.alpha == 0])


def test_render_rejects_rim_coverage_over_estimated_pupil(monkeypatch):
    points = fixture(yaw=35)
    pose, _ = solve_head_pose(points, SHAPE, 0.96)
    scene = np.full((*SHAPE, 3), 0.68, dtype=np.float32)
    resolve = pose_glasses._Raster.resolved

    def blocked_pupil(self):
        layer = resolve(self)
        x, y = np.rint(points[:2].mean(axis=0) - self.origin).astype(int)
        layer[y, x, 3] = 1
        return layer

    monkeypatch.setattr(pose_glasses._Raster, "resolved", blocked_pupil)
    output = render_pose_glasses(scene, pose, SETTINGS)
    assert output.fit is None and "obscure an eye" in output.warning
    assert not output.alpha.any()
    np.testing.assert_array_equal(output.image, scene)


def test_hair_matte_clips_only_rear_temple_geometry(monkeypatch):
    points = fixture(yaw=34)
    pose, _ = solve_head_pose(points, SHAPE, 0.96)
    image = np.full((*SHAPE, 3), 0.68, dtype=np.float32)
    clean = render_pose_glasses(image, pose, SETTINGS)

    def full_matte(_image, roi, *_rest):
        ys, xs = roi
        return np.ones((ys.stop - ys.start, xs.stop - xs.start), np.float32)

    monkeypatch.setattr(pose_glasses, "_temple_matte", full_matte)
    covered = render_pose_glasses(image, pose, SETTINGS)
    assert np.count_nonzero(clean.alpha > covered.alpha + 0.02) > 8
    for x, y in np.rint(points[:4].reshape(2, 2, 2).mean(axis=1)).astype(int):
        roi = (slice(y - 3, y + 4), slice(x - 3, x + 4))
        np.testing.assert_array_equal(covered.alpha[roi], clean.alpha[roi])


def test_contact_shadow_is_bounded_to_nose(monkeypatch):
    pose, _ = solve_head_pose(fixture(), SHAPE, 0.96)
    image = np.full((*SHAPE, 3), 0.68, dtype=np.float32)
    shaded = render_pose_glasses(image, pose, SETTINGS)
    monkeypatch.setattr(
        pose_glasses,
        "_bridge_shadow",
        lambda _roi, _points, _iod, skin, _metal: np.zeros_like(skin),
    )
    unshaded = render_pose_glasses(image, pose, SETTINGS)
    delta = shaded.alpha - unshaded.alpha
    y, x = np.nonzero(delta > 0)
    contacts, _ = pose.project(NOSE_CONTACTS)
    assert 8 < len(x) < 250
    assert x.min() >= contacts[:, 0].min() - 6 and x.max() <= contacts[:, 0].max() + 6
    assert y.max() < contacts[:, 1].max() + 10
    assert 0 < delta.max() < 0.10
    assert np.all(shaded.image[y, x] <= unshaded.image[y, x])


def geometry_for(image, points):
    geometry = ManualGeometryProvider((100, 100, 200, 220)).detect(image)
    dense = np.full((478, 3), 160, np.float32)
    dense[list(POSE_IDS), :2] = points
    return replace(
        geometry, provider_name="onnx_landmarker", dense_landmarks=dense, confidence=0.98
    )


def test_still_uses_valid_onnx_pose_rejects_bad_pose_and_keeps_classical_fallback():
    image = np.full((*SHAPE, 3), 0.64, dtype=np.float32)
    points = fixture(yaw=27)
    geometry = geometry_for(image, points)
    pose, _ = fit_geometry_pose(geometry)
    recipe = EffectRecipe(glasses=SETTINGS)
    composer = EffectComposer(image, geometry, pose_glasses=True)
    expected = render_pose_glasses(image, pose, SETTINGS)
    first = composer.render(recipe)
    np.testing.assert_array_equal(first.image, expected.image)
    np.testing.assert_array_equal(composer.render(recipe).image, first.image)
    assert first.rgb_resampling_calls == 0

    bad_points = points.copy()
    bad_points[4] += (35, -25)
    composer.set_geometry(geometry_for(image, bad_points))
    failed = composer.render(recipe)
    assert "reprojection" in " ".join(failed.warnings) and not failed.effective_support.any()
    np.testing.assert_array_equal(failed.image, image)

    manual = ManualGeometryProvider((100, 100, 200, 220)).detect(image)
    composer.set_geometry(manual)
    legacy = render_glasses(image, EyeAnchors.from_geometry(manual), SETTINGS)
    np.testing.assert_array_equal(legacy.image, composer.render(recipe).image)


def test_live_transports_keyframe_pose_and_refuses_planar_fallback_when_pose_rejected():
    from dsp_facial_studio.live_analysis import LiveAnalyzer

    image = np.random.default_rng(6).random((*SHAPE, 3), dtype=np.float32)
    geometry = geometry_for(image, fixture(roll=5, yaw=17))

    class Provider:
        def detect(self, _image):
            return geometry

        def close(self):
            pass

    analyzer = LiveAnalyzer(Provider, pose_glasses=True)
    frame = LiveFrame(1, 1, 1_000_000_000, SHAPE, image)
    try:
        key = analyzer.analyze(frame, False)
        source = project_analysis(key, frame, TemporalPolicy())
        assert source.glasses_pose is key.glasses_pose and source.pose_warning is None
        matrix = np.array([[1, 0, 2], [0, 1, -1]], dtype=float)
        moved = cv2.warpAffine(image, matrix, SHAPE[::-1], borderMode=cv2.BORDER_REFLECT)
        second = LiveFrame(1, 2, 1_030_000_000, SHAPE, moved)
        transported = project_analysis(key, second, TemporalPolicy())
        assert transported.valid and transported.glasses_pose is key.glasses_pose
        np.testing.assert_allclose(transported.transform, matrix, atol=0.15)
        rendered, support, _, effects = LiveRenderer().render(
            second, LiveRecipe(glasses=SETTINGS), transported
        )
        assert effects == ("glasses",) and support.any()
        expected = render_pose_glasses(
            moved, key.glasses_pose, SETTINGS, screen_transform=transported.transform
        )
        np.testing.assert_array_equal(rendered, expected.image)

        rejected = ProjectedAnalysis(
            EyeAnchors.from_geometry(geometry),
            None,
            None,
            matrix,
            pose_warning="Glasses pose failed the landmark reprojection check.",
        )
        unchanged, support, warnings, effects = LiveRenderer().render(
            second, LiveRecipe(glasses=SETTINGS), rejected
        )
        assert not effects and not support.any() and "reprojection" in warnings[0]
        np.testing.assert_array_equal(unchanged, moved)
    finally:
        analyzer.close()
