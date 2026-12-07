"""Create one local comparison sheet and a measured CPU pose-glasses report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from dsp_facial_studio.core.image_io import load_image
from dsp_facial_studio.effects.glasses import EyeAnchors, GlassesSettings, render_glasses
from dsp_facial_studio.effects.pose_glasses import render_pose_glasses
from dsp_facial_studio.vision import OnnxFaceLandmarkerProvider
from dsp_facial_studio.vision.head_pose import (
    POSE_POINTS,
    camera_matrix,
    fit_geometry_pose,
    reference_point,
    solve_head_pose,
)

SHAPE = (480, 450)
SETTINGS = GlassesSettings("glasses.black-frame")


def synthetic(angles):
    roll, yaw, pitch = angles
    rvec = Rotation.from_euler("xyz", [pitch, yaw, roll], degrees=True).as_rotvec()
    translation = np.array([0.5, -2.0, 46.0])

    def project(xyz):
        return cv2.projectPoints(xyz, rvec, translation, camera_matrix(SHAPE), None)[0][:, 0]

    phase = np.linspace(0, 2 * np.pi, 80, endpoint=False)
    arc = np.column_stack((8.0 * np.cos(phase), 1.9 + 9.8 * np.sin(phase), np.full(80, 3.5)))
    image = np.full((*SHAPE, 3), (218, 225, 232), dtype=np.uint8)
    canvas = np.rint(project(arc)).astype(np.int32)
    cv2.fillConvexPoly(image, canvas, (224, 178, 148), lineType=cv2.LINE_AA)
    points = project(POSE_POINTS)
    eyes = (points[:2].mean(axis=0), points[2:4].mean(axis=0))

    # Simple non-photographic indicators make viewpoint and occlusion easy to see.
    for eye in eyes:
        center = tuple(np.rint(eye).astype(int))
        cv2.ellipse(image, center, (13, 6), roll, 0, 360, (243, 241, 233), -1, cv2.LINE_AA)
        cv2.circle(image, center, 4, (59, 57, 53), -1, cv2.LINE_AA)
    nose = np.rint(project(np.array([reference_point(i) for i in (168, 1, 98, 327)]))).astype(
        np.int32
    )
    cv2.fillConvexPoly(image, cv2.convexHull(nose), (198, 143, 116), lineType=cv2.LINE_AA)
    mouth = tuple(np.rint(project(np.array([[0.0, 7, -0.4]]))[0]).astype(int))
    cv2.ellipse(image, mouth, (13, 3), roll, 0, 360, (148, 82, 75), -1, cv2.LINE_AA)
    return image.astype(np.float32) / 255, points, EyeAnchors(*eyes, ("detected", "detected"), 0.98)


def timings(calls, count=20):
    samples = {name: [] for name in calls}
    for index in range(count + 2):
        ordered = list(calls.items())
        if index % 2:
            ordered.reverse()
        for name, call in ordered:
            start = perf_counter_ns()
            call()
            if index >= 2:
                samples[name].append((perf_counter_ns() - start) / 1e6)
    return {
        name: {
            "median_ms": float(np.median(values)),
            "p95_ms": float(np.percentile(values, 95)),
            "samples_ms": values,
        }
        for name, values in samples.items()
    }


def compare(image, eyes, pose):
    planar, posed = (
        render_glasses(image, eyes, SETTINGS),
        render_pose_glasses(image, pose, SETTINGS),
    )
    if planar.fit is None or posed.fit is None:
        raise RuntimeError(posed.warning or planar.warning or "Unusable fixture.")
    if not np.array_equal(posed.image[posed.alpha == 0], image[posed.alpha == 0]):
        raise AssertionError("Pose renderer changed pixels outside its support.")
    return planar.image, posed.image


def panel(image, eyes, label):
    coord = np.array((eyes.left, eyes.right))
    cx, cy = coord.mean(axis=0)
    iod = np.linalg.norm(coord[1] - coord[0])
    xs = slice(max(0, round(cx - 1.55 * iod)), min(image.shape[1], round(cx + 1.55 * iod)))
    ys = slice(max(0, round(cy - 1.18 * iod)), min(image.shape[0], round(cy + 1.33 * iod)))
    crop = cv2.resize(image[ys, xs], (225, 184), interpolation=cv2.INTER_AREA)
    display = np.rint(np.clip(crop, 0, 1) * 255).astype(np.uint8)
    bordered = cv2.copyMakeBorder(display, 27, 1, 1, 1, cv2.BORDER_CONSTANT, value=(27, 27, 27))
    cv2.putText(
        bordered, label, (7, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (245,) * 3, 1, cv2.LINE_AA
    )
    return bordered


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=Path("sample.jpg"))
    parser.add_argument("--output", type=Path, default=Path("results/phase4f2"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    main_image = load_image(args.image, max_dimension=480)
    with OnnxFaceLandmarkerProvider() as detector:
        geometry = detector.detect(main_image)
    if geometry is None:
        raise SystemExit("The portrait requires local ONNX geometry.")
    main_eyes = EyeAnchors.from_geometry(geometry)
    main_pose, warning = fit_geometry_pose(geometry)
    if main_pose is None:
        raise SystemExit(warning)
    views = [("Portrait", main_image, main_eyes, main_pose)]
    cases = {}
    for tag, angles in (
        ("Frontal", (0, 0, 0)),
        ("Roll", (20, 0, 0)),
        ("Yaw", (0, 36, 0)),
        ("Pitch", (0, 0, -23)),
    ):
        image, points, eyes = synthetic(angles)
        pose, warning = solve_head_pose(points, SHAPE, 0.98)
        if pose is None:
            raise SystemExit(warning)
        views.append((tag, image, eyes, pose))
        measured = np.array([pose.roll_deg, pose.yaw_deg, pose.pitch_deg])
        cases[tag] = {
            "known_roll_yaw_pitch_deg": angles,
            "absolute_angle_error_deg": np.abs(measured - angles).tolist(),
            "reprojection_rms_px": pose.rms_px,
            "bridge_error_px": pose.bridge_error_px,
        }
    planar_cards, posed_cards = [], []
    for tag, image, eyes, pose in views:
        planar, posed = compare(image, eyes, pose)
        planar_cards.append(panel(planar, eyes, f"{tag} / planar"))
        posed_cards.append(panel(posed, eyes, f"{tag} / pose-aware"))
    sheet = np.vstack((np.hstack(planar_cards), np.hstack(posed_cards)))
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "glasses-comparison.png"
    if not cv2.imwrite(str(path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR)):
        raise OSError(f"Could not write {path}")
    results = {
        "portrait_shape_h_w": list(main_image.shape[:2]),
        "portrait_reprojection_rms_px": main_pose.rms_px,
        "portrait_max_anchor_error_px": main_pose.max_error_px,
        "portrait_nose_root_reprojection_px": main_pose.bridge_error_px,
        "synthetic_pose_cases": cases,
        "exact_outside_effect_support": True,
        "opencv_threads": cv2.getNumThreads(),
        "cpu_latency": timings(
            {
                "planar_render": lambda: render_glasses(main_image, main_eyes, SETTINGS),
                "pose_fit_only": lambda: fit_geometry_pose(geometry),
                "pose_render": lambda: render_pose_glasses(main_image, main_pose, SETTINGS),
            }
        ),
    }
    (args.output / "glasses-quality.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Saved {path}.")


if __name__ == "__main__":
    main()
