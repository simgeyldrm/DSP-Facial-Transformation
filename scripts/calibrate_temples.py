"""Mark upper ear rests on local portraits. No camera, network or photo export."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from dsp_facial_studio.core.image_io import load_image
from dsp_facial_studio.effects.temple_fit import EarFit, locate_rest
from dsp_facial_studio.vision import OnnxFaceLandmarkerProvider
from dsp_facial_studio.vision.head_pose import fit_geometry_pose


def select_point(image, side):
    """One click in the displayed image, with confirmation and cancellation."""
    title = f"Viewer {side} | Mark top of ear root | Enter accepts | Esc cancels"
    raster = np.ascontiguousarray(np.rint(image[..., ::-1] * 255), dtype=np.uint8)
    click = None

    def mouse(event, x, y, flags, data):
        nonlocal click
        if event == cv2.EVENT_LBUTTONDOWN:
            click = (x, y)
            preview = raster.copy()
            cv2.drawMarker(preview, click, (0, 255, 255), cv2.MARKER_CROSS, 13, 1, cv2.LINE_AA)
            cv2.imshow(title, preview)

    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    try:
        cv2.imshow(title, raster)
        cv2.setMouseCallback(title, mouse)
        while True:
            key = cv2.waitKey(40)
            if key == 27 or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                raise ValueError("Cancelled. No calibration saved.")
            if key in (10, 13) and click is not None:
                return click
    finally:
        cv2.destroyAllWindows()


def measure(provider, side, paths):
    if not paths:
        return None
    if len(paths) > 2:
        raise ValueError("Use one or two views per side.")
    observations = []
    for path in paths:
        image = load_image(path, max_dimension=720)
        face = provider.detect(image)
        if face is None or len(face.all_bboxes) != 1:
            raise ValueError("Select a portrait with one visible face.")
        pose, warning = fit_geometry_pose(face)
        if pose is None:
            raise ValueError(warning)
        print(f"Viewer {side}, estimated yaw {pose.yaw_deg:.1f} degrees. Mark where the arm rests.")
        observations.append((pose, select_point(image, side)))
    if len(paths) == 1:
        print(f"Viewer {side} uses estimated depth. A second view can resolve depth.")
    return locate_rest(observations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for side in ("left", "right"):
        parser.add_argument(
            f"--{side}", nargs="+", type=Path, help=f"Viewer-{side} ear, one or two local images."
        )
        parser.add_argument(
            f"--{side}-hook",
            type=float,
            nargs=3,
            default=(0, 0, 0),
            metavar=("IN", "DOWN", "BACK"),
            help="Optional tip corrections (mm) from the stock curve.",
        )
    parser.add_argument("--output", type=Path, default=Path("results/ear-fit.json"))
    args = parser.parse_args()
    if not args.left and not args.right:
        parser.error("Specify --left or --right, or both.")
    if args.output.exists():
        parser.error("Output exists. Choose another --output path.")
    try:
        provider = OnnxFaceLandmarkerProvider(allow_download=False)
        try:
            fit = EarFit(
                measure(provider, "left", args.left),
                measure(provider, "right", args.right),
                tuple(args.left_hook),
                tuple(args.right_hook),
            )
        finally:
            provider.close()
        fit.save(args.output)
    except (ValueError, OSError, RuntimeError, cv2.error) as exc:
        parser.error(str(exc))
    print(f'Apply the calibration with --hybrid-quality --eyewear opengl --ear-fit "{args.output}"')


if __name__ == "__main__":
    main()
