"""Manual Windows preview harness. Opens nothing until authorized and started."""

from __future__ import annotations

import argparse
from collections import deque
from time import perf_counter_ns

import cv2
import numpy as np
from demo_lipstick import rgb8

from dsp_facial_studio.camera import CameraSettings, OpenCVCameraSource
from dsp_facial_studio.effects.glasses import GlassesSettings
from dsp_facial_studio.live_session import LiveRecipe, LiveSession

WINDOW = "DSP Facial Studio camera smoke test"


def new_recipe(intensity: float, opacity: float, scale: float) -> LiveRecipe:
    return LiveRecipe.from_presets(
        "lipstick.coral",
        intensity=intensity,
        glasses=GlassesSettings("glasses.black-frame", opacity=opacity, scale=scale),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--capture-width", type=int, default=640)
    parser.add_argument("--capture-height", type=int, default=480)
    parser.add_argument("--capture-fps", type=float, default=30)
    parser.add_argument("--preview-longest-side", type=int, default=480)
    parser.add_argument("--authorize-hardware", action="store_true")
    args = parser.parse_args()
    if not args.authorize_hardware:
        parser.error("Run only after separate permission for physical camera access.")
    settings = CameraSettings(
        args.device, args.capture_width, args.capture_height, args.capture_fps
    )
    print("s start | x stop | q quit | [/] lipstick | -/= glasses opacity | ,/. scale")
    print("Only unique presented sequences are counted. No image is saved.")
    cv2.setNumThreads(1)
    cv2.namedWindow(WINDOW)
    blank = np.zeros((160, 480, 3), dtype=np.uint8)
    cv2.putText(
        blank,
        "Press s to start camera",
        (12, 84),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.63,
        (235, 235, 235),
        1,
        cv2.LINE_AA,
    )
    cv2.imshow(WINDOW, blank)
    ages = deque(maxlen=600)
    after = shown = 0
    first_present = last_present = None
    error_seen = None
    active = False
    values = [0.72, 0.9, 1.0]
    with LiveSession(
        lambda: OpenCVCameraSource(settings, authorize_hardware=True),
        preview_longest_side=args.preview_longest_side,
        recipe=new_recipe(*values),
    ) as session:

        def report(stats):
            elapsed = (last_present - first_present) / 1e9 if shown > 1 else None
            print(
                f"Capture={stats.frames_captured}, process={stats.frames_processed}, "
                f"publish={stats.frames_published}, presented={shown}, "
                f"input overwrites={stats.frame_overwrites}, "
                f"invalidated inputs={stats.invalidated_frames}, "
                f"stale renders={stats.stale_renders}"
            )
            if elapsed and ages:
                p50, p95 = np.percentile(ages, (50, 95))
                print(
                    f"Unique presentation submissions {(shown - 1) / elapsed:.2f}/s. "
                    f"Capture-return to HighGUI event pump p50/p95 {p50:.2f}/{p95:.2f} ms."
                )

        try:
            while cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) >= 1:
                result = session.wait_result(after=after, timeout=0)
                if result is not None:
                    after = result.sequence
                    cv2.imshow(WINDOW, cv2.cvtColor(rgb8(result.rgb), cv2.COLOR_RGB2BGR))
                key = cv2.waitKey(10) & 0xFF
                if result is not None:
                    now = perf_counter_ns()
                    first_present = first_present or now
                    last_present = now
                    shown += 1
                    ages.append((now - result.captured_ns) / 1e6)
                stats = session.stats()
                if stats.error and error_seen != stats.error:
                    print(stats.error)
                    error_seen = stats.error
                    cv2.imshow(WINDOW, blank)
                if key == ord("q"):
                    break
                if key == ord("s") and not active:
                    try:
                        session.start()
                    except RuntimeError as exc:
                        print(exc)
                    else:
                        shown = 0
                        first_present = last_present = error_seen = None
                        ages.clear()
                        active = True
                elif key == ord("x") and active:
                    stopped = session.stop()
                    report(session.stats())
                    cv2.imshow(WINDOW, blank)
                    active = False
                    if not stopped:
                        print("The backend did not return before the stop timeout.")
                elif key in map(ord, "[]-=,."):
                    position = "[]-=,.".index(chr(key))
                    channel = position // 2
                    values[channel] = float(
                        np.clip(
                            values[channel] + (-0.05 if position % 2 == 0 else 0.05),
                            (0, 0, 0.8)[channel],
                            (1, 1, 1.2)[channel],
                        )
                    )
                    session.set_recipe(new_recipe(*values))
                    cv2.imshow(WINDOW, blank)
                    print(
                        f"Lipstick {values[0]:.2f}, glasses opacity {values[1]:.2f}, "
                        f"scale {values[2]:.2f}"
                    )
        finally:
            if active:
                stopped = session.stop()
                report(session.stats())
                if not stopped:
                    print("The backend did not return before the stop timeout.")
            cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
