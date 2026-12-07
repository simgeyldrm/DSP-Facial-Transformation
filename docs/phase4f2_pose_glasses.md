# Phase 4F.2 pose-aware glasses

Launch `.\.venv\Scripts\python.exe -m dsp_facial_studio.app --hybrid-quality` with the existing verified YuNet and Face Landmarker files in the local model cache. Hybrid Still Studio starts with ONNX selected and retains the choice of Haar or manual geometry. Hybrid Live Try-On fits pose on the existing analysis keyframe. An accepted temporal similarity transform transports its projected glasses and depth proxy together. No new temporal acceptance or refresh policy was introduced. Unavailable ONNX geometry uses the classical path under its existing fallback rules. A rejected ONNX pose suppresses glasses. Default launch retains the two-eye renderer.

## Geometry and rendering

Ten stable eye-corner and nose observations from the existing ONNX topology drive OpenCV SQPnP and deterministic LM refinement. Reference coordinates are a small subset of Google's static Apache-2.0 canonical face geometry, centered at eye level and expressed in x-right, y-down, z-away coordinates. The ONNX landmark depth values are unused. The principal point is the raster center, focal length is 1.15 times its long side in working pixels, and distortion is zero. The solver checks visibility, confidence, eye separation, positive camera distance, per-anchor and aggregate reprojection, and supported orientation. These assumptions provide approximate pose and do not recover camera calibration or physical frame size. [MediaPipe canonical reference, pinned revision](https://github.com/google-ai-edge/mediapipe/blob/cad7f3ab99ebf175947e40c5252c642612aae927/mediapipe/modules/face_geometry/data/canonical_face_model.obj) · [OpenCV pose methods](https://docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html)

The two existing frame IDs select black acetate and champagne metal in hybrid mode. Beveled mesh rims, capped hinge and temple volumes, and a curved bridge project from the existing canonical pose. Face-normal lighting shades the acetate and metal separately. The lens lets the original image through and adds low-opacity reflections toward the top edge. A small projected nose-contact shadow sits under the frame. The renderer rejects placements whose opaque geometry crosses the center of either estimated pupil.

Sparse nose and temple triangles form the face depth proxy. Inverse depth is interpolated per plane to reject obscured subpixels. A local luminance matte also attenuates darker, hair-like areas behind the front hinges. Its reference comes from projected cheek patches. It has no effect on the lenses or the front rims. Bright hair, similar skin and hair tones, low illumination, and occluded cheeks can limit the matte. Ear contact and lens refraction are approximate or unmodeled. The mesh is composited in linear RGB using bounded 2×–3× area sampling. Source RGB is untouched outside the resolved support.

## Offline review

```powershell
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe -B scripts/demo_pose_glasses.py
.\.venv\Scripts\python.exe -B scripts/review_glasses_realism.py --before results/phase4f2-realism/previous_pose_glasses.py
```

The comparison uses the bundled portrait and four synthetic cases with known frontal, roll, yaw and pitch. Synthetic observations are projected from the same canonical anchors used by the solver, which verifies mathematical recovery. The portrait measurement is a residual against ONNX landmarks. Neither establishes independent real-world anatomy, fit, or performance at large angles. The baseline uses the same eye observations. The CPU report takes 20 paired warm samples on the portrait with one OpenCV thread, separates pose fitting from rendering, and excludes capture, model inference and display.

The realism sheet pairs the prior pose renderer with each current mesh on the portrait, a 15° in-plane rotation of that portrait, and synthetic 36° yaw and −23° pitch fixtures. The review command checks the SHA-256 of the preserved prior renderer and compares both versions under the same pose and render-only CPU timing configuration. The local JSON also records pupil opacity, off-support identity, and isolated hair-matte and contact-shadow deltas.
