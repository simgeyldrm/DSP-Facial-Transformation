# Personalized temple fitting

Use local, permission-cleared photos with one face. Keep the same mirroring as the preview. Left and right mean the viewer's left and right when looking at the person from the front. Use the same side label throughout a turn. The fit applies to whoever is in the preview until you relaunch without it.

## Measure

From the repository root in PowerShell, replace the example filenames with your photos. Use a close portrait and a moderately turned view of each visible ear. The existing pose estimator accepts at most 43° yaw. Leave out a hidden side to keep its original fit.

```powershell
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe scripts\calibrate_temples.py --left "left1.jpg" "left2.jpg" --right "right1.jpg" "right2.jpg" --output results\ear-fit.json
```

Click the upper attachment where the **underside** of the temple should touch the ear. Click again to correct the point, press Enter to accept or Esc to cancel. Choose the same physical point in both images. Keep the head upright and turn enough to separate the two viewing rays. Avoid marking hair, the outer rim of the ear or the glasses themselves.

One photo per side works with estimated depth. Two views solve the closest intersection of the viewing rays in head coordinates. Nearly parallel rays and inconsistent marks are rejected. The local JSON contains only fit parameters. Use a new output name for each revision. Treat this file as private.

## Apply to Still Studio and Live Try-On

```powershell
$env:PYTHONPATH = 'src'
.\results\phase4f4\gpu\Scripts\python.exe -m dsp_facial_studio.app --hybrid-quality --compute cuda --eyewear opengl --ear-fit results\ear-fit.json
```

The CPU inference environment can use the same arguments with `.\.venv\Scripts\python.exe` and `--compute cpu`. Both require the asset OpenGL renderer for personalized fit. Procedural fallback has different geometry. The camera still requires explicit Start.

## Check the bend

Inspect the rest from the front and each side. If the contact is correct but the tip misses, add `--left-hook IN DOWN BACK` or `--right-hook IN DOWN BACK` to the measurement command. Replace the three values with signed adjustments in nominal model millimetres, each within ±5. Positive values move the tip toward the skull, downward and backward. The stock curve remains the default. The adjustment fades smoothly to zero before the rest. On a calibrated side, the frame scale changes the front while the hook retains its dimensions relative to the marked rest. The model has no measured real-world scale.

The existing face contours do not locate the ear root. The depth surfaces approximate head occlusion. Hair can conceal the ear, and dark side lighting can affect the live appearance estimate. A small residual on the clicked photos verifies calibration consistency only. Use additional views of the same person to judge fit. The 45°, 60° and 90° diagnostic projections bypass pose acceptance only in the offline comparison.

## Depth and fit

OpenGL uses the same eye-centered coordinates as the pose solver. X points right, Y down and positive camera Z away. A single Y inversion and half-pixel offset align the 2× viewport with OpenCV pixel centers. Near and far planes are 1 and 2001 canonical cm. Window depth is `1.0005 * (1 - 1/Z)`. The supersampled framebuffer has depth and stencil. The smaller resolve target receives only premultiplied color.

The color-masked pre-pass uses the 468-point canonical surface from the [pinned MediaPipe reference](https://github.com/google-ai-edge/mediapipe/blob/cad7f3ab99ebf175947e40c5252c642612aae927/mediapipe/modules/face_geometry/data/canonical_face_model.obj). See the bundled `effects/assets/face_depth.LICENSE.txt` for attribution and conversion details. The face oval extends to an estimated posterior cap. Calibrated attachment shields stay fixed in head space. The solid pass uses strict less-than depth comparison and writes depth. Premultiplied lenses blend over the surviving samples with depth testing on and writes off. A far arm can remain visible through the lens outside the head silhouette.

The renderer adjusts nasal depth using 15 landmarks from the current pose analysis. It estimates the scale of relative landmark Z from 13 surrounding anchors and registers the depth origin at the paired bridge sidewalls. A least-squares fit to the back-projected landmarks adjusts the local surface in head coordinates. The displacement fades to zero outside the nose. The original width adjustment remains available when relative Z is missing or inconsistent, or when a still-image warp transports only the sparse pose anchors. The pose solver still uses image XY alone.

Each calibrated shaft is subdivided at the stock rest plane (Z = 7 cm). A smooth displacement from the hinge seats the underside on the mark. Behind that section the offset from the rest is invariant under frame scale and arch width. A curved ear surface built from elliptical sections extends back from each rest. On unmarked sides, the underside of the fitted stock arm supplies an estimated rest. The head and ears participate in the same depth test as the nose. Only marked rests are personalized. The ear outline and landmark depth remain estimates.
