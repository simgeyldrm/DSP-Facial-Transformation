# Asset-based OpenGL eyewear

Run `python -m dsp_facial_studio.app --hybrid-quality --eyewear opengl` for the
asset path. Select `--eyewear cpu` for the existing procedural pose renderer.
The eyewear choice is independent of ONNX `--compute`. Still Studio and Live
Try-On identify the selected and actual renderer and show fallback reasons.
The classical two-eye path remains available. Asset pose rejection uses the
existing CPU renderer for that frame. An unavailable OpenGL context or upload
failure switches the affected lane to CPU.

## Redistribution

| Asset | Source | License |
| --- | --- | --- |
| Rectangular acetate glasses | [Innerscene, original logo-free model](https://www.innerscene.com/tools/library/3d-parts/rectangular-acetate-glasses-a635b3cb) | CC0 1.0 |
| Round Spectacles | [Sean Buckley, Poly Haven](https://polyhaven.com/a/round_spectacles) | [CC0 1.0](https://polyhaven.com/license) |

`scripts/prepare_eyewear_assets.py` verifies the SHA-256 of all three original
geometry files before converting them. The bundled `effects/assets/eyewear.npz`
contains indexed geometry and normals with separate solid and lens streams.
The application applies its own material shaders and carries no source texture maps
or branding. The original files are unnecessary at runtime. See the preparation
script for the hashes and source filenames.

## Fit, occlusion and lifecycle

The accepted landmark solver supplies pose and projected ear-side landmarks.
Bounded face-width and bridge residuals adjust the fitted front, and temple spread
increases with distance from the front hinges. The model uses the accepted
canonical face surface for depth testing. Still Studio computes a separate source
hair matte once per geometry revision. Confident hair inside the face projection
can occlude the front, and the posterior portion uses the hair matte at the temples.
Live uses a local appearance cue on the rear temples and keeps its existing
tracking and inference cadence. Warped still images also use the appearance cue.
The depth surface, focal length, skin appearance and hair occlusion remain
approximations. The assets provide visual fitting without a measured physical
frame prescription or camera calibration.

Each worker has a lazy OpenGL context, static mesh buffers and bounded reusable ROI
framebuffers. Qt surfaces are created and retired on the GUI thread. Asset rendering
uses deterministic 2x spatial supersampling, depth-tested material shading,
flat-field lens reflections and a soft nose contact shadow. CPU blending is
premultiplied and linear-light. A frame writes only within the nonzero composite
support. Capture and snapshot synchronization stay on their existing paths.

## Offline verification

The RTX 3060 Laptop GPU used native Qt OpenGL. The benchmark alternates the two
styles on the bundled portrait with 40 warm calls per backend and resolution. It
includes the per-frame hair texture upload, shader rendering, synchronization,
readback and linear-light compositing. Geometry, one-time hair inference and
approximately 255 ms of cold context and static upload setup are reported separately
from the timed render. Capture and display latency are outside this measurement.

| Working resolution | CPU median / P95 | OpenGL median / P95 |
| --- | --- | --- |
| 480 | 30.95 / 38.22 ms | 5.18 / 6.13 ms |
| 640 | 40.33 / 54.80 ms | 6.81 / 8.17 ms |

Both styles rendered on all five permission-cleared portraits, with exact repeated
outputs on this driver and bitwise equality outside support. Native worker tests
exercised context retirement and recreation, synthetic hair occlusion and tracked
screen transport. A synthetic-camera GUI run exercised OpenGL on both lanes,
lipstick composition, restart, source-exact snapshot handoff and application closure.
Results are stored under the ignored `results/phase4f6d` directory. Final owner
approval of visual fit and physical live-camera appearance remains pending.
