# Phase 3 Batch 6 Implementation and Validation Report

Batch 6 implements the FR13 live lipstick and glasses pipeline and verifies it offline on Windows. It uses local CPU processing and persistent Haar geometry by default. Physical camera acceptance, physical GUI testing, independent anatomical validation and academic approval for optional neural geometry remain pending.

The starting working tree and index were clean on `feature/dsp-facial-studio-v2`. HEAD was `dd71bfda374a7d8a3300af1abcfd91e02e5099e2` and `main` was `cf56a48d4370507d67778b1d12235f56e8a2f750`. The original MATLAB implementation, README and assets, accepted still-image pipeline, and dependency manifests were preserved.

## FR13 traceability

The original README states, “Live preview applies lipstick and glasses to the largest detected face. It skips frames without a detected face.” The historical README is available via `git show cf56a48^:README.txt`. `liveTryOn.m` takes camera snapshots, downsizes to 50%, calls `detectFace.m`, applies lipstick and glasses, and displays an estimate based on loop time. `detectFace.m` selects the largest detected face by box area. Batch 6 keeps those effects and handles capture, validation and processing asynchronously.

| FR13 behavior | Batch 6 implementation | Verification |
| --- | --- | --- |
| Acquire locally with explicit start and stop | Injectable frame source and authorized OpenCV adapter. Explicit device selection, requested dimensions and FPS, backend-reported properties and actual frame dimensions. | Fake OpenCV adapter and injected sources exercise open, read, denial, failure, restart and cleanup. Physical device/driver behavior pending. |
| Select the largest detected face | Persistent Haar analysis selects the largest detected face by area at refresh. Reuse requires validated motion and no apparent change in largest-face selection. | Largest-face change, secondary competitor, scene cut, disappearance and recovery tests. Real-world selection accuracy pending. |
| Apply lipstick and glasses | Accepted lipstick presets, continuous intensity and inner-mouth protection. Accepted glasses catalog, adjustable opacity and scale, current eye distance/roll and image clipping. | Exact no-op and off-support checks, synthetic motion, invalid anchors, mask transport and established renderer regressions. |
| Preserve frame without reliable geometry | Publish unchanged current RGB on failure. When one effect’s geometry is unreliable, the other may render if its own geometry is valid. | Exact pixel checks for no face, scene cuts, expiry, failed tracking and disabled effects. |
| Show a responsive preview | Condition-driven capture, render and analysis workers. A separate Windows smoke harness can present results after hardware authorization. | 750 paced offline submissions and controlled concurrency tests. Physical preview and timing pending. |

## Acquisition, synchronization and frame ownership

- `FrameSource` provides `open()`, `read(cancelled)` and `close()`. Frames enter as OpenCV BGR uint8. An injected source can return `None` for clean end-of-stream. A failed native camera read produces an error. The camera adapter opens only the specified device, only when the session starts after explicit hardware authorization. It reports negotiated width, height, FPS and backend, with unavailable properties recorded as unknown and actual frame dimensions recorded separately.
- The capture worker owns open, read and close. After read return it timestamps with a monotonic clock, applies aspect-preserving area downsampling when needed and converts to owned RGB float32 in [0, 1]. Each snapshot has a unique increasing sequence ID and a session generation. Workers consume immutable data. Published arrays are exposed through read-only views.
- A condition variable coordinates one latest capture slot, one analysis-request slot with at most one analysis in flight, one keyframe and one latest result. New inputs replace frames that have not reached the renderer. Publication checks for cancellation, recipe or dimension changes, and a changed selected face. An in-progress render can publish when a newer input has arrived. The next render takes the newest queued input. Stores are bounded and the pipeline never reuses a final rendered RGB across different frames. The live cache is independent of the still-image cache.
- The analysis worker owns one persistent provider per run. Each analysis retains its source sequence and timestamp. Delayed analysis can apply on its own frame or to a newer frame after validation and transport. Recipe, dimensions, selected face and generation changes invalidate incompatible results. Invalidated frames never republish stale effects. Callers can atomically update an immutable recipe and consume diagnostics via `stats()` and `wait_result(after=..., timeout=...)`.
- `LiveState` distinguishes acquiring, pending, current, reused, invalid, no face, camera failure, worker failure, bypass, stopping and stopped. Errors are visible to callers. Stop clears publication state and signals cancellation before joining. If a native backend blocks inside `read()`, stop can time out and the capture owner retains the device until that call returns. The owner closes it in `finally`. Restart is blocked until the earlier workers finish. An injected blocked source verified that behavior.
- Frames and diagnostics remain local. The smoke harness stores a bounded timing window, prints diagnostics, and has no recording or frame export. Consumers that retain prior arrays own their memory. The two accepted effect renderers and the static preset data are reused.

## Temporal policy and mathematics

Up to 80 Shi–Tomasi corners sampled in the grayscale face ROI are tracked with pyramidal Lucas–Kanade flow from the original keyframe to the current frame and back. At least 10 features and 60% of the original count must remain, with a 1 px forward–backward bound and coverage of at least 22% of the face box on each axis. The 2D fit is a least-squares similarity transform in complex coordinates. For centered source positions \(z_i\) and target positions \(w_i\), its coefficient is \(a=\sum_i\overline{z_i}w_i/\sum_i|z_i|^2\). The translation is \(b=\operatorname{mean}(w_\mathrm{raw})-a\,\operatorname{mean}(z_\mathrm{raw})\). Residuals beyond 2.5 px are rejected before refitting and rechecking support. The scale and rotation are the magnitude and argument of \(a\). This model fits the moderate in-plane motion evaluated below, has explicit motion bounds and avoids chaining estimates or repeatedly resampling a mask.

| Validity check | Default policy |
| --- | --- |
| Timing | Schedule refresh at 0.33 s, expire at 0.55 s and throttle retries to 0.15 s. Measure age from keyframe capture time. |
| Motion | Center displacement at most 18% of the larger face-box dimension, roll at most 12° and scale change at most 14%. Reject failed fits and invalid anchors. |
| Scene and illumination | Reject thumbnail mean max-channel difference above 0.075 or a reduced block above 0.19 in normalized sample units. |
| Secondary faces | Reject if the image region of a detected rival changes by more than 0.045 or if the projected primary cannot retain a 15% area margin over a rival when checked. Compare face bounds and counts after analysis refresh. |
| Mouth | Validate source lip visibility and projected support. A clipped mouth or a mean mouth luminance difference above 24/255 suppresses lipstick independently. |
| State continuity | Guard dimensions, recipe and generation. Failed flow, expiry, scene changes and missing geometry use the current source. Request a fresh analysis subject to the retry interval. Effects resume when the current keyframe or a new analysis passes validation. |

The transform maps eye and mouth anchors forward into current-frame coordinates. Only the two soft lip planes are warped, using bilinear affine sampling over cropped support and zero boundaries. Lipstick uses the existing inner-mouth exclusion and preserves luminance. Glasses use the transported eyes in the accepted planar renderer with clipping and alpha compositing. Order is lipstick then glasses. No geometric RGB resampling occurs after preview preparation. Hair, skin, cheek and eyelid segmentation are skipped, and no lip segmentation is run when lipstick is disabled. All-disabled rendering returns the current source exactly. The focused lip path shares the accepted rasterization logic and matches both full segmentation lip planes for Haar, manual and local ONNX fixtures. The full segmentation path retains 224-pixel GrabCut.

## Synthetic temporal consistency

Tests used the bundled `sample.jpg` and deterministic image-plane motion at 480 × 450 H × W. The reference positions and masks apply the known transform to the original derived anchors and masks, so these quantify transport error. Independent anatomical accuracy requires human annotations. The IoU threshold is 0.35. Each of the nine cases preserved all pixels outside effective support exactly.

| Case | Result | Max eye/lip anchor error (px) | Lip / inner-mouth transport IoU |
| --- | --- | ---: | ---: |
| Stationary | Valid reuse, both effects | 0 | 1 / 1 |
| Translation of (+6, −4) px | Valid reuse, both effects | 0.000061 | 1 / 1 |
| Rotation of 5° | Valid reuse, both effects | 0.213972 | 0.990244 / 0.958333 |
| Scale × 1.05 | Valid reuse, both effects | 0.042586 | 0.998527 / 1 |
| Abrupt scene change | Exact unmodified frame | — | — |
| No face | Exact unmodified frame | — | — |
| Expired at 0.62 s | Exact unmodified frame | — | — |
| Tracking failure | Exact unmodified frame | — | — |
| Recovery after valid refresh | Both effects resume | 0 | 1 / 1 |

## Offline CPU measurements

Windows x64 (`10.0.26300`), Intel Family 6 Model 154 with 20 logical CPUs, Python 3.11.9, OpenCV 4.14.0 and NumPy 2.4.6. OpenCV used one thread. `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` and `NUMEXPR_NUM_THREADS` were set to `1`. Sizes are H × W. The JSON includes per-frame and per-stage samples, cases, dimensions, thread settings and process working-set readings.

### Serial modes

Values are processing median / P95 in milliseconds. Each mode and size used 100 measurements after five warmups. The adaptive serial runs use deterministic motion and include synchronous analysis on refresh samples (10 analyses and 90 reuses per mode and size, no fallback). The no-effect row measures only the renderer bypass after input preparation.

| Mode | 480 × 450 | 640 × 600 |
| --- | ---: | ---: |
| Fresh geometry and focused lip analysis each frame, both effects | 59.80 / 66.70 | 99.26 / 112.95 |
| Fixed stationary analysis, fresh combined render | 14.15 / 17.56 | 23.80 / 27.03 |
| Adaptive lipstick only | 6.16 / 51.30 | 11.26 / 81.48 |
| Adaptive glasses only | 13.19 / 56.08 | 23.09 / 92.61 |
| Adaptive lipstick and glasses | 17.21 / 62.30 | 29.58 / 97.34 |
| No-effect renderer bypass | 0.0046 / 0.0048 | 0.0068 / 0.0070 |

The accepted Batch 5 CPU probe measured full still-image segmentation and rendering at 202.16 / 220.28 ms and 308.41 / 324.80 ms, respectively. Its fixed-analysis fresh renders were 21.66 / 26.25 ms and 36.94 / 42.65 ms. Batch 6 uses focused lip segmentation and distinct live modes, so the measurements represent different workloads.

### Paced asynchronous combined render

A simulated 30 Hz source played moderate motion, scene cuts and recovery. Counts are unique sequence IDs. Source rate uses capture arrivals. Processing and publication throughput use wall-clock run time. Observable publication rate uses interarrival time at the offline consumer. An input overwrite skips an unprocessed input, a stale render suppresses an already-processed result, and a consumer miss skips an already-published result. An unmodified fallback counts as a published result. Frame age starts at simulated read return and ends at result publication.

| Measure | 480 × 450 sustained | 640 × 600 |
| --- | ---: | ---: |
| Captured / processed / published / observed | 600 / 600 / 600 / 600 | 150 / 150 / 145 / 145 |
| Source rate / processing throughput / publication throughput (per s) | 29.99 / 30.00 / 30.00 | 29.97 / 29.89 / 28.89 |
| Observable publication interarrival rate (per s) | 29.96 | 28.71 |
| Input overwrites / stale renders / consumer misses | 0 / 0 / 0 | 0 / 5 / 0 |
| Analysis refreshes (per s) | 64 (3.20) | 16 (3.19) |
| Reused / unmodified fallback (% of published) | 564 (94.00%) / 36 (6.00%) | 134 (92.41%) / 11 (7.59%) |
| Fallback by state | 3 pending, 24 no face, 9 invalid | 4 pending, 6 no face, 1 invalid |
| Frame processing median / P95 (ms) | 16.71 / 21.13 | 28.61 / 32.55 |
| Tracking median / P95 (ms) | 3.53 / 4.31 | 5.78 / 6.59 |
| Effect/render median / P95 (ms) | 13.05 / 17.19 | 22.79 / 26.02 |
| Read-return to publication median / P95 (ms) | 17.99 / 22.38 | 30.54 / 35.64 |
| Analysis median / P95 (ms) | 46.63 / 54.77 | 69.24 / 86.36 |
| Geometry median / P95 (ms) | 39.07 / 46.74 | 56.52 / 75.67 |
| Lip segmentation median / P95 (ms) | 2.84 / 3.76 | 3.96 / 5.35 |

At 480 × 450 the working set was 200.94 MiB before the run. At observed frames 100, 200, 300, 400, 500 and 600 it was 224.06, 224.09, 229.46, 230.34, 229.97 and 204.43 MiB. It was 201.93 MiB after stop, with a process peak of 241.25 MiB. At 640 × 600, the working set was 211.20 MiB before, 241.07 MiB at observed frame 100 and 208.97 MiB after stop. The process peak was 272.65 MiB. Windows peak working set is process-wide and includes preceding modes in the same process. There was no sustained increase over these checkpoints. A longer physical-driver soak remains pending.

Fresh focused analysis exceeds a 33.3 ms frame interval at both sizes. Decoupled analysis and bounded reuse kept the lower-resolution fixture near its 30 Hz simulated source. The 640 × 600 run left less scheduling margin and suppressed five stale renders. Start physical measurement near a 480-pixel longest side, recording actual capture and preview sizes. Publication throughput and repeated still-image cache-hit latency measure different endpoints from actual displayed frames.

### Reproduction and visuals

From the repository root in PowerShell:

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
.\.venv\Scripts\python.exe -B scripts/demo_live.py --output-dir results/phase3-batch6-repeat --iterations 100 --sustained-frames 600
```

The recorded run is in gitignored `results/phase3-batch6-final/metrics.json`. Its directory contains `original.png` plus nine before/after comparisons (`stationary`, `translated`, `rotated`, `scaled`, `scene-transition`, `no-face`, `expired`, `tracking-failure`, `recovered`) and nine `-support.png` maps, for 19 PNGs. The four earlier image demo replays are under `results/phase3-batch6-regressions/`. All inputs were local and the physical camera remained inactive.

## Automated verification

| Check | Result |
| --- | --- |
| Full pytest | 373 passed, including all 339 accepted tests and 34 new cases. |
| Classical-only pytest | 365 passed and eight expected skips with ONNX Runtime deliberately unavailable. |
| Lifecycle, validity and ownership | Controlled synchronization exercised acquisition and worker failures, delayed analysis, recipe/dimension/face transitions, bounded queues, ownership, stop/restart and a blocked driver model. Synthetic tests exercised motion, no-op and support preservation. |
| Full Ruff lint and format | Both passed. |
| Phase 1 headless demos | Gaussian and high-boost passed. High-frequency energy retention was 10.36% and 318.06% respectively. |
| Phase 2 model integrity | Both cached model digests verified with downloads disabled. |
| Phase 2 and lipstick preservation | All 27 mask and 48 overlay digests matched. All 18 lipstick RGB outputs, effective masks and gamut counts matched. |
| Batches 2–5 | All 40 tint, 77 warp, 33 skin texture and 19 still workflow PNGs matched the accepted decoded pixels. Compared non-timing diagnostics matched. The nine accepted PNG exports matched their expected 8-bit pixels. |
| Batch 6 visual outputs | All 19 PNGs verified, with nine exact off-support cases and four exact before/after fallbacks. |
| Git whitespace and scope | Tracked and new-file whitespace checks passed. The index stayed empty, dependency manifests and original project files were unchanged and local models, results and environments remained excluded. |

## Files

| Path | Change |
| --- | --- |
| `src/dsp_facial_studio/camera.py` | New source contract, explicit OpenCV adapter and preview conversion. |
| `src/dsp_facial_studio/live_analysis.py` | New focused keyframe analysis, validity checks and coordinate transport. |
| `src/dsp_facial_studio/live_session.py` | New bounded worker lifecycle, latest-frame processing, effect renderer and diagnostics. |
| `src/dsp_facial_studio/vision/segmentation.py` | Shared lip-only segmentation and localized uint8 conversion. Full segmentation remains bitwise verified. |
| `scripts/demo_live.py` | New offline visual and performance harness. |
| `scripts/live_camera_smoke.py` | New separately authorized Windows camera preview and measurement harness. Only help was executed during offline validation. |
| `tests/test_live_analysis.py` | New geometric, focused-mask, support and temporal validity cases. |
| `tests/test_live_session.py` | New camera adapter and controlled worker lifecycle cases. |
| `docs/phase3_batch6.md` | Implementation and validation report. |


## Deferred physical Windows camera smoke test

Carry out these steps only after separate permission to activate the selected camera and with consent from participants. Verify Windows Camera privacy settings allow desktop apps and choose the authorized index without opening other devices. From the repository root, the command for an approved device 0 would be:

```powershell
.\.venv\Scripts\python.exe -B scripts/live_camera_smoke.py --device 0 --authorize-hardware --capture-width 640 --capture-height 480 --capture-fps 30 --preview-longest-side 480
```

1. Confirm launch leaves the camera inactive. Press **S** once. Check readable permissions and availability diagnostics and verify the camera indicator changes only after start. Record requested and negotiated properties, actual frame and preview dimensions, and light conditions. A 4:3 frame at longest side 480 typically becomes 360 × 480 H × W.
2. Use one stationary face, then moderate translation, roll and distance changes. Check lips, inner mouth, bridge, eyes and frame edges. Adjust lipstick with **[ / ]**, glasses opacity with **− / =**, and glasses scale with **, / .**. Verify controls are responsive and test zero-strength/zero-opacity identity.
3. Move out of frame, re-enter, change lighting and add a consenting second face. Change which face is largest. Verify suppression on invalid frames and recovery after reliable analysis. Record visible misplacements and time to recovery. Record unmodified fallbacks separately from skipped frames.
4. Measure at least 60 seconds with a stable recipe and then while adjusting controls. Record capture rate and distinct processed, published and presentation-submitted frames. The harness measures unique presentation submissions after `imshow` and event pumping, and reports median/P95 read-return-to-presentation-submission time from the last 600 samples. For actual displayed FPS and capture-to-display latency, use separately approved display instrumentation or a high-speed optical test with a changing target. Count distinct displayed frames and time from the visible source event or exposure marker to the first corresponding displayed pixels. Record endpoints, sample counts and clock uncertainty. Keep measurement media local and capture it only under separate consent.
5. Press **X**, verify the camera indicator goes out and no later frames appear, then press **S** to restart. Repeat using **Q** and the window close control. Verify release by reopening only the approved device after shutdown. Use an approved setup for busy/unavailable-camera behavior. If stop times out on a blocked native read, record the backend and symptoms and wait for the owner to exit before restarting.

## Final FR1–FR15 traceability

Requirement anchors refer to the MATLAB/README evidence recovered in the Phase 3A traceability report. Physical validation means Windows GUI or camera checks where relevant. Academic approval refers to optional neural geometry on paths that support it. All transformations are classical. Haar is a trained detector, and manually specified geometry remains available for strict non-ML still processing. The default live largest-face workflow uses Haar.

| ID | Original evidence | Headless status and automated evidence | GUI and physical status | Independent / academic status and remaining functionality |
| --- | --- | --- | --- | --- |
| FR1 | Load photo and single camera photo (`main`, `smokeTest`) | Local decode and normalization tested. Camera acquisition substrate verified with injected sources. | File selectors exist. Physical Windows controls and camera snapshot pending. | Independent accuracy and optional ML are inapplicable to acquisition. User-triggered one-frame capture into the still session is missing. |
| FR2 | Largest face and eye/nose/mouth regions, manual fallback (`detectFace`, `detectPart`) | Haar face and eye detection, estimated parts with provenance, manual and optional local ONNX paths. Selection/failure checks pass. | Inspector provider/box controls exist. Studio integration and Windows testing pending. | Independent part localization and optional neural approval pending. Legacy automatic nose and mouth parity remains partial where Haar estimates. |
| FR3 | Box-derived reference points (`detectFace`, `transformFace`, `addGlasses`) | Named anchors, manual overrides, provenance and coordinate transport tested. | Inspector overlay exists. Studio anchor editing and physical Windows validation pending. | Independent eye, lip and chin localization and optional neural approval pending. |
| FR4 | Local inverse warp and eye scaling (`localWarp`, `localBulge`) | Compact inverse translation and radial scaling, map composition, support and interpolation tested. | Studio controls and physical Windows validation pending. | Independent anatomical review and optional neural anchor approval pending. Sampled stability does not establish global invertibility. |
| FR5 | Illustrative aging and rejuvenation (`ageFace`, `rejuvenateFace`) | Skin texture and tone, frequency response, protection and edge tests pass. | Studio controls and physical Windows validation pending. | Independent visual/skin-mask review and optional neural approval pending. Original wrinkle lines, hair graying and geometric age changes remain outside the approved skin-only batch. |
| FR6 | Geometric expressions and shape controls (`transformFace`) | Legacy smile, eyebrow raise, eye size and slimming, plus the approved expression variants and reset. Numerical and image tests pass. | Studio controls and physical Windows validation pending. | Independent expression/anchor review and optional neural approval pending. The warps cannot synthesize occluded or missing facial content. |
| FR7 | Local edits and identity-related limits (`qualityMetrics`, local transforms) | Exact off-support and no-op tests, non-destructive editing, mask/support and displacement diagnostics. | Studio comparison and diagnostics, plus physical Windows validation, pending. | Independent structural/visual review and optional neural approval pending. Biometric identity is neither inferred nor guaranteed. See FR15 for legacy similarity metrics. |
| FR8 | Lipstick, eyeshadow and blush (`applyLipstick`, `applyEyeshadow`, `applyBlush`) | Headless luminance-preserving tints, regional protection and tone tests. Lipstick live path tested offline. | Still/live recipe controls and physical Windows validation pending. | Independent lip/chin, inner-mouth and eye/skin protection checks and optional neural approval pending. Original scope covers these three makeup effects. |
| FR9 | Hair segmentation (`hairMask`, `skinMask`) | Classical masks, fixed 224-pixel GrabCut and exact Phase 2 regressions. | Inspector overlay exists. Studio display and physical Windows validation pending. | Independent bilateral coverage and leakage evaluation pending. Optional neural approval applies if used upstream. |
| FR10 | Relative-brightness hair recoloring (`recolorHair`) | Fixed-luminance tint with gamut and support tests. | Still controls and physical Windows validation pending. | Independent visual/region review and optional neural approval pending. Gamut limits affected 80% of the active pixels in the documented sample case. Fixed-luminance tint cannot substantially lighten dark hair. |
| FR11 | Eye-distance-scaled glasses (`addGlasses`) | Procedural frames/lenses with tested clipping, scale and roll. Live anchor transport verified offline. | Still/live controls and physical Windows validation pending. | Independent placement review and optional neural approval pending. Planar placement depends on reliable eye anchors. |
| FR12 | Local catalog (`productCatalog`) | 13 tint and two glasses presets, stable IDs and immutable validation tested. | Still/live preset selection and physical Windows validation pending. | Anatomical accuracy and academic ML approval are inapplicable to the static catalog. |
| FR13 | Live lipstick and glasses on largest detected face (`liveTryOn`) | Acquisition, bounded workers, Haar reuse and current-frame fallback implemented and verified offline. | Smoke harness prepared. Professional GUI, camera operation and actual display timing pending. | Independent live anatomy and threshold validation pending. The default live path uses Haar. Optional neural geometry remains separately gated. |
| FR14 | Before/after comparison (`main`, `smokeTest`) | Immutable still source/results and local visual and numerical comparisons verified. | DSP Lab and inspector comparisons exist. Linked Studio before/after and physical Windows validation pending. | Independent visual judgment pending where it evaluates effect validity. Academic ML approval is inapplicable to the comparison UI itself. |
| FR15 | Export and quality measurements (`main`, `qualityMetrics`) | PNG/JPEG, exact 8-bit PNG export and spatial/color/spectral diagnostics tested. | Studio export and diagnostic controls and physical Windows validation pending. | Independent mask/effect metrics and optional neural approval for geometry-based evaluations pending. Legacy PSNR, face SSIM and face correlation are absent from the still-session diagnostics. If reported for parity, label them as image-similarity proxies and keep effect-specific tests. |

## Remaining limitations and proposed Phase 4

The temporal thresholds are engineering heuristics verified with controlled in-plane motion and one bundled portrait. Missed detections, similar scenes, occlusions, out-of-plane turns, lighting and changes between keyframes can defeat them. Offline fail-closed behavior on the listed fixtures does not establish population-level robustness, subject identity or independent mask accuracy. Haar may estimate anchors. Lipstick protection and glasses placement depend on geometry. Prior limitations remain, including unproven global geometric invertibility, illustrative aging and rejuvenation with possible noise amplification, and hair tint gamut limits. Headless or cached still render times cannot establish complete application speed.

Proposed Phase 4, subject to separate approval:

1. Add PySide6 Still Studio and Live Preview views alongside the DSP Lab and geometry inspector. Use one asynchronous owner for still work, bounded live result consumption, generation-aware acceptance and nonblocking lifecycle feedback. Reuse the existing sessions and effect contracts.
2. Wire still image loading, recipe edits, reset, local presets and linked original/result zoom and pan. Expose geometry provenance, failed and estimated anchors, manual controls, bypass reasons and optional measurements. Keep optional neural geometry disabled by default and expose it only by explicit opt-in once academically approved.
3. Wire camera device configuration, explicit start/stop and controls for lipstick and glasses. Expose capture, processing, publication and presentation counters and a clear blocked-driver state. Cover tab changes and close. Complete FR1 with a user-triggered local one-frame capture into the still session, showing the chosen resolution. Physical acquisition remains separately gated.
4. Present approved PNG/JPEG exports with explicit dimensions and confirmation for reduced preview-sized exports, and expose local scientific diagnostics. Add offscreen tests for UI ownership, stale results, controls and shutdown. Run authorized physical Windows GUI and camera checks and complete independent validation on annotated permission-cleared images. Resolve the FR2, FR5 and FR15 legacy parity gaps before claiming complete parity.

Batch 6 ends at the offline checkpoint. Git staging, physical camera testing and Phase 4 development await approval.
