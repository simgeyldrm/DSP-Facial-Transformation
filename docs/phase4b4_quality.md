# Phase 4B.4 · FR15 implementation and validation

FR15's four original still-image measurements are available in Still Studio, with
local JSON report export and explicit unavailable states. The existing PNG and JPEG
export, spatial and linear-color differences, effective support, and Phase 1
spectral diagnostics remain in place. This checkpoint covers offline engineering
acceptance. Physical Windows and independent validation remain open.

## Original FR15 evidence

The Phase 3A traceability study recovered the original English README from
`cf56a48^:README.txt`. Its file inventory describes `qualityMetrics.m` as
“Changed pixels, PSNR, optional SSIM, correlation (FR15).” Its coverage section
includes processing time and excludes ground-truth segmentation accuracy,
landmark alignment and learned perceptual scores. No separate verbatim grading
specification was found. The imported `253f2be:qualityMetrics.m` comment identifies
the same four metrics. The current original files remain preserved.

The only MATLAB callers are [main.m](../legacy/main.m#L105) and
[smokeTest.m](../legacy/smokeTest.m#L29). Main section 10 exports PNGs and prints
`Changed%`, `PSNR(dB)`, `Face SSIM` and `Correlation` for edited cases. Effect
and detector timings are recorded separately. The smoke test also verifies
zero changed pixels and unit correlation for the unchanged nonconstant sample,
and finite PSNR and correlation for edited samples. Both call sites work on
`im2double` values clamped to [0,1] and a resized working raster from the same
source. Main replicates grayscale input into RGB and downsizes only when the
long side exceeds 800. The test fixture always resizes the bundled sample.

| Requirement | Exact legacy operation | Python implementation |
| --- | --- | --- |
| Changed pixels | `mean(reshape(max(abs(original-processed),[],3)>0.03,[],1))` over the whole raster. Main multiplies by 100 for display. | Same strict threshold and spatial reduction on the original and processed working RGB data. Also reports total pixels and counts. |
| PSNR | `mse = mean(difference(:).^2)` then `10 * log10(1 / max(mse, 1e-12))`. Peak is 1. The denominator floor caps the result at 120 dB, including identity. | Same RGB error aggregation and peak, with a documented removal of the floor. Exact identity is \(+\infty\) dB. |
| Face correlation | `corr2(a,b)` after `rgb2gray` on identical source-box crops. The Pearson denominator vanishes when either gray crop has zero variance. | Same centered Pearson formula, with an explicit `zero_variance` result. |
| Optional face SSIM | `ssim(b,a)` uses toolbox defaults. Only the SSIM call is caught and converted to NaN. | Gaussian population-moment, valid-window SSIM. Explicit statuses cover missing, empty and insufficient crops. No toolbox dependency. |

[Legacy metrics](../legacy/qualityMetrics.m) and [crop helper](../legacy/cropRegion.m).
The English README assumes the Image Processing Toolbox for the original image
operations. The optional `ssim` call and unguarded `corr2` are Image Processing
Toolbox routines. `rgb2gray` is built into the MATLAB versions targeted by the
README. Octave's accepted smoke setup required its image package, and SSIM could
be missing. MATLAB's published defaults include a Gaussian sigma of 1.5, unit
dynamic range for normalized singles and doubles, and the conventional stability
constants. The published toolbox returns a local map the size of the input. The
Python implementation averages only complete in-ROI windows and does not claim
toolbox numerical equivalence. [MATLAB RGB conversion](https://www.mathworks.com/help/matlab/ref/rgb2gray.html)
· [MATLAB corr2](https://www.mathworks.com/help/images/ref/corr2.html)
· [MATLAB SSIM](https://www.mathworks.com/help/images/ref/ssim.html)

## Measurement contract and mathematics

The immutable reference and the accepted processed working raster are nonempty
`H × W × 3` NumPy float32 arrays with RGB channel order, display-referred sRGB
assumption and finite values in [0,1]. No image is silently converted to a
different transfer function, resized, normalized or aligned. Shape, type, range
or finiteness violations produce a validation error. The report's dimensions
are `[height, width]`. The GUI presents width × height. Working-raster numbers
depend on the configured resolution and need not equal native-raster numbers.

- **Change ratio** \(N^{-1}\sum_p[\max_c|B_{pc}-A_{pc}|>0.03]\), with
  float64 subtraction and \(N=HW\). The additional exact count uses \(>0\).
  RGB8 change count compares round-to-nearest-even \(255A,255B\) after the same
  float32 scaling used by export. It describes encoder input. PNG and lossy
  JPEG decoding are separate operations, with existing PNG round-trip tests.
- **MSE and PSNR** use \(M=(3N)^{-1}\sum_{p,c}(A_{pc}-B_{pc})^2\) and
  \(\mathrm{PSNR}=10\log_{10}(1/M)\), with float64 accumulation. MSE counts
  \(3N\) channel samples. Exact matches use \(M=0\) and \(+\infty\) dB, with
  finite values for nonzero representable working errors.
- **Face grayscale** is \(0.298936021293775R'+0.587043074451121G'+0.114020904255103B'\)
  in float64. This is encoded-domain grayscale, distinct from the existing
  linear-light luminance diagnostic. **Face Pearson** uses
  \(\sum(a-\bar a)(b-\bar b)/\sqrt{\sum(a-\bar a)^2\sum(b-\bar b)^2}\).
  Subtraction of a crop anchor before centering preserves exact zero variance
  for constant rasters. The sample count is the number of paired face pixels.
- **Face SSIM** uses the local formula
  \((2\mu_a\mu_b+C_1)(2\sigma_{ab}+C_2)/[(\mu_a^2+\mu_b^2+C_1)(\sigma_a^2+\sigma_b^2+C_2)]\).
  An 11 × 11 normalized separable Gaussian with sigma 1.5 working pixels
  computes the means and population moments \(E[a^2]-E[a]^2\) and
  \(E[ab]-E[a]E[b]\). \(L=1,\ K_1=0.01,\ K_2=0.03,\ C_i=(K_i L)^2\).
  Variance roundoff is clamped at zero and covariance roundoff stays within
  the Cauchy–Schwarz bound. Only complete windows contribute, so OpenCV's
  temporary constant padding never enters the aggregate. The mean of the
  local values uses \((H_\mathrm{ROI}-10)(W_\mathrm{ROI}-10)\) window centers.
  Both ROI dimensions must be at least 11. The definition stays fixed on
  small crops, where SSIM is unavailable.

### Source face region

The MATLAB crop is one-based and inclusive, with starts
\(\max(1,\mathrm{round}(x))\) and ends
\(\min(W,\mathrm{round}(x+w))\), likewise for \(y\).
The Python geometry is zero-based `(x,y,width,height)`. The metric intersects
that rectangle with the working image. For the resulting nonnegative edges,
`r(z) = floor(z+0.5)` replicates the original ties-up rounding after the
one-based offset is accounted for. The half-open bounds are
`[r(x), min(W, r(x+w)+1))` and analogously for rows. Therefore an integral
interior box includes the legacy last column and row. Disjoint or empty
rasterized regions are unavailable. The report records source box,
half-open `[x0,y0,x1,y1]` bounds, pixel count, selected provider and provider
actually used. A manual geometry change triggers a new revision and uses
the new source box. A missing face still permits global metrics. If a warp
displaces facial content, fixed-coordinate SSIM and correlation include that
displacement. The processed face is never independently detected or aligned.

## Still Studio and local report

1. Open a local image or load the bundled sample. Wait for a current render.
2. Open **Quality metrics** in the control pane and click **Calculate metrics**.
3. Inspect whole-image values, the threshold, face crop and provenance. Use
   **Save metrics JSON…** to save the current result.

The bounded Still dispatcher handles the request on its existing session-owning
worker. The worker keeps one read-only accepted float32 render and validates
the source ID, render revision, full recipe and geometry choice before measuring
or exporting it. Measurements use that snapshot with the session's immutable
original. An identity image can trigger one source geometry pass on first
calculation. Subsequent requests reuse the analysis and never segment for
metrics. Image replacement, recipe changes, geometry changes and reset clear
the GUI measurement and reject completions tagged with earlier revisions.
Shutdown discards pending work and retires the worker after active computation.
Failed measurements leave the current render available and can be retried.

The explicit JSON report uses `schema_version: 1` and carries source and revision
IDs, original native dimensions, current recipe and resolved presets, requested
and used geometry providers, working dimensions, region bounds, units, counts,
threshold and the complete SSIM configuration. It contains neither raster data
nor the image's local path. The values describe the in-memory working raster
pair. A finite measurement has `status: "valid"`. Exact-match PSNR has
`status: "positive_infinity", value: null`; the GUI displays **∞ dB**.
Undefined correlation uses `zero_variance`. Other explicit statuses are
`missing_geometry`, `invalid_geometry`, `empty_roi` and `insufficient_roi`.
Invalid inputs raise a validation error. The GUI shows uncalculated fields as
an em dash and enables report export only for a current result. JSON uses
`allow_nan=False`, and the export uses exclusive creation.

## Analytical verification

Independent expectations include a one-channel 0.5 change plus a three-channel
sub-quantization change on a 3 × 7 raster, giving MSE
\((0.25+3\cdot2^{-24})/63\). Only one of the two changed spatial pixels exceeds
the legacy threshold and only one differs after RGB8 quantization.
A constant 0.25-to-0.50 offset gives MSE 0.0625, PSNR \(10\log_{10}(16)\), and
face SSIM \((0.25+10^{-4})/(0.3125+10^{-4})\), with undefined Pearson.
The largest supported 0-to-1 error gives MSE 1 and PSNR 0 dB. The smallest
positive float32 change retains a nonzero MSE and finite PSNR. Separate ramp
fixtures give positive, negative and zero Pearson. Reference checks cover RGB
channel order, strict threshold equality and adjacent representable values.
The SSIM oracle computes every Gaussian window with a direct 2-D kernel and
centered moments on a nonuniform pair. The suite requires agreement to
\(10^{-12}\) and checks that different windows give different scores.

The tests also cover identity on constant and nonconstant arrays, clipped
fractional boxes, empty and tiny crops, mismatched geometry, non-square inputs,
invalid dtype, range, shape and finiteness, unchanged inputs and strict JSON.
Offscreen tests exercise explicit calculation, no recomputation on slider
events, identity display, manual provenance, unavailable and undefined face
states, current-revision export, worker failure, retry, and deterministic stale
suppression for recipe, image, geometry, reset and close. Existing tests are
preserved.

## Effect demonstration

These results use the bundled portrait at 800 × 750 H × W and its existing
Classical Haar analysis. The fixed face crop is `[206,560) × [168,522)`, or
125,316 pixels. All 17 cases had zero maximum RGB difference outside effective
support. Changed % uses 600,000 spatial pixels. Geometry effects contribute
spatial displacement to the paired face statistics.

| Recipe | Changed count | Changed % | RGB8 count | PSNR, dB | Face SSIM | Face Pearson |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Identity | 0 | 0.0000 | 0 | ∞ | 1.000000 | 1.000000 |
| Lipstick, 0.30 | 88 | 0.0147 | 4,012 | 60.3956 | 0.999998 | 1.000000 |
| Lipstick, 0.75 | 2,626 | 0.4377 | 4,299 | 52.4003 | 0.999995 | 0.999999 |
| Eyeshadow | 3,694 | 0.6157 | 5,332 | 45.4564 | 0.999928 | 0.999991 |
| Blush | 18,692 | 3.1153 | 35,597 | 42.5227 | 0.999380 | 0.999962 |
| Hair tint | 156,443 | 26.0738 | 169,724 | 24.3870 | 0.997034 | 0.999526 |
| Hair graying | 142,890 | 23.8150 | 162,295 | 29.5974 | 0.976414 | 0.996054 |
| Skin texture | 137 | 0.0228 | 23,230 | 59.4818 | 0.998523 | 0.999967 |
| Wrinkles | 124 | 0.0207 | 4,678 | 60.8513 | 0.999169 | 0.999974 |
| Smile | 1,022 | 0.1703 | 5,643 | 48.7940 | 0.994224 | 0.999521 |
| Eye enlargement | 6,318 | 1.0530 | 14,309 | 39.1271 | 0.961936 | 0.995812 |
| Face slimming | 114 | 0.0190 | 3,515 | 61.5954 | 0.998078 | 0.999978 |
| Age-specific jaw | 1,690 | 0.2817 | 9,793 | 39.9458 | 0.987178 | 0.996370 |
| Glasses | 20,928 | 3.4880 | 23,634 | 31.2508 | 0.940306 | 0.974498 |
| Combined aging | 143,214 | 23.8690 | 194,497 | 29.6990 | 0.963877 | 0.993226 |
| Combined rejuvenation | 10,795 | 1.7992 | 103,605 | 36.9419 | 0.936394 | 0.993004 |
| Complete mixed recipe | 197,869 | 32.9782 | 244,747 | 26.9820 | 0.898518 | 0.963844 |

The two lipstick runs use the same 5,665 support pixels. Increasing strength
moved more changes above the fixed threshold. Skin texture changed many
encoded pixels while only 137 exceeded 0.03. Hair tint covers a much larger
portion of the frame, while the face crop captures relatively little of it.
These fixture observations do not impose a monotonicity rule on other recipes.

Each recipe has its own output PNG, difference map with fixed gain 6 and
binary effective-support map. [Effect JSON with all values and supports](../results/phase4b4/evidence/effect-measurements.json)
· [Mixed render](../results/phase4b4/evidence/mixed.png)
· [Mixed difference](../results/phase4b4/evidence/mixed-difference.png)
· [Mixed support](../results/phase4b4/evidence/mixed-support.png)
· [Identity Still Studio](../results/phase4b4/evidence/identity-800-100.png)
· [1200 normal-scale Studio](../results/phase4b4/evidence/lipstick-1200-100.png)
· [1200 compact 150% Studio](../results/phase4b4/evidence/lipstick-1200-150.png)
· [Studio JSON export](../results/phase4b4/evidence/lipstick-1200-150-report.json)

## Performance

Windows, Python 3.11.9, NumPy 2.4.6 and OpenCV 4.14.0. Each size uses a fresh
process, one OpenCV thread and OMP, OpenBLAS, MKL and NumExpr thread settings
of 1. The headless workload uses the mixed case at each raster size and its
source face crop (354 × 354 and 530 × 530). Each headless endpoint has 100 warm
samples after five discarded warmups. Values are median / P95 in milliseconds.
Individual rows isolate the specified prepared-input stages. The full set
includes float validation, extraction, RGB8 comparison and all metric
reductions. It starts from already rendered arrays with source geometry and
excludes detection, segmentation, render, export and broad diagnostics.

| CPU endpoint | 800 × 750 | 1,200 × 1,125 |
| --- | ---: | ---: |
| Changed and exact spatial counts from prepared absolute delta | 15.84 / 17.89 | 35.20 / 40.16 |
| MSE and PSNR from prepared signed delta | 0.54 / 0.67 | 1.98 / 2.53 |
| Pearson from prepared grayscale crops | 0.32 / 0.35 | 2.07 / 2.54 |
| SSIM from prepared grayscale crops | 8.84 / 9.61 | 26.48 / 29.90 |
| Complete FR15 set | 57.12 / 69.01 | 122.86 / 135.77 |
| Existing difference, support, linear color and FFT diagnostics | 236.37 / 284.92 | 529.41 / 578.19 |

Offscreen Qt latency starts at measurement submission and ends after result
acceptance and metric label update. Each size/scale has 30 measured lipstick
requests after five warmups. The identity measurement and first render are
outside the timed stream. Each run used one source detection and one
segmentation total. A 5 ms timer samples warm event-loop gaps during the
measurement stream. These observations exclude cold start, physical display
presentation and live-camera throughput.

| Offscreen GUI | Request median / P95 | Timer gaps n | Gap median / P95 | Max gap |
| --- | ---: | ---: | ---: | ---: |
| 800 × 750 at 100% | 47.92 / 66.15 ms | 331 | 5.02 / 7.26 ms | 10.36 ms |
| 1,200 × 1,125 at 100% | 118.93 / 131.39 ms | 747 | 5.01 / 6.28 ms | 10.46 ms |
| 1,200 × 1,125 at 150% | 127.56 / 135.87 ms | 766 | 5.01 / 8.50 ms | 13.28 ms |

| Process | Baseline working / peak MiB | End or active working / peak MiB | Post-close working / peak MiB |
| --- | ---: | ---: | ---: |
| CPU 800 | 62.88 / 62.88 | 257.53 / 344.89 | — |
| CPU 1,200 | 63.01 / 63.01 | 337.93 / 519.55 | — |
| Qt 800, 100% | 75.13 / 75.13 | 324.31 / 356.53 | 269.41 / 356.53 |
| Qt 1,200, 100% | 74.60 / 74.60 | 398.39 / 464.52 | 277.48 / 464.52 |
| Qt 1,200, 150% | 75.58 / 75.58 | 398.84 / 468.84 | 278.23 / 468.84 |

Process peaks include setup and retained arrays. CPU peaks include the
existing FFT diagnostics and the prepared benchmark operands, and are not an
isolated FR15 memory increment. [CPU 800](../results/phase4b4/evidence/cpu-800.json)
· [CPU 1,200](../results/phase4b4/evidence/cpu-1200.json)
· [Qt 800](../results/phase4b4/evidence/gui-800-100.json)
· [Qt 1,200 at 100%](../results/phase4b4/evidence/gui-1200-100.json)
· [Qt 1,200 at 150%](../results/phase4b4/evidence/gui-1200-150.json)

### Reproduction

Use the existing Python environment from the repository root. Choose a new
directory to retain any existing local results.

```powershell
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
.\.venv\Scripts\python.exe -B scripts/demo_quality_metrics.py --mode visual --output-dir results/fr15-repeat
.\.venv\Scripts\python.exe -B scripts/demo_quality_metrics.py --mode cpu --size 800 --output-dir results/fr15-repeat
.\.venv\Scripts\python.exe -B scripts/demo_quality_metrics.py --mode cpu --size 1200 --output-dir results/fr15-repeat
.\.venv\Scripts\python.exe -B scripts/demo_quality_metrics.py --mode gui --size 800 --output-dir results/fr15-repeat
.\.venv\Scripts\python.exe -B scripts/demo_quality_metrics.py --mode gui --size 1200 --scale 1.5 --output-dir results/fr15-repeat
```

## Regression verification and tested snapshot

The audit started from a clean working tree and index on
`feature/dsp-facial-studio-v2` at `ed556196d9619220ec495aff32bf77dc4fd0d490`.
Local main remained at `cf56a48d4370507d67778b1d12235f56e8a2f750`.
All tests ran in the existing environment with offscreen Qt, one OpenCV
thread, and physical camera acquisition blocked. The classical-only process
blocks ONNX Runtime imports. Both offline model checks use the cached files.

| Check | Observed result |
| --- | --- |
| Full pytest | 458 passed in 42.83 s, including all 436 accepted tests. |
| Classical-only pytest | 450 passed and eight expected ONNX skips in 39.20 s. |
| Focused pytest | 110 passed in 27.75 s, including the 88 previously accepted cases, 14 new numerical cases and eight new workspace cases. The 38 prior Phase 4A inspector/vertical-slice cases in this selection remain green. |
| Ruff lint and format | Full checks passed. 97 Python files formatted. |
| Git whitespace and scope | Tracked and new paths checked. Original project, dependency and ignore manifests, transformation algorithms, geometry providers, and camera and live code remain unchanged. Index empty. |
| Phase 1 | Both headless CLI demos passed. Gaussian retained 10.36% and high-boost retained 318.06% of high-frequency energy. |
| Phase 2 | Both cached model integrity checks passed. All 27 mask and 48 overlay digests matched. The original CLI grid replay was pixel-exact and its structural JSON matched exactly. Digest and CLI runs retain their distinct RNG sequencing. |
| Phase 3 | All 18 lipstick records matched. The 40 tint, 77 warp and 33 skin images and corresponding non-timing metrics matched. Still-workflow replay matched 18 PNGs and one JPEG, including all nine image-export quantization checks, with JPEG bytes matching the accepted local fixture. All nine synthetic live scenarios and their 19 images matched. |
| Phase 4A and 4B | Accepted offscreen GUI regressions passed in the focused run. The Phase 4B.1–4B.2 replay matched nine PNGs and both geometry and blank annotation JSONs. The Phase 4B.3 replay matched 29 PNGs and the numerical JSON. |
| Phase 4B.4 visual | 52 headless PNGs and the complete 17-recipe measurement JSON reproduced exactly. Normal and 150% compact offscreen captures were visually inspected. |

References were read from their accepted directories. Replay scripts wrote
only to new Git-ignored output directories. Accepted performance baselines
were preserved. [Full pytest](../results/phase4b4/pytest-full.txt)
· [Classical-only pytest](../results/phase4b4/pytest-classical.txt)
· [Focused pytest](../results/phase4b4/pytest-focused.txt)
· [Regression summary](../results/phase4b4/regression-summary.json)

Git computed the following clean-filtered SHA-1 blobs before and after the
test runs. Both sets matched. The local [final snapshot manifest](../results/phase4b4/final-snapshot.json)
also includes this completed report's blob, generated after the test outcomes
were recorded. All other tracked files at the starting commit were unchanged.

| Status | Path | Git blob SHA-1 | Purpose |
| --- | --- | --- | --- |
| New | `scripts/demo_quality_metrics.py` | `101bfea85b10ea4925d72bb27fdc6ee6dc7ac795` | Reproducible local visual, CPU and GUI evidence. |
| Modified | `src/dsp_facial_studio/effects/metrics.py` | `c2d65b503f58e089f5388fd54f234b4a459c6fed` | FR15 math, states, region and serialization metadata. |
| Modified | `src/dsp_facial_studio/still_session.py` | `c06b305cb5852c6ce65fcbfcafb65a6faca26208` | Measure the accepted raster and export local JSON with existing recipe metadata. |
| Modified | `src/dsp_facial_studio/studio_controls.py` | `ee38b8d1dee343e36dac288e1226b2e7578b30fa` | Metric panel, values and availability labels. |
| Modified | `src/dsp_facial_studio/studio_worker.py` | `7856e94e09459a9115af392817f0fd55834b2fd1` | Bounded worker commands and render ownership checks. |
| Modified | `src/dsp_facial_studio/studio_workspace.py` | `75ae65b6b777fca9dd7b48a8e8561495f3d11b0f` | Action wiring, invalidation and report export. |
| New | `tests/test_quality_metrics.py` | `1f82c8dd78d1912e323abd6f392cfac9a16e90d1` | Analytical tests with an independent SSIM oracle. |
| Modified | `tests/test_studio_workspace.py` | `e6dafd793c8ebfbd1a1d631469dbf632b22829f5` | Offscreen state, concurrency and export tests. |
| New | `docs/phase4b4_quality.md` | Included in the external snapshot manifest above | This report. |

## Requirements traceability

The original anchors come from the Phase 3A study, the recovered README and
[Phase 3 Batch 6](phase3_batch6.md#final-fr1fr15-traceability).

| ID | Original evidence and current scope | Status and outstanding acceptance |
| --- | --- | --- |
| FR1 | `main` file loading and optional camera snapshot | Still file path verified offline. Camera snapshot handoff remains open. |
| FR2 | `detectFace` automatic face and part localization with fallback | Partial. Conservative opt-in image-part heuristic and explicit fallback. Independent nose and mouth accuracy remains open. |
| FR3 | `detectFace` ten reference points | Accepted offline mapping and provenance. Physical and independent verification pending. |
| FR4 | `localWarp`, `localBulge` | Compact inverse mapping verified offline. Sampled Jacobians do not establish global invertibility. |
| FR5 | `ageFace`, `rejuvenateFace` | Accepted offline illustrative texture, tone, wrinkles, hair gray and age shape. No biological age inference. |
| FR6 | `transformFace` expression and shape cues | Classical cues verified offline. Limited by geometry, pose and visibility. |
| FR7 | Local edits and legacy structural comparison proxies | Source immutability, support and spatial similarity verified offline. Independent anatomical and segmentation validation pending. |
| FR8 | `applyLipstick`, `applyEyeshadow`, `applyBlush` | Three original effects verified offline. Protection depends on the masks. |
| FR9 | `hairMask` | Classical segmentation verified structurally. Independent hair annotations pending. |
| FR10 | `recolorHair` | Fixed-luminance tint verified offline. Dark hair has limited lightening and gamut headroom. |
| FR11 | `addGlasses` | Planar glasses and transported anchors verified offline. Fit depends on anchors and visibility. |
| FR12 | `productCatalog` | Local presets and Still Studio controls verified offline. |
| FR13 | `liveTryOn` largest-face lipstick and glasses | Offline synthetic evidence accepted. Live GUI integration and physical camera validation remain open. |
| FR14 | `main` before/after view | Linked Still Studio comparison verified offscreen. Physical synchronized comparison remains open. |
| FR15 | `main` export and timings, `qualityMetrics` four metrics | All four metrics plus current-revision JSON export verified offline. Separate MSE, exact float and RGB8 change counts are supplemental. PNG/JPEG, effect timing and existing spatial and spectral diagnostics are preserved. Physical GUI testing remains open. |

Independent anatomical and segmentation accuracy, physical Windows testing,
and academic approval for optional neural geometry remain pending. Classical
Haar remains the trained default detector and manual geometry provides the
strict non-ML path. Large unchanged regions can dominate PSNR. Intentional
appearance or shape changes can lower similarity, and these measures do not
determine aesthetic quality or biometric identity. The unresolved 456.54 ms
cold-start heartbeat gap remains in Phase 5, with its cause undetermined.

## Proposed Phase 4C scope

Integrate the already accepted bounded FR13 classical live pipeline into the
existing Live Try-On tab. Carry through explicit camera start/stop, selected
preview size, safe fallback, worker/resource cleanup, and separate latency,
displayed FPS and frame-drop counts. Add explicit FR1 snapshot-to-Still Studio
handoff from the accepted camera raster and guard it against stale frames.
Use synthetic sources for offscreen integration and obtain separate
authorization for physical camera validation. Preserve the current FR2
scope, FR14 physical acceptance and existing DSP Laboratory.
