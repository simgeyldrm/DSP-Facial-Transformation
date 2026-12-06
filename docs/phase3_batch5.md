# Phase 3 Batch 5 implementation and validation

Batch 5 connects the accepted classical renderers to a non-destructive,
local still-image session on `feature/dsp-facial-studio-v2`. The starting
commit was `c6602cf577d5ebfa12b8512cf832e1a1ae476fb6`. The still workflow
is headless.

## Requirements traceability

| Requirement | Evidence and Batch 5 scope |
|---|---|
| FR1 | The original README maps local photo loading to `main.m`. The session uses the existing image loader and defaults to the decoded native size. Camera acquisition remains future work. |
| FR2 | The original fallback is a manually selected face box. The session supports Haar, manual box and landmark overrides, and separately enabled offline ONNX geometry. It reports the selected and actual providers. |
| FR11 | The original `addGlasses.m` scales frames and lenses by eye distance. Batch 5 uses procedural geometry in a rotated two-eye reference frame and places it with output-space eye anchors. |
| FR12 | The original `productCatalog.m` defines 13 tint presets and 2 glasses presets. Batch 5 adds stable identifiers and typed geometry/parameters for both glasses styles while preserving the existing tint registry and APIs. |
| FR14 | `main.m` presents before-and-after images. The new session returns a synchronized source and selected result on the same working-image grid. |
| FR15 | The original still path exports images and calculates quality measurements. The session exports the selected recipe to PNG or JPEG, returns a local manifest, and exposes spatial, linear-color, spectral, geometry and timing diagnostics. |

The original wording is recoverable with `git show 'cf56a48^:README.txt'`.
The [Phase 3A report](../../DSP-Facial-Studio-Phase-3A-Report.md) records the
requirements matrix and composition plan. FR13 live try-on and FR1 camera
capture remain outside this batch.

## Glasses placement, alpha and provenance

Both styles are local procedural assets. Black Frame and Gold Frame use
the names and encoded RGB frame and lens swatches from
`productCatalog.m`. The black rim follows the legacy round motif. The
gold rim has a shallower ellipse. Each style specifies two horizontal
reference-eye coordinates, lens radii, rim and temple dimensions,
and validated scale and opacity controls. There are no downloaded assets.
Default scale is 1.0 with a permitted range of 0.80–1.20 for both styles.
Default opacity is 0.90, with lens opacity of 0.18 scaled by the overall
opacity.

For viewer-relative destination anchors pL and pR, let d = ‖pR − pL‖,
c = (pL + pR)/2, and let R have first column (pR − pL)/d and second
column its perpendicular pointing down at zero roll. The roll is
atan2(pR.y − pL.y, pR.x − pL.x) in pixel coordinates with y pointing
down. If reference anchors are aL and aR and m is their midpoint, the
similarity maps a local point a to c + sR(a − m), with
s = d × user_scale / ‖aR − aL‖. Scale 1.0 places both reference anchors
exactly on their destination eye centers. Other scales resize about the
midpoint.

The renderer inverse-evaluates the similarity on a clipped screen-space
rectangle containing the oval rims, lens interiors, rounded bridge, and
temple segments. Each pixel integrates a fixed 4 × 4 grid of subpixel
material samples. Frame and lens membership are mutually exclusive within
each subpixel, with the frame taking precedence. If F and L are their
fractions and a is overall opacity, the pixel alpha is a(F + qL), where
q is lens opacity. In linear RGB, premultiplied color is
a(F·C_frame + qL·C_lens). Compose it over
(1 − alpha)·C_background, then encode only active pixels to sRGB.
This evaluates the geometry and averages premultiplied material directly.
Transparent subpixels contribute zero color. No intermediate RGB asset
or second photo resampling is involved.

Reject missing, nonfinite, coincident, reversed, or below-4-px anchor
pairs. Centers clipped to the image edge are ambiguous and suppress
placement. A valid frame can extend beyond the image and is clipped.
Confidence below 0.35 suppresses a pair unless both points are manual.
Estimated landmarks require explicit opt-in and produce a warning.
Manual and detected landmark provenance is carried into placement
diagnostics. Placement is a 2D approximation rather than an occlusion
or depth model.

## Composition and render contracts

`EffectRecipe` is immutable. Each optional field is disabled when
absent. It accepts a single skin effect, optional skin sigmas, four
typed tint parameter or preset references, an ordered geometry tuple,
and optional validated glasses settings. Presets may only be used in
their corresponding effect slot. Aging and rejuvenation share one
slot and cannot be applied together in one recipe.

1. Start from an owned RGB float32 source and original-space geometry
   and masks. Zero-intensity and disabled layers bypass processing.
2. Apply aging or rejuvenation, then hair tint, lipstick, eyeshadow,
   and blush. Each stage retains the accepted standalone masks and
   its own hard protection rules. Hair precedes makeup, and the
   makeup sequence follows the MATLAB combined makeup recipe.
   Overlaps use sequential composition: later layers consume the
   incoming RGB and apply their own coverage and gamut rules.
3. Compose ordered geometric primitives into one output-to-source map
   and resample RGB once when it has active support. An unsafe warp
   is skipped with a diagnostic. Compute output eye landmarks with the
   accepted forward transport that solves the inverse-map equation.
   The standalone photo and mask algorithms are unchanged.
4. Place glasses using the output eye anchors and return the selected
   result. Later view or export operations consume this result.
   Geometry support is the actual discrete inverse-map footprint.
   Outside that footprint source colors and masks are already in
   identical coordinates. Inside it geometry already grants support,
   so the support union with source color coverage requires no separate
   mask gather. Glasses alpha contributes the final output-space
   support. Report both the conservative union and the exact changed mask.

`RenderResult` returns owned RGB and support arrays, output eye
anchors and fit, warp bounds and sampled Jacobian diagnostics, explicit
warnings, timings, cache hits/misses and the number of RGB gathers
executed by that call. A cached geometry render can report zero gathers
for the current request while still carrying a geometry diagnostic.
Geometric warping can move pixels protected by an upstream color
effect. Final compositing claims are based on the complete support and
measured final raster.

## Cache and still-session policies

The synchronous session owns one image, provider selection, analysis,
recipe, and composer. The composer snapshots geometry and masks by
value and does not expose mutable render cache arrays. The session
returns copies for editing, comparison and result inspection. Replacing
the source resets the recipe and clears analysis and manual coordinates
even when dimensions are identical. Changing provider, box, point
overrides or fallback policy invalidates the analysis. Manual mode
constructs no automatic detector, and analysis starts only when an
active recipe requires it. Caller-supplied masks satisfy effects that
can run without geometry. ONNX is disabled by default, performs no
downloads, and falls back to Haar when unavailable or no face is found
if fallback is enabled. If provided, a manual box can follow a failed
automatic attempt. With fallback disabled, an unavailable effect
returns a diagnostic. Provider construction is lazy and successfully
created providers persist until session close.

| Changed input | Recomputed work when the required entries fit the cache |
|---|---|
| Glasses style, opacity or scale | Overlay and result. Warped RGB and output anchors are retained. |
| A tint | That color stage and downstream color, gather and overlay. Analysis and the geometry map are retained. |
| Skin strength, gains or lift | Skin recombination and downstream stages. Source analysis and skin decomposition are retained. |
| Skin sigmas | Source skin decomposition and dependent render stages. |
| Geometry settings | Geometry map, gather, transported anchors and glasses. Color stages and analysis are retained. |
| Masks only | Skin/color and downstream render output. Independent geometry map and eye-anchor entries are retained. |
| Source or geometry analysis revision | Every affected stage. An identical image shape cannot reuse another image's entries. |

A render cache has one entry per stage with least-recently-used
eviction. The default cap is 128 MiB of accounted retained array
payload. Shared arrays across stages can be charged more than once.
The cap excludes the current source, provider analysis, caller-owned
copies, native allocations, and transient work. Entries above budget
skip caching, and evicted stages recompute on demand. A zero budget or
`use_cache=False` bypasses render caching. Provider analysis remains
separate. Clearing the cache frees its payload references. Closing a
session releases its source, analysis, renderer and providers.

The API loads local files, selects recipes, resets, compares, analyzes
and exports. Comparison and export use the selected working raster.
Source-space indices are zero-based `(x, y)` pixel centers. A display
client must convert clicks back to that raster before passing manual
points. The default is native decoded size. A longest-side preview
limit uses the existing area downsample. Exporting a reduced raster
requires explicit `allow_working_resolution=True`; the manifest records
native, working and exported dimensions. PNG writes round-to-nearest
8-bit RGB. JPEG writes OpenCV's lossy encoding. Both assume encoded
sRGB and omit source EXIF/ICC metadata. The session refuses the source
path and its existing aliases and uses exclusively created output
files. The manifest records the selected recipe, resolved local
swatches and glasses style, provider, warnings and changed-pixel count.

Spatial difference is maximum absolute encoded RGB difference per pixel.
Relative luminance and chrominance shifts use linear D65-weighted RGB.
The paired FFT diagnostics use the Phase 1 BT.601-weighted encoded-luma
path, shared log scale and Parseval-normalized energy. These measurements
describe a transformation and numerical behavior. Anatomical accuracy
and the realism of an edited portrait require separate evidence.

## Numerical, visual and export evidence

Synthetic anchors (49, 54) and (119, 54) produced an exact 70 px scale
at zero roll. The clipped rotated fixture produced an interocular
scale of 97.4936 px and roll of 26.8279°. Both preserved all pixels
where alpha was zero. The tests separately check alpha at the eye
centers and the partially covered rim against linear-light blends.
A clipped frame matches the corresponding crop of the same frame on
a larger canvas. An overlapping feature fixture moves an eye anchor
and verifies the transported position in the composed glasses result.

On the bundled portrait, the complete recipe changed 272,766 pixels
with an exact zero maximum encoded difference outside composed
support. Geometry used 23,182 destination pixels, had maximum
displacement of 5.3708 px, and sampled cell Jacobian extrema of
0.70636 and 1.24936 with zero nonpositive cells. The observed RGB
gather count was one on the first complete render. Already-cached
repeats executed zero additional gathers.

The complete output's mean linear Y shift was −0.002879. Linear Y
and chrominance RMS shifts were 0.02642 and 0.03355. The Phase 1
high-frequency energy retention was 1.24297 at a Nyquist-normalized
cutoff of 0.15. These values describe intentionally composed changes,
with no aesthetic, accuracy, or identity interpretation.

Nine selected PNG exports decoded exactly to the corresponding
quantized render. The JPEG decoded at the same working size and had
mean absolute encoded RGB error of 0.00577 against the selected float
render. The native image was 1295 × 1214 (H × W), and the demo explicitly
exported at the 800 × 750 working size. All 19 visual files decoded with
the expected shapes and bit depths.

## CPU and memory measurements

The benchmark reused one persistent Haar analysis and one segmentation.
Initial processing took 606.42 ms, with 34.05 ms for file decoding and
working-raster preparation, 281.43 ms for source geometry, and 290.93 ms
for segmentation. The first complete render after analysis took 279.24 ms
and executed one RGB gather. Its inclusive skin stage took 73.92 ms
(decomposition 46.66 ms), hair tint 106.98 ms, lipstick 6.12 ms,
eyeshadow 6.58 ms, blush 23.37 ms, geometry map 3.98 ms, eye transport
0.20 ms, and glasses 36.62 ms.

Each workflow has 100 warm samples after five discarded warmups, at
800 × 750 RGB on Windows x64 with 20 logical CPUs, Python 3.11.9,
NumPy 2.4.6 and OpenCV 4.14.0. OpenCV, OMP, OpenBLAS, MKL and
NumExpr thread settings were one. Each edit group alternates a single
parameter between two values. The uncached group bypasses render
caches and keeps analyzed geometry and masks. Stage timings can
include nested stage timings. The table reports session elapsed time.

| Workflow | Median / P95 (ms) | Geometry / segmentation / RGB gathers per warm request | Working set after (MiB) | Process peak (MiB) |
|---|---:|---:|---:|---:|
| Warm identical complete recipe | 1.43 / 1.77 | 0 / 0 / 0 | 307.54 | 316.89 |
| Lipstick change | 85.53 / 103.36 | 0 / 0 / 1 | 309.63 | 327.96 |
| Skin intensity change | 167.27 / 179.42 | 0 / 0 / 1 | 310.02 | 358.23 |
| Geometry change | 51.50 / 57.45 | 0 / 0 / 1 | 310.49 | 358.23 |
| Glasses-only change | 35.70 / 39.02 | 0 / 0 / 0 | 310.54 | 358.23 |
| Uncached complete render | 215.69 / 231.54 | 0 / 0 / 1 | 234.13 | 358.23 |

The measured working set before image processing was 62.06 MiB. It
reached 310.03 MiB after the first complete render. Peak working set
is the Windows process high-water mark at each checkpoint, not a per-stage
allocation total. The retained render payload for the complete recipe
was 82.62 MiB, below the default 128 MiB cap, and cache accounting
returned zero on close.

All 100 skin edits hit the skin decomposition cache. All 100 glasses
edits hit only the warped RGB and output-eye caches upstream.
An uncached render's largest median stages were hair tint (65.60 ms)
and skin (63.98 ms, including 46.10 ms decomposition). The glasses
stage itself took 27.02 ms median on glasses edits, including subpixel
sampling and blending. Stage data and call counts are in the manifest.
These headless results exclude UI, I/O during render, camera and
application frame rates.

## Reproduction and changed files

Run from the repository root in PowerShell with a fresh local output path:

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
.\.venv\Scripts\python.exe -B scripts/demo_still.py --output-dir results/phase3-batch5-repeat --iterations 100
```

The verified output directory is `results/phase3-batch5-final/`.
It contains `original.png`, both frame styles, the individual and
combined recipes, `before-after.png`, `spatial-difference.png`,
`effective-support.png`, `actual-changed-support.png`,
`fft-shared-scale.png`, the synthetic anchor fixtures with alpha
maps, `complete.jpg` and `metrics.json`. All outputs and rerun
artifacts are local and gitignored.

| Path | Change |
|---|---|
| `src/dsp_facial_studio/core/image_io.py` | Extracted existing area-fit logic for reuse with explicit native-size metadata. |
| `src/dsp_facial_studio/effects/catalog.py` | Added the two validated procedural glasses entries. The tint registry stays compatible. |
| `src/dsp_facial_studio/effects/glasses.py` | Added similarity fitting, clipping, alpha coverage and linear compositing. |
| `src/dsp_facial_studio/effects/composition.py` | Added typed recipes, staged rendering, dependency-aware caching and diagnostics. |
| `src/dsp_facial_studio/effects/metrics.py` | Added synchronized spatial, color and spectral diagnostics. |
| `src/dsp_facial_studio/still_session.py` | Added load, analysis, fallback, editing, reset, comparison, export and lifecycle. |
| `tests/test_glasses.py`, `tests/test_effects_composition.py`, `tests/test_still_session.py` | Added 36 integration and numerical cases. |
| `scripts/demo_still.py`, `docs/phase3_batch5.md` | Added the benchmark, visual evidence script and this report. |

## Regression verification

| Check | Result |
|---|---|
| Full pytest | 339 passed, including all 303 accepted tests. |
| Classical-only pytest | 332 passed, seven expected optional ONNX skips. |
| Ruff lint, format, and Git whitespace | Passed. |
| Phase 1 demos | Gaussian and high-boost passed. |
| Phase 2 offline model integrity and outputs | Both models verified. All 27 mask and 48 overlay digests matched. |
| Batch 1 color | All 18 lipstick renders, effective masks and gamut counts matched. |
| Batch 2, 3 and 4 regression images | All 40, 77 and 33 PNGs, respectively, and compared non-timing metrics matched. |
| Still exports and measurements | All 19 visual files decoded. Nine PNG exports matched exact quantization, and all six 100-sample workflow call-count and cache checks passed. |

## Limitations and proposed Batch 6

Glasses placement depends on eye visibility and landmark accuracy. The
renderer uses a planar fit, with no depth, occlusion or lens distortion
model. Synthetic anchor accuracy and exact outside-support behavior
do not certify real-anatomy fit. No biological age prediction is
provided, and aging may amplify existing noise. Hair tint remains
limited by fixed-luminance gamut. Sampled Jacobians characterize
local deformation, with global invertibility unproven. Independent
anatomical accuracy validation, physical Windows GUI verification,
and academic approval for optional neural geometry remain pending.
The professional GUI remains outside Batch 5.

Proposed Batch 6 addresses FR1 camera acquisition and FR13 live try-on
with explicit consent, device selection, frame ownership, bounded
latency and persistent providers. Reuse the validated standalone and
composition stages with a camera adapter, and verify shutdown and
safe handling of missed detections, device failure and frame drops.
Retain the local-only and offline model constraints. Measure actual
capture-to-display latency on approved hardware before making any
live performance claim.
