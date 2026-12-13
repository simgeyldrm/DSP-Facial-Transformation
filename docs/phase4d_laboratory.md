# Phase 4D Scientific DSP Laboratory Implementation and Validation Report

Phase 4D connects the existing DSP Laboratory and Geometry and Segmentation
Inspector to the accepted Still Studio render. The laboratory can work with
its own local image, filter either Still raster, or compare the accepted pair
without changing the Still recipe. The checkpoint covers offline numerical
and offscreen Qt validation.

## Capability inventory

| Reviewed capability | Existing implementation reused | Phase 4D integration |
| --- | --- | --- |
| Legacy MATLAB DSP | `gaussianBlur.m` builds a finite Gaussian with `fspecial` and applies `imfilter(..., 'replicate')`. `ageFace.m` uses a signed image-minus-blur detail plane and `rejuvenateFace.m` reuses Gaussian smoothing for the skin base. | The laboratory exposes the existing Phase 1 separable Python filters and shows the actual kernel frequency response alongside the continuous model. |
| Legacy MATLAB quality analysis | `qualityMetrics.m`, `cropRegion.m`, the main export workflow, and the smoke test establish the four original measurements and the shared face crop. | The pair view invokes the accepted FR15 implementation and distinctly reports its full-image and source-box values. Phase 4B.4 already documents departures from the MATLAB PSNR floor and toolbox SSIM. |
| Phase 1 DSP | Canonical RGB loading, encoded BT.601 grayscale, forward and inverse FFT, shared log-magnitude scale, band energy, signed residual, and optional clipping were available. | Adds centered frequency axes, phase, radial energy with separate DC, Parseval comparisons, residual display, filter response, and lossless evidence export. |
| Phase 2 geometry and masks | Existing provider contracts, classical segmentation, manual geometry, optional neural geometry and cached overlay composition. | The Inspector reads the exact transferred source geometry and masks if that Still revision prepared them. Standalone image inspection remains available. |
| Phase 3 composition | Deterministic recipes, effective write support, output eye anchors, per-pixel RGB differences, linear-light luminance/chroma and spectral diagnostics. | The pair view shows these diagnostics together with FR15 and reuses its two computed spectra. |
| Phases 4A and 4B | The existing asynchronous shell, Inspector with legacy points, partial opt-in facial-part localization, advanced aging and FR15 measurement/export. | Adds source selection, revision/provenance status, evidence export, plots and explanatory tooltips within the existing workspaces. The filters are independent of the facial effects. |
| Phase 4C | Separate live lifecycle, paired preview, bounded delivery, and explicit camera-to-Still snapshot handoff. | The same explicit laboratory transfer applies after Still Studio accepts an in-memory source. Lab activation does not create a camera session. |

[Original Gaussian](../legacy/gaussianBlur.m) · [Original aging](../legacy/ageFace.m) ·
[Original rejuvenation](../legacy/rejuvenateFace.m) · [Original metrics](../legacy/qualityMetrics.m) ·
[Geometry provenance](phase4b_geometry.md) · [FR15 conventions](phase4b4_quality.md) ·
[Live architecture](phase4c_live.md)

Unavailable data is identified at the point of use. An identity render can
have no prepared geometry, a face ROI may be too small for SSIM, and a
zero-variance crop has undefined Pearson correlation. Transported source masks
are unavailable. The only output-coordinate landmarks exposed here are the
output eye anchors already supplied by the accepted renderer.

## Workflow and revision contract

1. Launch using the existing environment from the repository root.
   ```powershell
   .\.venv\Scripts\python.exe -m dsp_facial_studio.app
   ```
2. Open **DSP Laboratory**. **Load Image…** works independently of Still
   Studio. To import a Still render, wait for Still Studio to finish, choose
   **Still Studio original**, **Still Studio processed**, or **Still Studio
   pair**, then select **Use source**.
3. Choose **Images / FFT**, **Phase / residual**, **Energy / response** or
   **Effect comparison**. Pair mode compares the exact accepted rasters and
   disables experiment controls. Single-image modes apply independent filter
   settings to their selected working raster.
4. Select **Inspect source** to see geometry and masks on the original source
   raster. Select **Return to local image** to resume independent inspection.
   A source or recipe edit in Still marks a pinned analysis as an earlier
   revision. **Use source** explicitly refreshes it.
5. Select **Export evidence…** for the current analysis. Choose a new local
   ZIP filename. No evidence is saved automatically.

The Still render worker owns the accepted RGB, changed-pixel support and
effective write support. The transfer request uses the same source ID, render
revision, recipe and geometry choice as the accepted render. It exposes
read-only raster views and detached copies of existing geometry and masks.
There is no new detection, segmentation, resize or render during transfer.
The Still queue and each science lane allow one running and one pending
request. A pending analysis request can be replaced by the latest request.
Overlapping Still exports and metric calls are gated while Still is transferring
a snapshot. A Still edit supersedes a pending transfer, and a laboratory
result is accepted only for its current request ID. An accepted pinned
revision can remain visible when Still changes, with a historical label
and export disabled. Work underway can finish during close, but its result
has no display destination once shutdown begins.

FFT, filtering, phase, radial aggregation, FR15 and scientific ZIP serialization
run off the GUI thread. Plotting, raster presentation and widget updates run
in Qt. During preparation of a ZIP for a Still source, a source/revision edit
or window close cancels publication if it occurs before the final write check.
The source snapshot is internally consistent for the entire export. At most
the current Lab pin and a separately selected Inspector pin can be retained
by those workspaces.

## Mathematical conventions

- **Sampling and RGB.** The working raster has shape `H × W × 3`, encoded
  RGB, float32, with nominal component range [0, 1]. Report dimensions are
  [height, width]. GUI dimensions use width × height. A local file and a Still
  transfer each use their already-established working size. Frequencies refer
  to the working grid. Resizing changes sampling and does not recover native
  image frequencies.
- **Spatial filter.** For positive sigma, radius is `max(1, ceil(3σ))`
  working pixels. Tap `g[n]` is `exp(-n²/(2σ²))` divided by the discrete
  sum over the support. Sigma zero is the delta. The same normalized float64
  taps are applied separably to rows and columns with half-sample symmetric
  `reflect` boundaries. The Phase 1 implementation returns float32 rasters
  and runs in O(HWK) for kernel width K. MATLAB uses replicated boundaries.
- **Filter experiment.** `L = Gσ * X`, `R = X − L` and
  `B = X + kR`. Sigma changes in steps of 0.25, with range 0–12 pixels.
  Boost gain changes in steps of 0.1, with range 0–3. High-pass retains signed
  numerical values. Its RGB preview uses `clip(R + 0.5, 0, 1)`; the signed
  residual plot uses a symmetric BT.601 range about zero. High-boost clips
  components only when **Clip boost** is selected and reports the resulting
  count. The RGB preview has display bounds even when the exported result
  and its FFT retain out-of-range values.
- **Frequency response.** The plotted horizontal cut has `fy = 0`, so the
  separable vertical DC factor is one. The implemented kernel gives
  `Gd(f) = Σₙ g[n] cos(2πfn)`. The continuous comparison is
  `Gc(f) = exp(-2π²σ²f²)`. The low-pass gain is G, high-pass gain is
  `1 − G`, and high-boost gain is `1 + k(1 − G)`. The two-dimensional
  Gaussian response is the product of the axes. These curves model the
  shift-invariant kernel away from reflected borders. Output clipping is a
  nonlinear step outside that response.
- **Fourier transform.** The forward DFT is unnormalized with negative
  exponential sign, the inverse uses positive sign and divides by `HW`.
  `fftshift` centers DC after the forward FFT, and `ifftshift` precedes
  the inverse. The axes are `fftshift(fftfreq(W))` and
  `fftshift(fftfreq(H))`, in cycles per working pixel. The analysis channel
  uses display-referred BT.601 coefficients (0.299, 0.587, 0.114). Signed
  residual and unclipped boost use the unclipped float64 channel. The
  accepted normal path forms float32 grayscale before transforming at
  float64 input precision.
- **Magnitude and phase.** The underlying spectrum retains complex
  coefficients. Each compared log-magnitude panel divides `ln(1 + |F|)`
  by the same maximum across both panels, with a safe zero-spectrum case.
  The phase plot uses `arg(F)` in radians and hides bins at or under
  float64 epsilon times the larger of one and the two peak magnitudes.
  Those bins appear as NaN in the numerical phase arrays.
- **Energy.** Each bin contributes `|F|²/(HW)²` to mean-square energy.
  The reported absolute Parseval error compares its sum with the working
  analysis channel's spatial mean square. The radial plot sums that energy
  over 64 equal-width rings from radius zero to `sqrt(0.5)` cycles per
  pixel, with DC displayed separately. The accepted whole-spectrum totals
  still include DC. The high-band criterion is `2 sqrt(fx² + fy²) > 0.15`,
  equivalent to radius greater than **0.075 cycles per working pixel**.
  The Phase 1 denominator floor is 10⁻¹⁸, with smaller or equal denominators
  reported as undefined. When the reference is above that floor, the dB
  readout is `10 log10(max(high-band retention, 10⁻¹⁵))`.

## Geometry, effect similarity and export

Geometry uses zero-based `(x,y)` working pixels, from the source image's
top left, with positive y down. Viewer-relative labels and all ten legacy
formulas retain the Phase 4B convention. The Inspector shows the bounding
box, points, per-point provenance, contours and the existing face, skin,
hair, lips, inner-mouth exclusion, eye, eyelid, eyebrow, cheek and combined
mask views. Source masks are soft membership weights where applicable.
They describe the source raster even when the displayed effect comparison
includes a geometric warp. The output eye anchors and composed output write
support have their own coordinate labels. They do not imply that an
individual source mask was transported. Compact inverse maps sample the source
at output coordinates and the existing renderer gathers RGB at most once.

The effect comparison reports `max(abs(ΔRGB))` on the full raster as an
image and the maximum outside effective support as a separate value.
`max(abs(ΔRGB)) > 0.03` is the strict changed-pixel predicate and
`> 0` defines the exact-change count. The accepted FR15 path accumulates
MSE in float64 over all RGB components. PSNR uses peak one and positive
infinity for zero MSE. Face metrics use the shared inclusive-endpoint
source-box crop. Pearson uses encoded grayscale and is undefined for zero
variance. SSIM averages valid 11 × 11 Gaussian windows with sigma 1.5,
K1 0.01, K2 0.03 and Gaussian-weighted population moments. These values
describe reproducible image similarity and are insufficient to infer
anatomical accuracy, aesthetic quality or personal identity. Separate
effect diagnostics use linear-light RGB and the existing luminance and
opponent-chroma shift definitions. No histogram metric was added.

`analysis.json` in the ZIP records the dimensions, analysis channel,
frequency and filter conventions, source name, Still source and render
revisions, recipe, geometry/provenance, available anchors, applicable FR15
ROI and scientific measurements. Nonfinite scalar states have a JSON
`null` value and explicit status. `rasters.npz` preserves original and
result rasters, the complex spectra, phase, common log magnitude and radial
energy, and the signed residual/response or difference/support when
applicable. A PNG screenshot provides evidence of the display only.

## Numerical results

The 48 × 80 sinusoid used the exact analytic generator
`0.5 + 0.2 cos(2π·9x/80)`. The two strongest non-DC bins were `(24,31)`
and `(24,49)` in (row,column), at ±0.1125 cycles per working pixel. Mean
square was 0.270000000590, and the DC term was 0.250000000745. Absolute
Parseval error was 5.55 × 10⁻¹⁷ on each raster. The inverse reconstruction
had maximum real error 2.91 × 10⁻⁸ against the float64 generator and maximum
imaginary residual 2.78 × 10⁻¹⁷.

An independent direct complex transform of the spatial response to a
centered 65 × 65 unit impulse checked all 257 plotted frequency samples.
At sigma 1.35 and high-boost k 1.25, the largest absolute response errors
were 9.91 × 10⁻⁹ for Gaussian, 1.74 × 10⁻⁸ for signed high-pass, and
3.41 × 10⁻⁸ for unclipped high-boost. A constant fixture verified zero AC,
zero high-pass output and undefined output phase. A checkerboard fixture
verified raw positive and negative high-pass values and explicit high-boost
clipping. The focused suite includes strict ZIP/JSON round-trip, source
immutability and exact FR15-payload equivalence.

[Machine-readable analytical fixtures](../results/phase4d/final-evidence/analytical-fixtures.json)

## Offline visual verification

The evidence uses the bundled portrait and two offscreen Qt scales. The
mixed recipe combines lipstick, hair tint, a geometric expression and
procedural glasses. Screenshots are actual widget captures. The identity
pair shows absent geometry and infinite PSNR, the mixed pair uses one
magnitude scale, and the stale case retains its original render revision
with export unavailable.

| Evidence | Normal 100% | Compact 150% |
| --- | --- | --- |
| Local image and Gaussian low-pass | [PNG](../results/phase4d/final-evidence/01-local-gaussian-100.png) | [PNG](../results/phase4d/final-evidence/01-local-gaussian-150.png) |
| Signed high-pass and phase | [PNG](../results/phase4d/final-evidence/02-signed-high-pass-phase-100.png) | [PNG](../results/phase4d/final-evidence/02-signed-high-pass-phase-150.png) |
| Unclipped high-boost | [PNG](../results/phase4d/final-evidence/03-high-boost-unclipped-100.png) | [PNG](../results/phase4d/final-evidence/03-high-boost-unclipped-150.png) |
| Radial energy and discrete/ideal response | [PNG](../results/phase4d/final-evidence/04-radial-discrete-response-100.png) | [PNG](../results/phase4d/final-evidence/04-radial-discrete-response-150.png) |
| Identity and unavailable face metrics | [PNG](../results/phase4d/final-evidence/05-identity-unavailable-geometry-100.png) | [PNG](../results/phase4d/final-evidence/05-identity-unavailable-geometry-150.png) |
| Inspector with unavailable source geometry | [PNG](../results/phase4d/final-evidence/06-unavailable-inspector-100.png) | [PNG](../results/phase4d/final-evidence/06-unavailable-inspector-150.png) |
| Explicit Still original transfer | [PNG](../results/phase4d/final-evidence/07-still-original-100.png) | [PNG](../results/phase4d/final-evidence/07-still-original-150.png) |
| Explicit Still processed transfer | [PNG](../results/phase4d/final-evidence/08-still-processed-100.png) | [PNG](../results/phase4d/final-evidence/08-still-processed-150.png) |
| Mixed pair and common-scale spectra | [PNG](../results/phase4d/final-evidence/09-mixed-common-spectra-100.png) | [PNG](../results/phase4d/final-evidence/09-mixed-common-spectra-150.png) |
| Mixed pair, difference, support and FR15 | [PNG](../results/phase4d/final-evidence/10-mixed-fr15-difference-support-100.png) | [PNG](../results/phase4d/final-evidence/10-mixed-fr15-difference-support-150.png) |
| Source hair mask, box and legacy points | [PNG](../results/phase4d/final-evidence/11-source-hair-legacy-points-100.png) | [PNG](../results/phase4d/final-evidence/11-source-hair-legacy-points-150.png) |
| Source mask contours and protection | [PNG](../results/phase4d/final-evidence/12-source-combined-protection-100.png) | [PNG](../results/phase4d/final-evidence/12-source-combined-protection-150.png) |
| Earlier pinned revision with export disabled | [PNG](../results/phase4d/final-evidence/13-pinned-earlier-revision-100.png) | [PNG](../results/phase4d/final-evidence/13-pinned-earlier-revision-150.png) |

The actual Qt grabs were 1280 × 840 and 1133 × 1035 device pixels.
The compact view wraps the metrics and the legacy point list scrolls.
Fourier bins outside the populated square are blank plot padding used
to preserve equal axis scale. The signed residual and phase use display
palettes; the evidence bundle contains the underlying numeric arrays.
On the pictured mixed pair, 174,289 of 600,000 pixels exceeded 0.03
(29.0482%), 218,188 changed exactly, MSE was 0.00309355, PSNR was
25.0954 dB, face SSIM was 0.947777 and face Pearson was 0.990767. The
maximum RGB difference outside support was exactly zero.

[Normal screenshot index](../results/phase4d/final-evidence/screens-100.json) ·
[Compact screenshot index](../results/phase4d/final-evidence/screens-150.json) ·
[Mixed portrait numerical evidence ZIP](../results/phase4d/final-evidence/mixed-800.zip)

The local reproducer takes a fresh evidence destination.
```powershell
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
$py='.\.venv\Scripts\python.exe'
$out='results/phase4d/reproduction'
& $py -B scripts/demo_scientific_lab.py --mode numerical --output-dir $out
& $py -B scripts/demo_scientific_lab.py --mode gui --scale 1.5 --iterations 0 --output-dir $out
foreach($size in @(800, 1200)) {
    & $py -B scripts/demo_scientific_lab.py --mode cpu --limit $size --iterations 30 --output-dir $out
    & $py -B scripts/demo_scientific_lab.py --mode gui --limit $size --iterations 20 --output-dir $out
}
```

## Performance

The bundled portrait was prepared at 800 × 750 and 1200 × 1125 (height ×
width) in fresh Windows Python 3.11.9 processes. OpenCV and the recorded
OMP, OpenBLAS, MKL and NumExpr thread settings were one. The headless
stages followed five warmups with 30 measured iterations each. The Qt run
followed three warmups per operation with 20 measured iterations each.
All durations use `perf_counter_ns`. Values below are median / P95 in ms.

| Operation | 800 × 750 | 1200 × 1125 |
| --- | ---: | ---: |
| Input BT.601 conversion and centered FFT | 22.29 / 26.49 | 54.76 / 57.80 |
| Shared log-magnitude preparation from existing spectra | 20.55 / 24.64 | 46.77 / 50.67 |
| Gaussian filter calculation, sigma 2 | 34.82 / 40.64 | 79.61 / 84.70 |
| Filtered FFT, common log magnitude and band energy, with input FFT cached | 65.76 / 74.79 | 149.53 / 160.11 |
| Headless paired comparison, including FFT, phase, radial energy and FR15 | 382.08 / 433.99 | 844.62 / 875.39 |
| Qt local filter request to accepted result | 189.26 / 197.97 | 425.57 / 464.54 |
| Qt pair-science request to accepted result | 372.43 / 386.57 | 847.19 / 948.38 |
| Explicit Still handoff to accepted Lab result | 387.51 / 401.17 | 875.77 / 980.26 |

The Qt endpoints are science request submission and completion of the
accepted result's widget updates. Handoff also includes the Still worker
dispatch, snapshot preparation and scheduling of the science request.
Physical display presentation, prior Still rendering and ZIP writing are
outside these timings. Benchmark entry to the Laboratory and the Inspector
was lazy at both sizes, with zero requests and no active laboratory worker
before activation. First local requests took 247.53 ms and 546.71 ms,
respectively. A slider burst reached one waiting request at both sizes.
The Still render and Inspector also use bounded background dispatch.

| Event-loop timer, nominal 5 ms | 800 × 750 | 1200 × 1125 |
| --- | ---: | ---: |
| Cold first request, N | 49 | 107 |
| Cold median / P95 / max (ms) | 5.03 / 7.26 / 28.09 | 5.02 / 6.47 / 33.54 |
| Warm workload and transitions, N | 2,779 | 6,298 |
| Warm median / P95 / max (ms) | 5.01 / 5.92 / 21.73 | 5.00 / 6.04 / 34.63 |

| Windows process memory | 800 × 750 | 1200 × 1125 |
| --- | ---: | ---: |
| Headless working set after the run (MiB) | 303.03 | 414.12 |
| Headless peak working set (MiB) | 395.12 | 618.84 |
| Qt working set before Lab activation (MiB) | 169.51 | 201.95 |
| Qt working set before/after 24 workspace transitions (MiB) | 499.12 / 499.15 | 633.01 / 633.15 |
| Qt peak working set through the transition loop (MiB) | 562.87 | 769.49 |

The 800-pixel Qt run included evidence capture and ZIP serialization before
the timing loop. The 1200-pixel run measured the library and GUI without
the screenshot/export sequence. Peak working set is the Windows process
high-water mark, so the two GUI peaks describe their respective workflows.
These are still-image CPU and offscreen Qt timings. The transition probe is
a bounded sample of residence. It does not establish long-term memory
behavior or give a physical preview frame rate.

[CPU 800 raw samples](../results/phase4d/final-evidence/cpu-800.json) ·
[CPU 1200 raw samples](../results/phase4d/final-evidence/cpu-1200.json) ·
[GUI 800 raw samples](../results/phase4d/final-evidence/gui-800.json) ·
[GUI 1200 raw samples](../results/phase4d/final-evidence/gui-1200.json)

## Regression verification

| Check | Result |
| --- | --- |
| Full pytest | **486 passed in 68.24 s**, including the 473 previously accepted cases and 13 new laboratory cases. |
| Classical-only pytest | **478 passed, eight expected ONNX skips in 57.62 s**. ONNX Runtime imports were deliberately blocked. |
| Focused pytest | **138 passed in 44.03 s**, including all 125 previously accepted focused cases and 13 laboratory cases. The run used the full suite's file order. |
| Ruff and Git whitespace | Full lint and formatting checks passed for the 106 Python files. Git whitespace checks covered tracked and new paths. |
| Phase 1 | Gaussian and high-boost headless demos passed. The bundled portrait's high-frequency retention was 10.36% and 318.06%, respectively. |
| Offline model integrity | Both cached models, YuNet and Face Landmarker, passed verification. Downloads were disabled. |
| Phase 2 | All 27 mask and 48 overlay digests matched. The original validation CLI's PNG grid and structural JSON matched exactly. |
| Phase 3 | All 18 lipstick regressions, 40 tint images, 77 geometry images and 33 multiscale skin images matched. The 18 still PNGs, nine PNG export comparisons and the JPEG fixture matched. Nine synthetic live scenarios and their 19 saved images matched. |
| Phase 4A and Phase 4B.1–4B.2 | Accepted scientific workspace, shell and GUI concurrency tests passed. Nine geometry PNGs and the geometry and blank annotation JSONs matched. |
| Phase 4B.3 | All 29 advanced-aging PNGs and exact numerical JSON matched. |
| Phase 4B.4 | All 52 FR15 PNGs and exact measurement JSON across 17 recipes matched. |
| Phase 4C | All 15 accepted Live Try-On GUI cases passed in the full and focused suites. An additional synthetic Qt replay matched 22 lifecycle and applied-effect fields across 11 captures. Its frame timings are run-dependent. |

An initial focused run with a different file order stopped producing
progress after the Inspector cases and was interrupted. The focused
rerun used the full suite's file order with timeout diagnostics.
The executable blobs matched across the runs. The reason for the stall
remains undetermined.

[Full pytest](../results/phase4d/pytest-full.txt) ·
[Classical-only pytest](../results/phase4d/pytest-classical.txt) ·
[Focused pytest](../results/phase4d/pytest-focused-ordered.txt) ·
[Ruff lint](../results/phase4d/ruff-check.txt) ·
[Ruff format](../results/phase4d/ruff-format.txt) ·
[Accepted baseline replay summary](../results/phase4d/regression-summary.json) ·
[Synthetic Qt replay index](../results/phase4d/phase4c-visual/visual-100.json)

## Changed files and tested snapshot

The work started with a clean tree and empty index at
`2638729c2b3cd8cd7e1e17956412366afa0f94ad` on
`feature/dsp-facial-studio-v2`. The local `main` ref is
`cf56a48d4370507d67778b1d12235f56e8a2f750`. The 26 original tracked
project paths, dependency and ignore manifests, camera/lifecycle files,
geometry providers, segmentation and accepted facial transformations were
preserved. The two changes under `effects/` expose source analysis and
reuse precomputed spectra in a diagnostic. All 12 proposed files are
unstaged. Generated evidence is under an ignored result directory.

| Status | Path | Tested Git blob SHA-1 | Purpose |
| --- | --- | --- | --- |
| Added | `scripts/demo_scientific_lab.py` | `6b1c9b599ae7ff3576c4da71aa9de6122b27d84b` | Reproduce analytical fixtures, screenshots and resolution benchmarks. |
| Modified | `src/dsp_facial_studio/app.py` | `00bfeeece66b9ac337ff35455bd46eb6f3913195` | Connect the existing application panels, filter sources and local evidence. |
| Modified | `src/dsp_facial_studio/effects/composition.py` | `8c56e5b3e5a5280b77cacf577ce4df9715187745` | Return detached source geometry and masks for inspection. |
| Modified | `src/dsp_facial_studio/effects/metrics.py` | `9e7448b0cb5c728973f4f1a21ac0644db725ba4b` | Allow diagnostics to reuse the prepared FFT pair. |
| Added | `src/dsp_facial_studio/scientific_lab.py` | `1d17392f8deac63528c400022ad0d42663a17f7b` | Implement the laboratory numerical results, snapshot contract and strict ZIP export. |
| Modified | `src/dsp_facial_studio/still_session.py` | `82faa0e3218abc7996c3ab9bb17cc36a3b085258` | Pin the accepted Still raster and source metadata without additional analysis. |
| Added | `src/dsp_facial_studio/studio_laboratory.py` | `e4295a552a33617e9c74ef32132784b237b201b3` | Present phase, response, energy, support and effect metrics. |
| Modified | `src/dsp_facial_studio/studio_science.py` | `c67e020aba3997704904728e7e26a16c2e784042` | Use the bounded background lane for transfers and exports with no file-engine creation needed. |
| Modified | `src/dsp_facial_studio/studio_worker.py` | `2977c20351ed754f0bc52012a0f459f81647e1f9` | Dispatch accepted snapshots by render key and protect transferred arrays. |
| Modified | `src/dsp_facial_studio/studio_workspace.py` | `7733d276ca35221e667a9a24c7f7f49d0c249a71` | Emit revision and transfer state and prevent overlapping Still jobs from replacing a transfer. |
| Added | `tests/test_scientific_lab.py` | `1acaf8f4e61028f909ca6461e94e166a1ea61b6a` | Verify the analytical fixtures, strict export and revision-safe integration. |
| Added | `docs/phase4d_laboratory.md` | In the final snapshot manifest | Separately hashed report. |

[Final snapshot with per-file counts and the report hash](../results/phase4d/final-snapshot.json)

## Original requirement traceability

| ID | Available offline | Outstanding |
| --- | --- | --- |
| FR1 | Local image loading and explicit camera-preview snapshot handoff to editable Still Studio. An accepted in-memory source can use the Laboratory. | Physical camera handoff and Windows acceptance. |
| FR2 | Baseline Haar, manual fallback and opt-in image-part localization retain their provenance. | Partial. Automatic nose/mouth parity and independent localization accuracy. |
| FR3 | Ten legacy reference points with the accepted formulas, order and provenance. Source-coordinate inspection works on a Still transfer. | Physical and independent verification. |
| FR4 | Compact inverse warping and at most one geometric RGB resampling for a composed render. | Sampled checks leave global invertibility unproven. |
| FR5 | Texture, tone, procedural wrinkles, hair graying and age-specific geometry have offline implementation evidence. | Illustrative effects, with physical and independent validation pending. |
| FR6 | Classical expression and shape controls in Still Studio. | Pose, geometry and visibility constrain results. Missing content is not synthesized. |
| FR7 | Source immutability, exact preservation outside support, and reproducible structural diagnostics. | Independent anatomical and mask validation. |
| FR8 | Still lipstick, eyeshadow and blush, plus Live Try-On lipstick. | Physical and independent appearance validation. Feature protection depends on masks. |
| FR9 | Classical hair segmentation and source-coordinate inspection. | Independent hair annotations and coverage checks on both sides. |
| FR10 | Fixed-luminance hair tint. | The existing documented gamut limit applies. Dark hair is difficult to lighten with fixed luminance. |
| FR11 | Planar glasses placement in Still Studio and Live Try-On. | Physical fit across visibility, anchor reliability and pose variations. |
| FR12 | Local presets and desktop controls. | Physical control and usability acceptance. |
| FR13 | Explicit camera lifecycle, synchronized preview, bounded delivery, lipstick and glasses under synthetic-source validation. | Physical device behavior, driver retirement, latency, displayed FPS and drops. |
| FR14 | Accepted offline linked and synchronized Still comparison. The Lab independently shows its pinned scientific comparison. | Physical Windows verification of synchronization. |
| FR15 | Offline changed-pixel ratio, PSNR, face SSIM and face correlation, including revision-safe export and the new readout. | Physical Windows acceptance. Metrics remain resolution-, crop- and content-dependent. |

## Limitations and proposed Phase 4E protocol

Independent anatomical and segmentation evaluations and academic approval
for optional neural geometry remain open. Classical Haar remains the default,
the image-part variant remains opt-in, and the manual path is still available
for operation without a trained detector. Reported comparisons are limited
to the chosen working dimensions and sample data. Qualitative segmentation,
pose sensitivity, planar glasses fitting, illustrative aging, hair gamut and
unproven global warp invertibility remain documented in their accepted stages.
Neither offscreen Qt evidence nor synthetic delivery establishes physical
acceptance. The **456.54 ms cold-start heartbeat gap** remains a Phase 5
investigation item. Its cause is undetermined.

Subject to separate Phase 4E approval:

1. Use a physical Windows display at 100% and 150%, including the compact
   layout, and exercise keyboard access, linked pan/zoom, scientific
   transitions, current and stale measurement/export states, PNG comparison
   and FR15 empty/identity behavior. Record workspace size, device scaling
   and observations with the bundled portrait.
2. With separate camera consent, verify explicit permission and Start,
   stable preview, Stop, Restart, switching tabs and close during capture.
   Test permission denied, a busy device, disconnect/reconnect and driver
   failure. Give priority to an indefinitely blocked native read and
   verify whether the application can retire or recover the device under
   the accepted policy. Record whether the camera is released before
   another application opens it.
3. On approved hardware and a consenting subject, verify paired frame
   provenance, stale snapshot rejection, unmodified fallback under lost
   geometry, and snapshot handoff to an independently editable Still recipe.
   Log capture-to-display latency, displayed FPS and dropped frames as
   distinct measurements with resolution, backend and driver settings.
   Keep evidence local and save imagery only with explicit consent.
4. Keep independent, permission-cleared reference annotations separate
   from predictions. Log anatomical, segmentation and academic acceptance
   separately from the physical product checklist.
