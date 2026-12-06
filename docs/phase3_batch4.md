# Phase 3 Batch 4 implementation and validation

Batch 4 implements headless, skin-masked detail enhancement and attenuation
on `feature/dsp-facial-studio-v2` from
`99073d252b504c3c732371bd6969bbaca5c60966`. The renderer consumes Phase 2
segmentation masks and reuses the Phase 1 Gaussian kernel and the accepted
sRGB color functions.

## Requirements and scope

| Source | Batch 4 coverage |
|---|---|
| FR5. Recovered README lists “Texture, soft wrinkle lines, gray hair and jaw movement” for aging and “Skin smoothing/brightening and mild geometric changes” for rejuvenation. | Implements illustrative skin texture enhancement, attenuation and an optional local lift. Procedural wrinkle overlays, hair graying and geometry edits remain outside this skin-only batch. |
| FR7. Original requirements describe local edits and image-similarity proxies. | Tests exact unchanged pixels outside the mask, bounded detail, retained linear chrominance and controlled edge behavior. |
| FR14 and FR15 evidence. The legacy demo compares and measures effect results. | Delivers local raster comparisons, quantitative diagnostics and stage-level CPU samples. These outputs exercise the headless effects. |

Recover the README with `git show 'cf56a48^:README.txt'`. The
[Phase 3A architecture report](../../DSP-Facial-Studio-Phase-3A-Report.md)
proposes bounded local detail, edge-aware smoothing and protected features.
The explicit two-band control, normalized filtering and benchmark are
engineering additions approved for Batch 4.

Legacy `ageFace.m` adds an RGB high-boost residual, applies procedural
line shading, desaturates the whole image, and alters hair and jaw geometry.
Legacy `rejuvenateFace.m` blends a Gaussian-smoothed RGB image with the
original under a softened skin mask, adds a lift and requests geometric
changes. Batch 4 keeps the local detail principle, separates texture from a
bounded neutral lift, and restricts both filter participation and output to
the supplied skin support.

## Formulation and parameter decisions

- Work in source coordinates. Decode normalized sRGB into float64
  linear RGB. Relative luminance is Y = 0.2126R + 0.7152G + 0.0722B under
  the D65 working assumption. Chrominance is the linear-RGB residual
  C = RGB − Y. Y is relative luminance. CIELAB L* is perceptual lightness.
- Let P be the maximum of the eye, eyelid, eyebrow, outer-lip,
  inner-mouth and hair masks. Define
  W = min(skin, face oval) × (1 − smoothstep(clip(P/0.5, 0, 1))).
  Set W to zero at P ≥ 0.5, where the face oval is zero and where W
  is below 10⁻⁶. Mask values are already soft and no extra feathering is
  applied. Marked core features and supplied background pixels are
  bitwise identical. Their color values do not enter the normalized
  filters or the edge guard. Skin-side soft weights can still affect
  neighboring estimates, as intended by their coverage values.
- For each sigma, Nσ(Y)=Gσ(WY)/Gσ(W), falling back to the local Y when
  the denominator is below 10⁻⁶. Use the existing normalized,
  separable, float64 Gaussian kernel at radius ceil(3σ), with half-sample
  reflective boundary conditions. Evaluate a padded support ROI with
  the full broader-radius halo. The ROI equivalence test compares the
  active values against a full-image evaluation at the image edge.
- Default fine sigma is clip(0.006w, 0.65, 3) px, and default medium
  sigma is clip(0.017w, 1.4, 8) px. Here w is the width of the face
  oval at membership ≥ 0.5. The lower bounds serve small or partial
  faces. Explicit `SkinScales` allows 0.45–8 px and requires medium
  sigma greater than fine sigma.
- B = N₂(Y), D_f = Y − N₁(Y), and D_m = N₁(Y) − B. Reconstruction
  B + D_m + D_f = Y is additive, including where the filters differ
  near a mask boundary. Replace the residual gains independently
  via R = (g_f − 1)D_f + (g_m − 1)D_m. A local edge weight E fades
  the detail increment using the eligible-sample luminance range over
  the broader kernel footprint. E is one up to a range of 0.12, zero
  from 0.32, and smoothly transitions in between.
- The requested change in Y is
  Δ = intensity × W × clip(E·R + 4tY(1−Y), −0.045, 0.045).
  The neutral lift t defaults to zero and is available for rejuvenation
  in [0, 0.025]. This term tapers at black and white. The edge weight
  gates detail only. Both effects accept continuous intensity in [0, 1].
- Limit Δ to [−Y, 1−Y], then to [−min(RGB), 1−max(RGB)]. Add the same
  feasible increment to all three linear channels before re-encoding.
  This preserves chrominance and attenuates the requested luminance
  shift when a channel reaches a gamut boundary. Diagnostics report the
  detail-cap count, Y-limited count, additional chroma-headroom count,
  their range-limited union, percentage of eligible pixels and retained
  gain on limited pixels. A few pixels can appear in both component counts.
  Independent channels are clipped only to guard rounding at the boundary.
- The output starts as a copy of the source. Only pixels with a
  meaningful feasible increment are encoded. Zero intensity and
  empty support skip the filters and return exact RGB values.
  For N pixels, Q pixels in the padded ROI, and kernel widths k₁
  and k₂, preparation costs O(N + (k₁ + k₂)Q) with separable
  convolution and separable local extrema. It uses O(N + Q) space.
  Applying a prepared analysis costs O(N + Q), including the owned
  output array. RGB conversion uses only eligible ROI pixels.

| Effect | Default fine / medium gains | Allowed fine / medium gains | Tone lift |
|---|---:|---:|---|
| Aging | 1.35 / 1.18 | [1.00, 1.70] / [1.00, 1.40] | 0 |
| Rejuvenation | 0.55 / 0.82 | [0.35, 1.00] / [0.65, 1.00] | [0, 0.025] |

`render_skin_texture` is the one-off API. `prepare_skin_texture`
snapshots the source and analysis arrays. `apply_skin_texture` can reuse
them for either effect and changes to intensity, gains or lift. A
change in source, masks, image shape or sigmas requires re-preparation.
Tests verify cached and fresh results match bit for bit when the original
caller-owned image and masks are subsequently modified.

## Frequency interpretation and synthetic results

On uniform full skin support, with the edge gate fully passing and the
increment and gamut guards inactive, the response at spatial frequency
f is 1 + intensity × [(g_f−1)(1−G₁(f)) + (g_m−1)(G₁(f)−G₂(f))].
Each two-dimensional G is the product of the truncated discrete
one-dimensional kernel transforms. The base passes lower frequencies,
the medium residual has a band-pass response, and the fine residual
is high-pass. At DC the detail response is unity. With spatial weights,
edge gates or limits active, a single global transfer function does not
describe the renderer.

The measurements use 1 and 3 px sigmas, amplitude 0.012 Y around 0.32,
and intensity 0.82. Fits use 256 central samples beyond the broad
kernel halo and compare against the cosine transform of the actual
normalized kernel.

| Horizontal frequency (cycles/pixel) | Aging predicted / measured | Rejuvenation predicted / measured |
|---:|---:|---:|
| 0.0234375 | 1.01503268 / 1.01503282 | 0.98408651 / 0.98408658 |
| 0.0937500 | 1.13892249 / 1.13892284 | 0.84805150 / 0.84805169 |
| 0.2812500 | 1.25784793 / 1.25784670 | 0.67735147 / 0.67735130 |

Maximum gain error was 1.24 × 10⁻⁶. The isolated broad Gaussian impulse
matched the float64 outer-product kernel with zero observed error.
On the 0.18-to-0.75 Y step at full strength, both effects kept the
edge gradient unchanged with zero overshoot, undershoot, or halo.
Suppressing the edge guard in the same calculation produced a 0.045 Y
maximum halo for both. Controlled additive noise with input standard
deviation 0.007998 Y had standard-deviation ratios of 1.3196 for aging
and 0.6027 for rejuvenation. Aging's gain also boosts existing noise.
The measured bounds apply to these fixtures.

## Portrait measurements

The Haar demonstration uses the bundled sample at 800 × 750 RGB.
There are 95,729 eligible output pixels and 502,417 explicitly protected
pixels including background. The sigmas are 1.956 and 5.542 px.
Low, medium and high strengths are 0.25, 0.60 and 1.00. The default
comparisons use zero tone lift. One example explicitly enables the lift.

Weighted detail RMS uses output bands recomputed under the same
coverage and sigmas. Gradient RMS uses neighboring pairs weighted by
their smaller coverage. The listed gradient is horizontal. Both
directions are in the manifest. Chrominance deviation takes the
maximum absolute channel change of C in linear RGB.

| Variant | Fine / medium RMS (Y) | Horizontal gradient RMS (Y) | Coverage-weighted mean ΔY | Max chrominance deviation | Range-limited eligible pixels |
|---|---:|---:|---:|---:|---:|
| Original | 0.013630 / 0.018746 | 0.016691 | — | — | — |
| Aging 0.25 | 0.013820 / 0.018791 | 0.016909 | +4.42 × 10⁻⁶ | 8.86 × 10⁻⁸ | 192 (0.201%) |
| Aging 0.60 | 0.014097 / 0.018855 | 0.017230 | +1.34 × 10⁻⁵ | 8.46 × 10⁻⁸ | 559 (0.584%) |
| Aging 1.00 | 0.014428 / 0.018928 | 0.017614 | +2.71 × 10⁻⁵ | 9.17 × 10⁻⁸ | 980 (1.024%) |
| Rejuvenation 0.25 | 0.013401 / 0.018696 | 0.016426 | −4.39 × 10⁻⁶ | 8.66 × 10⁻⁸ | 0 |
| Rejuvenation 0.60 | 0.013102 / 0.018628 | 0.016084 | −1.05 × 10⁻⁵ | 8.48 × 10⁻⁸ | 0 |
| Rejuvenation 1.00 | 0.012795 / 0.018553 | 0.015736 | −1.75 × 10⁻⁵ | 8.50 × 10⁻⁸ | 0 |

All six default variants had zero encoded pixel change outside
effective support and zero change inside explicitly protected
regions. Portrait reconstruction error was 1.74 × 10⁻¹⁷ Y.
There were zero detail-cap hits at the default gains. Of the 980
range-limited pixels for full-strength aging, 515 hit the luminance
range and 940 hit additional channel headroom. Range-limited pixels
retained a mean 54.0% of their requested increment, with a minimum
of zero.

The FFT comparison uses a fixed 64 × 64 crop at source (355, 326).
Mean crop coverage was 0.9953, minimum 0.9724, and no protected pixels
were present. No mask multiplication is applied to the spectrum input.
Subtract the two-dimensional Hann-weighted mean, multiply by the
same separable Hann window and divide squared FFT magnitude by
N·sum(window²). Display uses a shared peak and range [−65, 0] dB.
The radial bands below are [0, 0.0625), [0.0625, 0.1875), and
[0.1875, √0.5] cycles/pixel, with the upper bound including the
diagonal corner. Crop choice, window leakage and the spatial
effect mask can influence measured energy. These repeated localized
measurements describe texture change, with realistic appearance left
for independent review.

| Variant | Low energy (Y²) | Medium energy (Y²) | High energy (Y²) |
|---|---:|---:|---:|
| Original | 0.00974243 | 0.00027344 | 0.00008288 |
| Aging 1.00 | 0.00973727 | 0.00027416 | 0.00008345 |
| Rejuvenation 1.00 | 0.00974826 | 0.00027277 | 0.00008225 |

## CPU benchmark

100 warm runs per effect and mode at intensity 0.60 with five discarded
warmups. Input was 800 × 750 RGB float32 on Windows x64, Intel Family 6
Model 154 with 20 logical CPUs, Python 3.11.9, NumPy 2.4.6 and OpenCV
4.14.0. OpenCV, OMP, OpenBLAS and MKL thread settings were one.
One Haar analysis and one source mask were reused. Timings cover
effect latency, with image loading, provider inference, segmentation,
GUI and export outside the measured interval. Stage medians are
independent and need not sum to the median total.

| Stage | Aging median / P95 (ms) | Rejuvenation median / P95 (ms) |
|---|---:|---:|
| Effective mask and ROI | 11.64 / 13.15 | 11.73 / 13.23 |
| Color conversion | 15.33 / 17.50 | 15.27 / 17.94 |
| Gaussian decomposition | 12.62 / 15.15 | 12.57 / 14.84 |
| Edge guard | 8.17 / 9.25 | 8.19 / 9.50 |
| Detail recombination | 2.47 / 3.03 | 2.36 / 2.98 |
| Dynamic range and gamut | 7.95 / 9.94 | 7.90 / 8.99 |
| Full fresh effect | 64.79 / 71.91 | 64.78 / 71.96 |
| Effect reusing decomposition | 17.77 / 19.20 | 18.86 / 21.84 |

The prepared path keeps the same immutable analysis while varying rendering
parameters. Its benchmark includes output copying, recombination, gamut
limiting and encoding. All stage and total samples are in the JSON manifest.

## Reproduction and files

From the repository root in PowerShell:

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
.\.venv\Scripts\python.exe -B scripts/demo_skin_texture.py --output-dir results/phase3-batch4-repeat --iterations 100
```

The verified outputs are in gitignored `results/phase3-batch4-final/`.
Masks and source layers are `effective-skin.png`, `protected-regions.png`,
`base.png`, `fine-detail.png`, `medium-detail.png` and
`edge-detail-weight.png`. Each portrait variant has a spatial difference
and local detail-energy map. The latter shows a 9 × 9 weighted mean
of D_f² + D_m². `aging-skin-zoom.png` and `rejuvenation-skin-zoom.png`
use the same spectral ROI as `spectra-shared-scale.png`. The
`synthetic/` subfolder contains the sinusoid, step and noise fixtures.
All 33 PNGs decoded successfully. `metrics.json` contains the
measurements and raw timings.

New files:

- `src/dsp_facial_studio/effects/age.py` implements the two skin effects.
- `tests/test_effects_age.py` exercises mathematical, mask and provider behavior.
- `scripts/demo_skin_texture.py` generates local evidence and benchmarks.
- `docs/phase3_batch4.md` records this validation.

## Regression verification

| Check | Result |
|---|---|
| Ruff lint and format | Both passed. |
| Full pytest | 303 passed, including the 259 accepted tests and 44 new cases. |
| Classical-only pytest | 297 passed, six expected optional ONNX skips. |
| Phase 1 Gaussian and high-boost demos | Both passed. High-frequency retention was 10.36% and 318.06%, respectively. |
| Phase 2 | Both cached models matched offline size and SHA-256 checks. All 27 mask and 48 overlay digests matched. |
| Batch 1 lipstick | All 18 rendered and effective-mask digests and gamut counts matched. |
| Batch 2 and 3 images | All 40 Batch 2 and 77 Batch 3 PNGs were pixel-identical. Non-timing effect measurements matched. |
| Git whitespace | Passed for the tracked diff and all new files. |

## Limitations and proposed Batch 5

The renderer adjusts existing texture and tone. It supplies no biological
age model or future appearance estimate. Enhancement can also raise
existing noise. The strong-edge fixture establishes behavior at one
contrasted step. Real facial edges and skin coverage introduce more
variation. Protection is conditional on supplied masks, which may miss
features. High-frequency energy is a signal measurement and by itself
does not establish the realism of either effect.

Independent scientific accuracy validation, physical Windows GUI testing,
and academic approval of optional neural geometry remain pending.
Neural geometry remains disabled by default. Prior geometry checks
characterize local deformation, with global invertibility unproven.
The prior Honey Blonde gamut result and dark-hair lightening limitation
remain documented in [Batch 2](phase3_batch2.md).

Proposed Batch 5 covers FR11, FR14 and the still-image portion of FR15.
It would place glasses using transported eye anchors, integrate the
non-destructive still workflow and add local comparison and exports.
Verification should cover fitting, reset, source/result synchronization,
export round trips and physical GUI checks.
