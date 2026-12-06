# Phase 3 Batch 3 implementation and validation

Batch 3 delivers the headless classical geometry engine on
`feature/dsp-facial-studio-v2`. It starts from
`d9f0e5a0d95ce7b4fbe5aeaf356d0c6dd163b20d`. The engine consumes the Phase 2
geometry snapshot, performs no detection or I/O, and can reuse a compiled
inverse map across RGB and mask consumers.

## Requirements and MATLAB lineage

| Requirement | Surviving source and approved scope | Batch 3 implementation |
|---|---|---|
| FR4 | Recovered `README.txt` lines 40–41 name “Smooth local translation with backward interp2 mapping” and “Local eye magnification or shrinkage.” | Bounded compact translation and signed radial primitives. Enlargement and reduction operate independently on each available eye. |
| FR6 | Line 42 lists “Smile, eyebrow raise, eye size and lower-face slimming.” Phase 0B adds Sad, Angry, Surprise and Neutral/reset to the Python migration. | Smile, Sad, Angry, Surprise and Neutral, plus independent brow raise, eye enlargement/reduction and face slimming. The presets are deterministic displacement cues. |
| FR7, geometry scope | Original README lines 74–75 identify image similarity and the limits of local editing. | Exact outside-support preservation, local displacement and Jacobian checks, landmark transport and a controlled interpolation experiment. |
| FR14/FR15, headless evidence | The original demo compares before and after and reports measurements. | A reproducible local demonstration and quantitative manifest. The interactive editing workflow and general export remain later work. |

The source text can be recovered with `git show 'cf56a48^:README.txt'`.
The accepted [Phase 3A architecture](../../DSP-Facial-Studio-Phase-3A-Report.md)
and [Phase 0B reference](phase0b_reference.md) document the scope decisions.
Standalone nose shaping and additional jawline presets are optional extensions.
Mouth and cheek edits here implement the approved expression and face-slimming cues.

The legacy `localWarp.m` and `localBulge.m` use one-based backwards
bilinear interpolation inside a circular quartic taper, with coefficients
capped at 0.5. `transformFace.m` applies them successively to RGB, using
axis-aligned eye, brow, mouth and box coordinates. An out-of-domain sample keeps
the current raster value, which can produce boundary discontinuities.
`localBulge.m` can leave part or all of the output unassigned because the
preserved implementation lacks `out = img`. `ageFace.m` uses the same
translation primitive for the jaw, and `rejuvenateFace.m` calls the legacy
eye and slimming adjustments. Those two effects belong to FR5. Batch 3 keeps
the legacy quartic fields, initializes support at identity, and composes on
coordinates before resampling the raster.

## Contracts, mathematics and boundaries

- Working coordinates are zero-based pixel centers `(x, y)` in viewer
  perspective, with x right and y down. Arrays index `[y, x]`. RGB input
  and output are finite float32 `(H, W, 3)` in [0, 1], interpreted as
  display-referred sRGB. The output owns its memory. Map dimensions are
  restricted to 2–32,766 pixels per axis by the OpenCV remapper.
- Each `WarpPrimitive` specifies a finite in-frame center c, radius r of
  at least 3 pixels, and intensity a in [0, 1]. The radius may be at most
  twice the largest canvas dimension. A translation vector d has
  ‖d‖ ≤ 0.25r. A radial coefficient b lies in [−0.35, 0.35].
  A primitive has one motion type.
- Let f(p) = max(0, 1 − ‖p − c‖²/r²)². Let g(p) be the product of the
  relevant edge factors smoothstep(clip(distance/(2r), 0, 1)), with
  smoothstep(t) = t²(3 − 2t). For translation the inverse map is
  S(p) = p − a f(p)g(p)d. For radial scaling it is
  S(p) = p − a b f(p)g(p)(p − c). Positive b magnifies. The field and
  its first derivative vanish at the support boundary. Edge factors
  fix all four image borders and reduce nearby displacement smoothly.
- Given chronological operations A, then B, source coordinates are
  S_A(S_B(p)). Evaluate primitive functions at the running coordinates
  in reverse edit order. Each later facial center is transported through
  the preceding forward edits before its map is defined. The ROI has a
  displacement and cell halo. Effective support is computed from the
  finished float32 maps, where either coordinate differs from identity.
  The moving query coordinates can enter or leave a previous disk.
  Computing support from the original anchor disks alone would miss
  these interactions.
- Decode RGB in the source ROI with the existing sRGB transfer function,
  gather once with `cv2.remap` in linear light, and encode the affected
  values. The map checks enforce in-bounds sampling. The sampler explicitly
  uses replicate as its border mode, with a source ROI that includes
  bilinear neighbors. Output storage starts as an exact copy and only
  effective-support pixels are replaced. Exact integer coordinates copy
  source RGB samples directly. Empty, zero-strength and neutral-only
  recipes bypass RGB resampling, including when geometry is unavailable.
  A requested facial edit with no source geometry raises an error.
- The engine validates finite coordinates and rejects a plan if a sample
  leaves the frame, a displacement exceeds the configured limit, or
  a cell determinant falls outside [0.30, 2.50]. The facial recipe
  displacement limit is 0.30 times the facial scale. For each bilinear
  coordinate cell, the determinant is affine in the cell coordinates
  and its extrema occur at the four corners. The guard checks those
  extrema. These are local discrete checks on the coordinate map, without
  a global invertibility guarantee for rasterization or for arbitrary
  overlapping recipes. Unsafe recipes raise `UnsafeWarpError` for the
  caller to omit or retry at a lower strength.
- For an image with P pixels, a warp ROI of Q pixels and K primitives,
  map composition costs O(KQ) worst case and uses O(Q) map and scratch
  space. One RGB gather costs O(Q) after the owned O(P) output copy and
  input validation. The ROI can include identity pixels between disjoint
  supports. The fixed-point anchor solve has a finite iteration cap.

### Facial presets

The positive local horizontal axis runs from the viewer's left eye to right
eye. The positive perpendicular points down. The facial scale d is the
distance between valid eye centers. When one or both centers are unavailable
the axis comes from Phase 2 roll and the scale is 0.40 times the smaller
visible-box dimension. Widths are measured from projections of visible
contours. The engine uses documented scale-based width estimates when a
contour is absent, and skips narrow or unsupported cues. Clipped border
anchors are treated as unavailable. Each side is evaluated independently.

The table specifies nominal full-strength parameters. `GeometryParams`
defaults to 0.50 and accepts [0, 1]. Directional displacements are
limited to 0.245r before the intensity multiplier.

| Preset or control | Full-strength cue | Radius |
|---|---|---|
| Smile | Mouth corners move outward 0.036d and up 0.048d. | min(0.24d, 0.42 × lip width) |
| Sad | Mouth corners move inward 0.021d and down 0.040d. Inner brows rise 0.027d where supported. | Same mouth radius. Inner brow radius is 0.83 × min(0.32d, 0.70 × brow span). |
| Angry | Inner brows move inward 0.030d and down 0.035d. Eye contours with adequate samples receive radial −0.09. | Inner brow radius and eye radius below. |
| Surprise | Brows rise 0.047d, eyes receive radial +0.20, and an observable lower-lip opening cue moves down 0.012d. | Brow and eye radii below. Lip radius is min(0.20d, 0.40 × lip width). |
| Neutral | The neutral selection contributes no primitive. Replacing the expression selection with Neutral resets its contribution. | — |
| Brow raise | Each available brow rises 0.047d. | min(0.32d, 0.70 × brow span) |
| Eye enlargement / reduction | Signed radial +0.28 / −0.25. | min(0.36d, 0.85 × eye span) |
| Face slimming | Each lower-cheek anchor, between the cheek and chin, moves inward 0.047d. | At most 0.35d, reduced using available source lip geometry. |

Surprise skips the lip cue for estimated contours, a missing measured
opening or an aperture below max(2 px, 0.025d). Its brow and eye cues
still run where supported. The Haar demonstration skips the lip cue.
The renderer resamples only existing pixels and cannot reveal hidden teeth
or oral surfaces.

### Coordinate consistency and ordering

Use `InverseWarp.transform_points` on source landmarks and contours. It
solves each primitive's inverse equation for the output coordinate and
checks the residual. `source_points` evaluates the analytic output-to-source
function for diagnostics. Forward positions from the analytic fields may
differ fractionally from a bilinear raster-map interpolation at subpixels.

Use `resample_soft_mask` for continuous coverage and `resample_labels` for
integer and boolean masks. Coverage is sampled once with the same bilinear
coordinates as the image, without sRGB conversion. Labels take the nearest
source pixel with half ties upward. Both retain identity samples outside
effective support. Keep source `FaceGeometry` and masks in source space.
If an output-space consumer requires geometry, transport and revalidate
its anchors, recompute dependent lengths and roll, and invalidate
provider-specific bounding boxes/dense analyses that have not been rebuilt.
A change to the source dimensions, analysis, anchors or ordered recipe
invalidates the compiled warp. Apply existing color effects in source
coordinates, then perform the shared gather. Place future accessories in
output coordinates. Batch 3 exposes these utilities without integrating an
editing pipeline or changing the color engine.

## Measured deformation and interpolation

The working sample was 800 × 750 pixels with a Haar interocular scale of
140.54 px. The combined recipe applies Smile, Brow Raise, Eye Enlargement,
and Face Slimming, in that order.

| Combined strength | Max displacement | Max / facial scale | Min cell det | P01 | P05 | P50 | Max cell det |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 2.371 px | 1.69% | 0.830 | 0.843 | 0.891 | 1.011 | 1.131 |
| 0.60 | 5.604 px | 3.99% | 0.626 | 0.652 | 0.748 | 1.024 | 1.334 |
| 1.00 | 9.181 px | 6.53% | 0.439 | 0.470 | 0.599 | 1.037 | 1.594 |

Percentiles use cell minima for cells that touch effective support.
Across 28 portrait cases, no sampled cell determinant was nonpositive,
and no sample was out of bounds. Maximum absolute encoded RGB change outside
effective support was zero in every case. The full-strength composite moved
31,982 map samples. Each active portrait render called RGB remap once.
Neutral called it zero times. Landmark round-trip residual peaked at
1.57 × 10⁻⁸ px analytically and 0.00583 px when the inverse map was bilinearly
evaluated on its raster grid, over all portrait cases. These are internal
coordinate-consistency measurements using the given landmarks.

The synthetic comparison uses two opposing half-pixel compact translations
with a center comparison crop of 13 × 13 pixels. The composed coordinate
motion is at most 0.0040 px there.

| Linear-light measurement | Source | One composed RGB gather | Two sequential RGB gathers |
|---|---:|---:|---:|
| Checkerboard horizontal RMS gradient | 1.0000 | 1.0000 | 0.00877 |
| Step edge maximum horizontal gradient | 1.0000 | 1.0000 | 0.50195 |

OpenCV's interpolation quantization rounds the tiny composed motion to an
integer position in the central crop. The sequential path samples twice at
substantial fractional offsets. The two operation sequences use the same
inverse field chain and illustrate the effect of intermediate resampling
on a controlled signal. Active transformations can legitimately change
detail, position and appearance. The comparison does not establish portrait
quality. The continuous analytic linear RGB ramp comparison gave
maximum channel errors of 3.29 × 10⁻⁵, 4.99 × 10⁻⁸ and 1.80 × 10⁻⁵.
A half-pixel soft-mask impulse gave 0.5000, matching its analytic weight.

## CPU performance

100 warm iterations per case after five discarded warmups. Input was
800 × 750 RGB float32. Windows x64, Intel Family 6 Model 154 with 20 logical
CPUs, Python 3.11.9, NumPy 2.4.6 and OpenCV 4.14.0. OpenCV, OMP, OpenBLAS and
MKL thread settings were set to one. The benchmark reuses one Haar analysis
and one source face mask. Construction includes validation, preset
compilation, forward anchor transport and ROI preparation. Composition includes
raster construction, field evaluation and safety checks. Total excludes the
separately timed optional soft-mask transport. Each measurement is effect
latency without decode, detection, segmentation, GUI or export.

| Stage | Smile median / P95 (ms) | Combined median / P95 (ms) |
|---|---:|---:|
| Map construction | 0.233 / 0.323 | 1.187 / 1.717 |
| Map composition and safety | 0.550 / 0.757 | 8.425 / 9.792 |
| RGB resampling | 3.731 / 4.633 | 11.874 / 13.410 |
| Optional soft-mask transport | 0.862 / 1.125 | 1.673 / 2.048 |
| Total geometric-effect latency | 4.516 / 5.774 | 21.531 / 24.329 |

## Reproduction and files

From the repository root in PowerShell, with the existing environment and
a fresh gitignored results directory:

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
.\.venv\Scripts\python.exe -B scripts/demo_warps.py --output-dir results/phase3-batch3-repeat --iterations 100
```

The final run is in `results/phase3-batch3-final/`. It contains
`original.png`, `original-grid.png`, the per-effect folders with all requested
strengths, and `synthetic/checkerboard.png` and `synthetic/step-edge.png`.
Each active effect's `high/` subfolder includes the portrait, deformed grid,
displacement magnitude, minimum cell Jacobian, spatial difference and
region zooms. `metrics.json` records all measurements, scales and ten raw
timing series. All 77 PNGs decoded with the expected dimensions and bit depth.
A separate gitignored `results/phase3-batch3-color-regression/` holds the
regenerated Batch 2 evidence.

New files:

- `src/dsp_facial_studio/effects/warp.py` contains the map and sampler.
- `src/dsp_facial_studio/effects/expressions.py` contains geometric recipes.
- `tests/test_effects_warp.py` and `tests/test_effects_expressions.py`
  exercise analytic fields, boundaries, overlap, sampling and providers.
- `scripts/demo_warps.py` generates the local evidence and raw timings.
- `docs/phase3_batch3.md` is this report.

## Regression verification

| Check | Result |
|---|---|
| Full Ruff lint and format | Both passed. Ruff reported 55 files already formatted. |
| Full pytest | 259 passed, including all 220 previously accepted tests and 39 new cases. |
| Classical-only pytest | 254 passed, five optional ONNX skips. Four are from the accepted suite and one is the new warp integration test. |
| Phase 1 Gaussian and high-boost | Both headless demos passed. Measured high-frequency retention was 10.36% and 318.06%, respectively. |
| Phase 2 model integrity | Both cached models passed offline size and pinned SHA-256 verification. |
| Phase 2 arrays | All 27 mask and 48 overlay digests matched. |
| Accepted color effects | All 18 lipstick image and alpha digests and their gamut counts matched. All 40 Batch 2 PNGs and non-timing effect measurements matched. |
| Git whitespace | The tracked diff and all new files passed. |

## Limits and proposed Batch 4

The geometry operates in 2D and the expression presets demonstrate
directional cues rather than measuring expression realism or biometric identity.
Partial occlusion, poor estimated anchors and profile views remain limitations.
A local warp can move background or other anatomy within its support.
Independent scientific accuracy validation and physical Windows GUI testing
remain pending. Optional neural geometry remains disabled by default and
subject to academic approval. Fixed-luminance hair tint cannot substantially
lighten dark hair. Honey Blonde was gamut-limited on 80.00% of active pixels
on the bundled sample, and anatomical protection depends on segmentation accuracy.

Proposed Batch 4 addresses FR5 through bounded, skin-masked linear-luminance
texture and tone operations for illustrative aging and rejuvenation. Reuse
Phase 1 spatial filters, use an edge-aware luminance base for rejuvenation,
apply optional hair gray in the existing hair-only color path, and reuse the
same warp if a recipe requires geometry. Acceptance should measure aligned
band energy, slanted-edge retention, luminance and gamut bounds, exact
protection outside support, and independent review of appearance where
permission-cleared references become available.
