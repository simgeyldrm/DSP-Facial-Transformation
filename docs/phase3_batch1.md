# Phase 3 Batch 1 · Headless lipstick

## Scope

The renderer addresses the lipstick portion of original FR8, the localized
preservation objective represented by FR7, and effect diagnostics for FR15.
It consumes the existing FR1–FR3 image, geometry-derived masks, and provider
workflow. The Phase 3A report traces these IDs to the recovered MATLAB README
and source comments. The gamut strategy and numerical acceptance tests are
Python engineering decisions under the subsequent Batch 1 approval.

## Render contract

Use `render_lipstick(image, masks, LipstickParams(target_rgb, intensity))` from
`dsp_facial_studio.effects`. The image is finite H×W×3 RGB float32 in [0, 1].
The existing Phase 2 `SegmentationMasks` provides H×W float32 lip and mouth masks
in the same working-image coordinates. Swatch RGB and intensity are finite
numbers in [0, 1]. The result owns a same-size RGB float32 image, a float32
effective alpha mask, and the number of alpha-covered pixels that were gamut
limited. Alpha describes the requested edit before gamut limiting.

The caller can reuse a single analysis for any number of swatches or strengths.
The render entry point is headless and performs no detection, segmentation,
image I/O, geometric transformation, or sampling. Geometry stays with the
caller. Zero intensity and empty effective support return exact image copies.
The renderer preserves its input arrays. It copies the source directly and
assigns only positive-alpha pixels. This keeps protected image bytes outside
the edit independent of color conversion, including when the input is a view.

## Math and mask policy

Treat normalized RGB input and swatches as encoded sRGB. Decode a channel c
to linear RGB with c/12.92 for c≤0.04045 and ((c+0.055)/1.055)^2.4 above it.
Use the inverse piecewise transfer to encode the rendered linear RGB. The
decoder assumes sRGB values and does not perform ICC profile management.

For a linear RGB vector p, let Y(p)=wᵀp, where w=(0.2126, 0.7152, 0.0722), and
let C(p)=p−Y(p)·1. Compute the weighted mean of the input pixels using guarded
lip coverage as the weight. At each active pixel, the proposed change is
V=α(C(swatch)−C(weighted mean)). This preserves linear luminance and the spatial
luminance differences that carry shading and texture. The swatch supplies a
chroma direction under this fixed-luminance constraint.

Phase 2 already multiplies the soft outer-lip coverage by one minus the soft
mouth exclusion. Batch 1 retains that coverage. It sets alpha to zero wherever
`inner_mouth_exclusion >= 0.5` and scales the remaining coverage once by
intensity. This provides an exact guard for pixels marked as mouth core without
attenuating soft exclusions a second time. Chin, teeth and tongue protection
depend on the supplied coverage and exclusions.

For each channel with Vᵢ>0, the feasible step is bounded by (1−pᵢ)/Vᵢ. Channels
with Vᵢ<0 give the bound pᵢ/(−Vᵢ). Zero components impose no bound. Set g to the
minimum of those bounds and 1, then render p+gV. A common g preserves the
zero-luminance direction and keeps RGB in gamut. Final clipping only protects
against floating-point roundoff. The reported gamut-limited count is where g<1.
The active-pixel math is linear in the number of covered pixels. Image and mask
validation and output copying also require a full-frame pass.

CIELAB L* is a function of relative luminance Y under a fixed white point.
For this implementation L*=116·cuberoot(Y)−16 above the threshold (6/29)³,
and L*=(29/3)³·Y below it. Consequently the fixed-Y construction also preserves
this analytic D65-relative L*, within floating-point and output quantization
error. The renderer and reported metrics use explicit transfer functions and
float64 arithmetic, with float32 RGB output. OpenCV float32 RGB-to-Lab expects
encoded RGB in [0, 1], gives lightness L* in [0, 100], and uses signed a*/b*
channels with nominal bounds [−127, 127] and no 128 offset. OpenCV's 8-bit
Lab representation scales L* and offsets a*/b*. Its conversion matrix and
approximation can produce different numerical residuals. [OpenCV color conversion reference](https://docs.opencv.org/doc/doxygen/html/de/d25/imgproc_color_conversions.html)

## Reproduce the local demo

From the repository root, use the project environment.

```powershell
.\.venv\Scripts\python.exe -B scripts/demo_lipstick.py --image sample.jpg --provider haar --iterations 100 --output-dir results/phase3-batch1-lipstick
```

The output directory must be new. For a repeat, pick a new path under the
Git-ignored `results/` directory. The script defaults to Haar and analyzes the
working image once. Use `--provider manual --manual-box 206 168 355 355` on the
bundled sample to exercise the manual path. The optional `--provider onnx`
requires academic approval for course use and accepts only an existing verified
local cache.

| Output | Contents |
|---|---|
| `original.png` and `effective-lip-mask.png` | Unedited resized working image and full-strength guarded alpha. |
| `red-low.png`, `red-medium.png`, `red-high.png` | Classic Red at strengths 0.25, 0.60, and 1.00. |
| `burgundy.png`, `coral.png` | Two additional legacy swatches at strength 0.75. |
| `lip-region-zoom.png` | Six matched crops including the source and all renders. |
| `spatial-difference.png`, `lightness-difference.png` | Absolute full-strength differences in encoded RGB and analytic L*. The 16-bit maps are independently scaled from zero to their maxima. The JSON gives both scale factors. |
| `metrics.json` | Per-variant preservation and gamut measurements, raw effect-only timing, analysis timings, and environment metadata. |

The preservation measurements use the in-memory float32 render before 8-bit
RGB export. The gradient measurement uses horizontal and vertical adjacent
pairs with both pixels in the effect support. Lightness maps magnify small
rounding residuals to make them visible. Each map has a distinct scale.

## Measured sample run

The bundled Haar run used an 800×750 working image and one OpenCV thread.
All five variants requested edits at 5,665 pixels. Every variant had zero
encoded RGB change outside support and at all eight explicitly protected
mouth-core pixels. This checks renderer behavior on the supplied masks.

| Variant | Maximum absolute ΔL* | Gamut-limited pixels |
|---|---:|---:|
| Classic Red 0.25 | 2.73×10⁻⁶ | 1 |
| Classic Red 0.60 | 2.63×10⁻⁶ | 48 |
| Classic Red 1.00 | 2.73×10⁻⁶ | 114 |
| Burgundy 0.75 | 2.81×10⁻⁶ | 0 |
| Coral 0.75 | 2.71×10⁻⁶ | 350 |

At full-strength Classic Red, L* gradient RMS was 2.40890172 before the
effect and 2.40890170 after it across 11,146 pairs. The largest pairwise gradient
change was 4.82×10⁻⁶ L*. The effect-only first call took 5.59 ms. After five
discarded warmups, 100 calls took 4.79 ms median and 5.78 ms P95 with the same
masks. Geometry detection and segmentation each ran once, taking 230.09 ms
and 262.89 ms, respectively, outside the effect timing. Effect timing includes
validation and the returned image and mask allocations.

## Regression verification

| Check | Observed result |
|---|---|
| Ruff lint and format | Passed |
| Full pytest | 169 passed, including all 143 previously accepted tests |
| Classical-only pytest | 166 passed, 3 expected ONNX skips |
| Focused Batch 1 checks | 26 passed with Haar, manual, and cached ONNX integration |
| Phase 1 headless Gaussian and high-boost | Both passed |
| Phase 2 integrity and numerical regression | Both cached model files verified offline. All 27 mask and 48 overlay digests matched the accepted baseline. |
| Demo file validation | All 10 PNGs decoded with the expected dimensions and bit depth. All 100 timing samples were present. |
| Git whitespace checks | Passed |

## Files added

- `src/dsp_facial_studio/effects/__init__.py`, `contracts.py`, `color.py`, and
  `makeup.py` in the effects package
- `tests/test_effects_color.py`, `tests/test_effects_makeup.py`, and
  `tests/test_effects_pipeline.py`
- `scripts/demo_lipstick.py` and this report

Existing tracked files were preserved. Independent portrait annotations,
physical Windows GUI testing, and academic approval for optional neural
geometry remain open. The next proposed batch adds eyeshadow, blush, and hair
tint with a validated local preset catalog. The geometric design retains one
composed inverse map and one RGB resampling step for its later batch.
