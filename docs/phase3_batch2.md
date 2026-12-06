# Phase 3 Batch 2 Implementation and Validation Report

## Traceability and scope

| Original requirement | Batch 2 coverage |
|---|---|
| FR8 virtual makeup | Adds the original eyeshadow and blush capabilities. Preserves the accepted lipstick entry point and render output. |
| FR9 hair segmentation and FR10 brightness-preserving recolor | Uses the existing Phase 2 soft hair mask and its 224-pixel GrabCut setting. Adds fixed-luminance hair tint. |
| FR12 local catalog | Preserves the 13 lipstick, eyeshadow, blush and hair swatch names and RGB values from `productCatalog.m`. The defaults follow the legacy still demo. Stable IDs, immutable definitions and validation are Python additions. Glasses presets remain for the accessory batch. |
| FR7 localized preservation and FR15 measurement | Verifies effect support and protected-region invariants. Adds a reproducible local comparison and separates render latency from face analysis. |

The mask policies, chroma mapping and diagnostics below are Batch 2 engineering choices. Original requirement wording and later approvals are separated in the Phase 3A traceability report. The effects take precomputed source-space masks and, for blush, the existing cheek landmarks. They can render independently from the same input. Haar is the demo default. Optional neural geometry remains an academic approval item.

## Effect contracts and mathematics

All entry points accept an H×W×3 RGB float32 image in [0, 1] and the existing H×W float32 mask contract. `TintParams` validates a finite encoded sRGB triplet and intensity in [0, 1]. The result owns an image, effective alpha and count of gamut-limited pixels. `LipstickParams` and `LipstickResult` retain their Batch 1 interfaces. Effects leave the input image, geometry and masks intact.

The common kernel decodes covered pixels to linear sRGB. For linear RGB p, let Y(p)=wᵀp and C(p)=p−Y(p)·1, with D65-relative sRGB weights w=(0.2126, 0.7152, 0.0722). Compute a guarded coverage-weighted source mean μ and propose V=α[C(swatch)−C(μ)]. Select the largest g in [0, 1] that keeps p+gV inside the RGB cube. Positive channel shifts give limits (1−pᵢ)/Vᵢ and negative shifts give pᵢ/(−Vᵢ). A shared g preserves the zero-luminance direction and limits chroma without clipping channels independently. Relative Y determines analytic CIELAB L*, so shading and luminance gradients survive within float precision.

For the three new effects, let q be the maximum relevant exclusion mask at a pixel. Cap coverage by G(q)=1−S(clamp(q/0.5,0,1)), where S(t)=t²(3−2t). Coverage reaches exactly zero in marked cores. The smooth cap respects existing soft alpha without applying another spatial blur. Intensity scales the guarded coverage once. Lipstick retains its original hard mouth-core guard and Batch 1 soft coverage behavior.

| Effect | Effective support and local adaptation |
|---|---|
| Eyeshadow | Reuses the Phase 2 eyelid mask derived from the two eye contours and roll. Caps coverage against the eye and eyebrow masks. Iris protection depends on the supplied eye mask. A partially visible lid uses only the available clipped coverage. The renderer adds no second feather and no separate darkening pass. |
| Blush | Reuses the Phase 2 roll-aligned cheek Gaussians. Their working-pixel standard deviations are σₓ=max(4, 0.25·IOD) and σᵧ=max(3.5, 0.19·IOD), with Phase 2 clamping IOD to at least 12 px for these masks. Each Gaussian is centered on its own cheek, bounded by a frame-clipped box near ±2.8σₓ and gated by facial skin. The renderer caps coverage by skin and face oval, fades weights from 0 to their original level between 0.025 and 0.060 to remove the residual crop tail, and protects lips, mouth, eyes, eyebrows and hair. |
| Hair tint | Reuses soft hair coverage and caps it against marked skin, eyes, eyebrows, lips and mouth. The shift preserves the supplied hair luminance pattern and leaves pixels beyond effective support exactly unchanged. The lightest and darkest pixels restrict the chroma step through the same gamut rule. |

Blush uses separate weighted reference colors for each supported cheek. Project each active pixel onto the axis between cheek landmarks and use complementary smooth weights across a midline band spanning 24% of their separation. Outside the band, each side uses its own reference. Within it the two reference colors blend continuously. When only one cheek supplies coverage, its reference is sufficient. If usable anchors are missing or coincident, the supported mask retains a single weighted reference. The renderer draws no new lobe.

Public validation and output copying scan the working frame. Extent and guard work is bounded by the source mask ROI. Conversion, weighted color estimation and gamut limiting operate only on active pixels. Zero intensity and empty effective coverage return byte-identical copies. All outputs use the original pixel coordinates.

## Headless comparison and measurements

```powershell
.\.venv\Scripts\python.exe -B scripts/demo_tints.py --image sample.jpg --iterations 100 --output-dir results/phase3-batch2-tints
```

The output directory must be new. The recorded Haar run uses an 800×750 working image on Windows x64 with an Intel Core i7-12700H, 20 logical CPUs, and one OpenCV thread. Python is 3.11.9, NumPy 2.4.6 and OpenCV 4.14.0. Detection ran once in 233.18 ms and segmentation ran once in 254.89 ms. Each effect reused both results.

Each effect directory under `results/phase3-batch2-tints/` contains `original.png`, `effective-mask.png`, `low.png`, `medium.png`, `high.png`, `alternate-1.png`, `alternate-2.png`, `region-zoom.png`, `spatial-difference.png` and `lightness-difference.png`. The 16-bit difference maps visualize full-strength absolute differences. Their individual scale factors are recorded in `metrics.json`. Measurements use in-memory RGB before export quantization.

All 20 variants had **zero maximum encoded RGB change** outside effective support and in the marked protected cores. Full-strength measurements follow. The raw JSON includes the same measurements for every strength and swatch.

| Effect | Effective pixels | Protected core pixels | Mean / RMS / max abs. ΔL* (×10⁻⁶) | L* gradient RMS before → after | Gamut-limited pixels |
|---|---:|---:|---:|---:|---:|
| Classic Red lipstick | 5,665 | 8 | 0.811 / 0.986 / 2.729 | 2.40890172 → 2.40890170 | 114 (2.01%) |
| Plum eyeshadow | 7,605 | 5,650 | 0.759 / 0.950 / 2.751 | 2.89083043 → 2.89083044 | 0 (0.00%) |
| Rose blush | 38,006 | 154,199 | 0.751 / 0.955 / 2.730 | 2.20692899 → 2.20692900 | 4,932 (12.98%) |
| Honey Blonde hair tint | 185,693 | 96,597 | 0.456 / 0.638 / 2.805 | 4.09632833 → 4.09632833 | 148,546 (80.00%) |

Gradient RMS uses adjacent horizontal and vertical pairs inside each effect support. The greatest full-strength gradient error was 5.10×10⁻⁶ L*. The table counts mask-defined protection over the frame. It measures renderer behavior conditional on the supplied masks.

## CPU performance

Initialization resolves the selected preset and validates its render parameters. The renderers are stateless. The first call and run of 100 warm calls per effect use the same analyzed input, after five discarded warmups. Validation and result allocation count as rendering. Initialization, analysis, exports and profiling are timed separately. The benchmark measures effect-only latency. Full-application frame rates remain unmeasured.

| Effect | Parameter initialization (ms) | First render (ms) | Warm median (ms) | Warm P95 (ms) |
|---|---:|---:|---:|---:|
| Lipstick | 0.021 | 6.11 | 4.96 | 5.78 |
| Eyeshadow | 0.017 | 6.00 | 5.83 | 6.61 |
| Blush | 0.017 | 19.94 | 20.92 | 23.31 |
| Hair tint | 0.017 | 61.95 | 63.17 | 69.52 |

The separate 20-render profiles measured 48.17 ms per render in the inclusive chroma step for hair and 10.99 ms for blush. This step includes transfers, weighted means and gamut limits. Whole-frame input and mask validation took 3.93 ms for hair and 4.17 ms for blush. Blush's spatial side weighting took 0.67 ms. The stages are inclusive, so nested numbers should not be added. The raw JSON records all 400 warm samples and the profile stages. Hair's large support dominates, so reducing redundant active-pixel color conversions would be the first performance investigation if later throughput warrants it.

## Verification and file inventory

| Check | Result |
|---|---|
| Full pytest | 220 passed, including the 169 accepted tests |
| Classical-only pytest | 216 passed, 4 expected optional ONNX skips |
| Batch 1 behavior | All 26 tests retained. All 18 pre-refactor lipstick render digests, effective-mask digests and gamut counts matched across Haar, manual and cached ONNX. |
| Phase 1 Gaussian and high-boost demos | Both passed |
| Phase 2 | Both model files verified offline. All 27 mask and 48 overlay digests matched. |
| Demo artifacts | 40 PNGs decoded successfully. Verified 20 protection summaries and all 400 timing samples. |
| Ruff lint, format and Git whitespace | Passed |

Batch 2 extends the existing unstaged `effects/__init__.py`, `effects/contracts.py` and `effects/makeup.py` to use shared validation and chroma math. The other six Batch 1 files match the pre-change hashes. New files are:

- `src/dsp_facial_studio/effects/tint.py`, `hair.py`, and `catalog.py`
- `tests/test_effects_tints.py`, `tests/test_effects_catalog.py`, and `tests/test_effects_batch2_pipeline.py`
- `scripts/demo_tints.py` and this report

## Remaining limits and recommended Batch 3

Fixed-luminance tint preserves shadows and highlights, which limits how much it can lighten dark hair. The gamut guard reduced the requested chroma shift for 148,546 of 185,693 active pixels (80.00%) in the full-strength Honey Blonde render on the bundled sample.

Anatomical protection depends on segmentation accuracy. The preservation tests verify the pixels marked by the supplied masks. Independent scientific accuracy validation on permission-cleared portraits, physical Windows GUI smoke testing, and academic approval for optional neural geometry remain pending.

Proposed Batch 3 covers FR4 and FR6 through compact inverse translation and radial deformation primitives, the approved expression cues, output-space anchor transport and one composed inverse map. Validate coordinate ramps, bitwise identity, positive sampled Jacobians, bounded displacement and one RGB gather per render before integrating these operations into editing workflows.
