# Phase 4B.3 Implementation and Validation Report

Phase 4B.3 extends illustrative aging and rejuvenation with independently enabled wrinkle, hair-graying and shape components. Existing skin-texture processing, the default Classical Haar provider, and the live workflow retain their accepted behavior. Starting HEAD was `1392a3773360cb360fde3a25f9827bfcb2785556` on `feature/dsp-facial-studio-v2`. Local `main` was `cf56a48d4370507d67778b1d12235f56e8a2f750`. The index and working tree were clean.

## Relevant legacy evidence

The preserved English README at `cf56a48^:README.txt` describes `ageFace.m` as “Texture, soft wrinkle lines, gray hair and jaw movement (FR5).” It describes `rejuvenateFace.m` as “Skin smoothing/brightening and mild geometric changes (FR5).” Its FR5 limitations identify the effects as illustrative and exclude target-age prediction and AI. The Phase 3A audit found no separate verbatim grading specification.

- `ageFace.m` adds a Gaussian high-pass residual within a feathered face ellipse. It uses **three sinusoidal forehead lines** and **two nasolabial-region line segments** with Gaussian distance profiles and multiplicative shading. There is no lateral-eye wrinkle generator. Source centers use face-relative coordinates and thickness is 0.006 face widths. The function then desaturates the entire image, applies a brightness-dependent gray blend in the legacy hair mask, and applies two downward jaw warps.
- `rejuvenateFace.m` intersects a face ellipse with the YCbCr skin mask, smooths the mask, retains 35% of the Gaussian residual, and adds up to 0.04 in encoded image units within that blend. It calls `transformFace.m` with eye and slimming strengths of `0.4 × amount`, giving radial eye strength `0.10 × amount` and lower-face lateral displacement `0.02 × face width × amount`.
- The MATLAB helper chain uses `gaussianBlur.m` with replicated borders, `segmentDistance.m` with clipped segment projection, `hairMask.m` with YCbCr sample and connected-component selection, `skinMask.m` with fixed YCbCr thresholds, and `localWarp.m`/`localBulge.m` with circular quartic falloff and bilinear backward sampling. Legacy deformation calls re-sample sequentially. Phase 3A recorded defects in the preserved ellipse and radial output initialization. The Python path reuses the accepted Batch 3 map and Batch 4 texture policy.

## Implemented mapping and controls

| Original behavior | Phase 4B.3 handling |
| --- | --- |
| Aging texture and rejuvenation smoothing/brightening | The existing Batch 4 constrained multiscale filters, luminance reconstruction, and tone range are reused with unchanged parameters and pixel behavior. |
| Forehead and nasolabial shading | Three rolled forehead waves and two rolled cheek segments, with tapered support and feature protection, driven by a separate Aging checkbox and 0–100% strength. |
| Hair graying | Source-space linear-light reduction of chroma and bounded luminance movement. It has its own Aging checkbox and 0–100% strength. |
| Downward aging jaw movement | Two short roll-aligned jaw translations, with shape strength 0–100% and the existing displacement and sampled Jacobian safeguards. |
| Rejuvenation eye and lower-face movement | Gentle bilateral eye enlargement and inward lower-face cues, using the same Shape checkbox and 0–100% strength in Rejuvenation mode. |

`AdvancedAgeParams` has a shared `SkinEffect` mode and three `[0,1]` strengths (`wrinkles`, `hair_gray`, and `geometry`). All default to zero. Rejuvenation permits only shape among these additions. Simultaneously active skin texture and advanced age settings use the same mode. Older recipes omit the optional `age` field. Texture intensity can be set to zero to operate advanced components independently. The old export manifest is preserved when advanced components are inactive.

Still Studio keeps the existing **Skin texture** page and shared mode selector. Its extra card offers enable switches, percent sliders, and individual reset buttons. The slider settings are displayed numerically. Enabled age components reset off when switching modes. Aging-only controls are disabled in Rejuvenation mode, and the entire set is unavailable when the shared mode is Off. Complete reset returns the source image exactly. Existing availability warnings, synchronized original and edited views, active-revision export, and the bounded background worker remain in use.

## Mathematical and numerical policy

### Wrinkle signal

The face rectangle is roll-aligned about its center using the geometry angle. Let `(u,v)` be normalized coordinates within that rectangle with `(0,0)` at the viewer-left upper corner, and let `W,H` be face dimensions in working pixels. This layer requires both finite, visible viewer-ordered eye anchors, face dimensions of at least 24 pixels, and roll within ±25°. Estimated and manual anchors may qualify. Missing support or geometry skips the layer with diagnostics.

For `i=0,1,2`, the forehead center line is `H(0.08+0.06i) + 0.008W sin(u/0.06+1.7i)`. The lateral envelope starts from `exp[-((u-0.5)/0.17)^2]` and smoothsteps to zero at `u=0.20,0.80`. Paired segments join `(0.40,0.63)` to `(0.33,0.84)`, and `(0.60,0.63)` to `(0.67,0.84)`. Segment distance uses orthogonal projection in pixels. The along-segment fades reach zero at each end over 22% of segment length.

With `τ = max(0.65, 0.006W)`, the transverse profile is `exp[-(d/τ)^2] × smoothstep(3 - |d|/τ)`. Segments use `1.3τ`. The maximum of the five profiles avoids additive overlap. The bounded field is multiplied by existing protected skin coverage (the minimum of face and skin support with soft feature attenuation). Eyes, lids, brows, lips, inner mouth, and hair at or above the protection threshold receive zero weight. At partial weights, attenuation is smooth. There is zero field outside face and skin support and at or beyond the transverse cutoff.

Let `α` be strength × the resulting weight and `Y` the input linear luminance. The requested decrease is `α × min(0.16Y, 0.040)`, capped by minimum RGB channel headroom. Equal channel subtraction preserves linear opponent chroma. The implementation writes only eligible samples and the result is bitwise identical outside effective support and at zero intensity. Mask inaccuracies can still alter appearance on real portraits.

### Hair graying

Let `α` be strength × the current soft hair mask after a smooth gate based on the face oval, skin, eye, eyelid, brow and oral exclusions. The gate is exactly zero at core coverage ≥0.5. With `C = RGBlinear - Y·(1,1,1)`:

- `Y′ = Y + 0.08α(0.33 - Y)`
- `C′ = (1 - 0.85α)C`
- Reconstruct from `Y′·(1,1,1) + gC′` with the largest common gamut-safe `g` in [0,1], then encode sRGB.

At a fixed mask weight, the slope of `Y′` with respect to `Y` lies in [0.92, 1]. The initial illustrative preview used a 0.12 fraction and a neutral target of 0.46. The final 0.08 fraction and 0.33 target reduce the full-strength black-end lift from 0.0552 to 0.0264 linear Y after visual review showed a washed-out cast in dark hair. The chroma path and mask gates remain the same. Dark hair can lift, brighter highlights move gently toward the neutral target, and local brightness variation survives. This pointwise operation has no smoothing step. The bounded neutral contribution is itself in gamut for canonical inputs, with common-ray limiting and final bounded encoding as guards. Hair support can differ around boundaries because of segmentation. The accepted fixed-luminance tint remains untouched. When combined, **hair tint runs first, then graying reduces chroma toward neutral** from the tinted pixels.

### Geometry and landmark transport

Age commands reuse the rolled frame and actual viewport border policy of the existing expression compiler. Aging jaw centers are nominal ((0.20,0.85)) and ((0.80,0.85)) of the face rectangle, with radius (0.25W) and downward displacement (0.04H\times strength). Rejuvenation uses paired eye centers, radial strength (0.10\times strength), and a radius bounded by (0.156W) and the measured eye span. Lower-face centers are nominal ((0.12,0.80)) and ((0.88,0.80)), using radius (0.30W) and inward displacement (0.02W\times strength). Eye enlargement requires a visible eye contour and eligible center. Jaw supports shrink to at most 90% of the nearest currently transported mouth anchor or contour distance. Missing lip geometry skips the jaw cues.

The accepted warp limits each translation to 0.245 of its local radius, uses compact quartic support with image-edge taper, and applies a composite displacement limit of 0.30 facial scales. Face scale is interocular distance when usable, or the existing box-based fallback. Existing expression and face-shape commands are compiled first, followed by age commands. Each later center is transported through existing commands before its primitive is added. All commands share one inverse map and at most one RGB gather. For glasses, anchors move forward by solving the existing inverse-sampling equation. Out-of-bounds samples, excessive displacement and unsafe sampled Jacobians cause the map to be rejected; those checks do not establish global invertibility.

## Composition and invalidation

The ordered stages are **skin texture → wrinkles → hair tint → hair graying → lipstick → eyeshadow → blush → one composed geometric gather → output-space glasses**. The older order and result pixels are identical when the added stages are off. Age shape commands have a separate type, so enumerating the existing geometric effect catalog still returns the same presets.

The existing LRU retains source-dependent wrinkle and hair fields apart from intensity-dependent layer results. A strength change reuses its field and valid upstream color work. Geometry and output-eye keys track only actual geometry commands, so photometric changes can reuse the map and transported anchors. Changing the RGB input to a valid map requires a fresh gather. Shape changes reuse previously rendered photometric layers. Mask replacement invalidates fields and photometric stages while retaining a compatible geometry map and anchor cache. Source or provider changes invalidate the appropriate analysis as before. Age shape with no photometric components requires geometry and can skip segmentation. Parameter edits on an analyzed source reuse geometry and masks; cache-bypassed output is validated against the ordinary path.

## Numerical and visual evidence

The final portrait ran at **800 × 750 H × W** with Classical Haar and classical source masks. At full wrinkle strength the maximum measured linear luminance decrease was **0.03984**, below the 0.040 cap. Full hair graying changed source luminance by **-0.01046 to +0.02634** and the largest linear chroma-norm decrease was **0.11540**. Synthetic RGB ramps measured:

| Patch | Mean linear ΔY | Source luminance span retained | Source chroma norm retained |
| --- | ---: | ---: | ---: |
| dark | 0.02502 | 92.00% | 15.00% |
| medium | 0.01449 | 92.00% | 15.00% |
| light | -0.01930 | 92.00% | 15.00% |

The controlled profile test verified amplitude 1 at the center, the 1/e width, and an exact zero tail from three widths. Band and width scaling agreed on a doubled fixture. The segment tests verified end attenuation. Marked eyes, brows, lips, inner mouth and background samples were bitwise unchanged in the corresponding fixture. A gated offscreen test also verified that an in-flight aging render was rejected after reset, with the newest request restoring the exact source.

| Portrait recipe | Max displacement (px) | Min sampled cell Jacobian | Nonpositive sampled cells | RGB gathers | Changed pixels outside support |
| --- | ---: | ---: | ---: | ---: | ---: |
| Combined aging | 7.456 | 0.7548 | 0 | 1 | 0 |
| Combined rejuvenation | 4.942 | 0.8649 | 0 | 1 | 0 |
| Aging with makeup, tint, smile and glasses | 7.251 | 0.7547 | 0 | 1 | 0 |
| Jaw alone at full strength | 11.471 | 0.6227 | 0 | 1 | 0 |
| Rejuvenation shape alone at full strength | 7.060 | 0.8100 | 0 | 1 | 0 |

The maximum measured forward-solve residual when transporting source landmarks through the styled age recipe was **1.235e-9 px**. This measures agreement with the composed inverse coordinates. Independent anatomical agreement remains unmeasured. Missing source analysis produced exact identity and warnings for wrinkles, gray and geometry. Photo-only stages used zero geometric gathers, and the combined warp cases used one.

The portrait review checked the softened hair lift, local texture retention, tapered wrinkle profiles, restrained shape change, and consistent lighting on the bundled example. Nominal and compact offscreen layouts show both comparison panes, age controls, and per-component reset buttons. The classical masks still govern anatomical protection. These examples provide implementation evidence from one portrait and controlled fixtures.

| Evidence | Local files |
| --- | --- |
| Source and accepted skin-only aging | [Original](../results/phase4b3/final-evidence/original.png), [skin-only](../results/phase4b3/final-evidence/accepted-skin-only.png) |
| Wrinkle intensities and diagnostics | [Low](../results/phase4b3/final-evidence/wrinkles-low.png), [mid](../results/phase4b3/final-evidence/wrinkles-mid.png), [high](../results/phase4b3/final-evidence/wrinkles-high.png), [weight](../results/phase4b3/final-evidence/wrinkle-field.png), [signed luminance](../results/phase4b3/final-evidence/wrinkle-signed-luminance.png) |
| Hair graying intensities and diagnostics | [Low](../results/phase4b3/final-evidence/gray-low.png), [mid](../results/phase4b3/final-evidence/gray-mid.png), [high](../results/phase4b3/final-evidence/gray-high.png), [source hair mask](../results/phase4b3/final-evidence/hair-mask.png), [protected coverage](../results/phase4b3/final-evidence/gray-protected-coverage.png), [chroma decrease](../results/phase4b3/final-evidence/gray-chroma-reduction.png), [signed luminance](../results/phase4b3/final-evidence/gray-signed-luminance.png), [synthetic hair patches](../results/phase4b3/final-evidence/gray-synthetic-patches.png) |
| Isolated age geometry | [Jaw low](../results/phase4b3/final-evidence/jaw-low.png), [mid](../results/phase4b3/final-evidence/jaw-mid.png), [high](../results/phase4b3/final-evidence/jaw-high.png), [displacement](../results/phase4b3/final-evidence/jaw-high-displacement.png), [Jacobian](../results/phase4b3/final-evidence/jaw-high-jacobian.png), [rejuvenation shape](../results/phase4b3/final-evidence/rejuvenation-shape.png), [displacement](../results/phase4b3/final-evidence/rejuvenation-shape-displacement.png), [Jacobian](../results/phase4b3/final-evidence/rejuvenation-shape-jacobian.png) |
| Complete workflows | [Aging](../results/phase4b3/final-evidence/aging.png), [rejuvenation](../results/phase4b3/final-evidence/rejuvenation.png), [aging with makeup, tint, smile and glasses](../results/phase4b3/final-evidence/aging-styled.png), [missing-analysis fallback](../results/phase4b3/final-evidence/missing-analysis.png), [raw measurements](../results/phase4b3/final-evidence/visual-results.json) |
| Actual nominal Still Studio | [Aging](../results/phase4b3/final-evidence/still-aging-normal.png), [compact aging](../results/phase4b3/final-evidence/still-aging-compact-normal.png), [rejuvenation](../results/phase4b3/final-evidence/still-rejuvenation-normal.png) |
| Actual 150% Still Studio | [Aging](../results/phase4b3/final-evidence/still-aging-150percent.png), [compact aging](../results/phase4b3/final-evidence/still-aging-compact-150percent.png), [rejuvenation](../results/phase4b3/final-evidence/still-rejuvenation-150percent.png) |

For signed maps, red is positive, blue is negative, and black is zero. The sampled Jacobian maps show the signed deviation from identity. The synthetic hair image places input on the left, with dark, medium and light material ordered from top to bottom.

## CPU, GUI and memory measurements

The two CPU runs each started a fresh Windows process with Python 3.11.9, NumPy 2.4.6, OpenCV 4.14.0 and OpenCV, OMP, OpenBLAS, MKL and NumExpr limited to one thread each. They used the bundled portrait, warmed the relevant inputs, discarded five additional measurements per stage and recorded individual samples. Resolutions are H × W. Each timing cell shows median / P95 in milliseconds. Image loading and source analysis are outside the measured standalone and composition spans. The representation remained CPU-only.

| Headless endpoint | n | 800 × 750 median / P95 | n | 1,200 × 1,125 median / P95 |
| --- | ---: | ---: | ---: | ---: |
| Wrinkle-field preparation | 100 | 50.52 / 57.50 | 100 | 162.58 / 172.36 |
| Wrinkle render with prepared field | 100 | 5.12 / 6.09 | 100 | 13.30 / 15.84 |
| Hair graying with prepared field | 100 | 82.66 / 94.99 | 100 | 183.08 / 194.85 |
| Age commands and inverse map | 100 | 0.97 / 1.49 | 100 | 4.51 / 5.71 |
| One RGB resampling with prepared map | 100 | 5.02 / 5.92 | 100 | 14.34 / 16.34 |
| Complete age recipe, cache bypass | 20 | 236.57 / 259.90 | 20 | 564.52 / 594.07 |
| Changed gray parameter, cache enabled | 30 | 91.72 / 101.88 | 30 | 207.59 / 222.17 |
| Repeated identical recipe, cache enabled | 30 | 1.35 / 1.53 | 30 | 4.49 / 5.07 |

The cache-bypassed complete recipe includes all three additions, the accepted texture stage and one RGB gather. The isolated resampling benchmark excludes map preparation. The changed-gray run alternates two distinct strengths and still renders the new hair pixels and gathers the adjusted RGB. It reused skin, wrinkles, the hair field, geometry map and output anchors at both sizes. The identical-recipe run measures retrieval of the final cached result and result copying. The cached and bypassed outputs from the same recipe matched exactly. The new headless cost is dominated by field preparation and hair color conversion at the large raster. The GUI test showed one geometry call and one segmentation call across the tested stream of edits.

The offscreen GUI measured submission through acceptance of the displayed worker result for ten real gray-strength edits. At 1,200 × 1,125 the nominal median / P95 was **237.07 / 248.76 ms**, with **240.32 / 255.91 ms** at 150% device scale. These measurements include the Qt dispatch and display-buffer handoff. Physical display presentation remains unmeasured.

Windows process memory is in MiB as **current working set / lifetime peak working set**. The CPU final readings include retained cache and benchmark data. GUI post-close readings include the still-running Qt process. They do not establish a long-run memory bound.

| Process | Baseline | Active or after timed run | Post-close |
| --- | ---: | ---: | ---: |
| Headless 800 × 750 | 62.36 / 63.00 | 324.26 / 374.79 | — |
| Headless 1,200 × 1,125 | 62.57 / 63.14 | 432.48 / 560.17 | — |
| Qt nominal | 75.37 / 75.37 | 460.50 / 542.17 | 277.38 / 542.17 |
| Qt 150% | 75.84 / 75.84 | 463.01 / 548.36 | 278.94 / 548.36 |

Measured final cache retention was **59.04 MiB** and **92.71 MiB** under the existing 128 MiB limit for retained arrays. [800 CPU samples](../results/phase4b3/final-evidence/cpu-800.json) · [1,200 CPU samples](../results/phase4b3/final-evidence/cpu-1200.json) · [Nominal Qt samples](../results/phase4b3/final-evidence/gui-normal.json) · [150% Qt samples](../results/phase4b3/final-evidence/gui-150percent.json)

### Reproduction

Use a fresh output directory under the Git-ignored results folder. Start each command from the repository on the existing Windows environment.

```powershell
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
.\.venv\Scripts\python.exe -B scripts/demo_advanced_age.py --mode visual --output-dir results/fr5-repeat
.\.venv\Scripts\python.exe -B scripts/demo_advanced_age.py --mode cpu --size 800 --output-dir results/fr5-repeat
.\.venv\Scripts\python.exe -B scripts/demo_advanced_age.py --mode cpu --size 1200 --output-dir results/fr5-repeat
.\.venv\Scripts\python.exe -B scripts/demo_advanced_age.py --mode gui --scale 1 --output-dir results/fr5-repeat
.\.venv\Scripts\python.exe -B scripts/demo_advanced_age.py --mode gui --scale 1.5 --output-dir results/fr5-repeat
```

## Regression verification

| Check | Actual result |
| --- | --- |
| Full pytest | **436 passed** in 40.47 s, including all 416 accepted cases. |
| Classical-only pytest | **428 passed, eight expected ONNX skips** in 37.86 s, using an import blocker. |
| Focused verification | **88 passed** in 26.15 s, covering 70 GUI and concurrency cases (including the 68 accepted cases) and 18 advanced age cases. |
| Ruff and Git whitespace | Full lint and format passed. All 94 Python files were formatted. Tracked changes and proposed additions passed Git whitespace checks. |
| Phase 1 | Gaussian and high-boost headless demos passed. High-frequency retention remained 10.36% and 318.06% respectively. |
| Phase 2 | Both cached ONNX models passed their offline integrity checks. All 27 masks and 48 overlay digests matched. |
| Phase 3 effects | All 18 lipstick records, 40 tint images, 77 warp images, 33 multiscale skin images and associated non-timing checks matched. All 19 still workflow images and nine PNG export quantization checks matched. |
| Phase 3 synthetic live | All nine scenarios and 19 decoded images matched their accepted references. Physical camera acquisition stayed inactive. |
| Phase 4A and Phase 4B.1–4B.2 | The GUI, stale behavior, cache, and manual/provider tests passed in the accepted subset. A separate replay reproduced nine facial-part visualization files and both accepted geometry and annotation JSON records. |

The initial warp replay exposed new age commands accidentally appearing in the existing geometric preset enumeration. Age geometry now has a distinct parameter type and the original enumeration stayed intact. The final replay matched all accepted counts and pixels. Accepted reference files were preserved. The final reduction in hair luminance lift affects only the new opt-in gray path. [Local replay outputs](../results/phase4b3/regressions/)

## Files and repository

| File | Change |
| --- | --- |
| `src/dsp_facial_studio/effects/advanced_age.py` | New parameters, field preparation, wrinkle renderer, and hair-graying renderer. |
| `src/dsp_facial_studio/effects/composition.py` | Scoped age stage ordering, geometry hookup, diagnostics, and cache keys. |
| `src/dsp_facial_studio/effects/expressions.py` | Separate age geometry commands within the existing compact warp compiler. |
| `src/dsp_facial_studio/still_session.py` | Geometry preparation for wrinkles with explicit masks and conditional export manifest field. |
| `src/dsp_facial_studio/studio_controls.py` | Independent age control card on the existing Skin texture page. |
| `tests/test_advanced_age.py` | New analytical, composition, cache and export cases. |
| `tests/test_studio_workspace.py` | Offscreen age mode, reset, current export, and stale-result tests. |
| `scripts/demo_advanced_age.py` | New local visual and CPU evidence driver and actual offscreen screenshots. |
| `docs/phase4b3_aging.md` | This implementation and validation report. |

HEAD and `main` remain at the starting checkpoint. The five modified and four new paths are unstaged. All 26 original project paths and dependency and ignore manifests remain unchanged. The accepted skin-texture, fixed-luminance tint, and warp kernels were verified unchanged. All generated evidence is under the ignored `results/` path.

## FR5 status and next approval boundary

FR5’s remaining original effect categories have implementations and offline evidence. Exact encoded-domain brightness changes, legacy global desaturation, and sequential MATLAB interpolation are outside this parity target. Physical Windows acceptance and independent anatomical, wrinkle placement, and segmentation validation remain open. This remains an illustrative effect. Skin texture can amplify image noise in Aging mode. Photometric support depends on masks. Pose, occlusion, clip boundaries, and landmark placement can limit results. Prior limitations on planar glasses, fixed-luminance tint gamut, and global warp invertibility remain in force. Optional ONNX remains disabled by default and subject to academic approval.

FR2 remains partial and FR3 remains an accepted offline milestone. FR1 camera snapshot handoff, FR13 live GUI and camera validation, FR14 physical synchronized comparison, and FR15 legacy metrics remain open. The **456.54 ms cold-start heartbeat gap** remains a Phase 5 investigation item with an undetermined cause.

Proposed **Phase 4B.4** covers FR15 scientific-quality metrics. Establish original changed-pixel thresholds and coordinate and ROI policy, report PSNR with exact-equality handling, define optional face SSIM and face correlation with clear unavailable and flat-crop values, and test all metrics on synthetic identity, known errors and native/working-coordinate fixtures. Interpret these as image comparisons and structural proxies. Geometry-changing edits need clear alignment assumptions. No Phase 4B.4 implementation or physical camera validation was undertaken.
