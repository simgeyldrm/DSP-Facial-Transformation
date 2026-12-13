# Phase 4B.1–4B.2 · Facial-part localization and legacy landmarks

## Original requirements and MATLAB audit

The imported `detectFace.m` comment at `253f2be` reads “Find the largest face and eye/nose/mouth regions (FR2, FR3).” The recovered English README at `cf56a48^:README.txt`, line 9, says “If automatic detection fails, drag a rectangle around the face.” Line 71 reads “10 reference points derived from boxes, not a dense facial landmark mesh.” Lines 28–29 add that live try-on uses the largest detected face and skips frames without a detection. The complete Phase 3A report identifies these as surviving evidence. No separate verbatim grading specification is available. The [original repository README](../legacy/README.original.md) is preserved.

MATLAB accepts a supplied face box before invoking `FrontalFaceCART` with merge threshold 6. On detection error or empty results, it returns empty in silent/live mode or obtains a rounded interactive rectangle in still mode. It selects maximum width × height, taking the first tie in detector order. The private `detectPart` function is in `detectFace.m`, with no standalone file. It rounds both crop endpoints, clamps the start to 1 and the end to the raster size, and indexes them inclusively. It selects the largest detected part and translates it back by crop origin minus one. An exception or empty result keeps the corresponding fallback. A detected eye pair is split into two equal-width eye boxes.

| Part | Legacy search rectangle | Fallback rectangle |
| --- | --- | --- |
| Eyes | `(x, y+.15h, w, .40h)`, EyePairBig | `(x+.17w, y+.31h, .26w, .14h)` and `(x+.57w, y+.31h, .26w, .14h)` |
| Nose | `(x+.20w, y+.35h, .60w, .40h)`, Nose | `(x+.38w, y+.45h, .24w, .25h)` |
| Mouth | `(x, y+.62h, w, .38h)`, Mouth | `(x+.30w, y+.74h, .40w, .20h)` |

### Ten points in assignment order

Use face origin `(x,y)`, size `(w,h)`, part origin `(bx,by)`, part size `(bw,bh)`, and box center `C(B)=(bx+bw/2,by+bh/2)`. Left and right are the viewer's left and right.

| # | MATLAB field | Formula | Original consumer |
| ---: | --- | --- | --- |
| 1 | `leftEye` | `C(left eye)` | Left lens and frame in `addGlasses`, left bulge center in `transformFace` |
| 2 | `rightEye` | `C(right eye)` | Right lens and frame, right bulge center |
| 3 | `noseTip` | `(bx+.5bw,by+.7bh)` of nose | Overlay |
| 4 | `mouthCenter` | `C(mouth)` | Lipstick ellipse and zero-warp smoke check |
| 5 | `mouthLeft` | `(bx+.08bw,by+.5bh)` of mouth | Left smile warp |
| 6 | `mouthRight` | `(bx+.92bw,by+.5bh)` of mouth | Right smile warp |
| 7 | `chin` | `(x+.5w,y+1.02h)` | Overlay |
| 8 | `forehead` | `(x+.5w,y+.12h)` | Overlay |
| 9 | `leftCheek` | `(x+.22w,y+.63h)` | Left Gaussian blush |
| 10 | `rightCheek` | `(x+.78w,y+.63h)` | Right Gaussian blush |

`main.m` plots all ten. `smokeTest.m` asserts the count. `applyEyeshadow` and brow raising use the eye rectangles, `applyLipstick` also uses the mouth rectangle, and smile radius uses mouth width. Slimming and `ageFace` have their own face-proportional coordinates. `rejuvenateFace` reaches eye centers indirectly via `transformFace`. The remaining original effects consume the face box, masks, or image data. The original anatomical quality and precise commercial cascade training behavior remain unverified.

### Coordinate conventions

MATLAB box and point origins are one-based `(x,y)` pixel centers, so conversion subtracts one from each origin. Width and height remain unchanged. NumPy indexes `image[row, column]`. Python boxes are `(x,y,w,h)` with half-open extent `[x,x+w) × [y,y+h)`; using pixel-center coordinates as box origins preserves the legacy `+w/2` formulas exactly. A formula that falls outside a valid pixel-center range is retained numerically and displayed as unavailable. Source and working rasters are distinct. To transform a pixel-center coordinate under a resize use `(x+.5)*Wout/Win-.5` and independently `(y+.5)*Hout/Hin-.5`. Display scales and raster slice endpoints are distinct from MATLAB indices. The new views show the working raster only.

## Implementation and reliability

**Classical Haar + image parts** is a selectable Still Studio and Inspector provider. **Classical Haar** remains the default and exposes the accepted proportions and regression path. It also remains the live-analysis provider. The optional mode keeps the same face selection, eye cascades, half-face search windows, and bilateral geometry checks. The Python selector retains the accepted largest clipped-area rule, with center proximity and coordinate tie-breaks. This differs from MATLAB on exact area ties. Individual eye cascades also differ from MATLAB's EyePairBig split. OpenCV 4.14.0's installed XML directory has no nose or mouth classifier. The packaged smile cascade targets smiles, a narrower target than general mouth localization. No classifier, model or asset was downloaded.

The new mouth search uses smoothed positive red excess `R−max(G,B)` in the legacy lower-face ROI. It selects interior connected components above the local median by at least 0.036, with an absolute floor of 0.045 and a percentile floor. It checks width, height, aspect, vertical location, and horizontal distance from the detected eye midpoint. The ranking penalizes departures from the central lower-face band. A close second candidate triggers an explicit ambiguity fallback. Neutral, occluded, tinted, shadowed or low-chroma lips can defeat the cue. A red accessory or facial hair may also confuse it.

The new nose search measures dark residuals using a Gaussian local background minus a small Gaussian-smoothed luminance ROI. It accepts a compact bilateral pair only if its separation, vertical alignment, position below the eyes, balance about the midline, and relative strength satisfy explicit bounds. It maps the pair to a nose box with its midpoint at 70% of box height. A single component, closely ranked pairs, overcrowded texture, or overlapping proposed mouth and nose regions yields no image-based box. Both localizers require a valid bilateral eye pair and a level-enough face. They cap each cropped ROI at a 160-pixel longest side. ROI work scales with sampled pixels, plus a bounded pair scan of at most 24 candidate components. Redness and residual scores rank candidates. They carry no calibration or probability interpretation.

Geometry distinguishes detected eyes, heuristic nose or mouth positions, estimated fallbacks, manually edited anchors, and unavailable image evidence. The enhanced provider reports absent evidence without relabeling an estimate as a detection. Estimated modern anchors and estimated legacy reference points retain their respective existing and MATLAB-derived formulas. The absolute and relative acceptance thresholds are engineering settings exercised on synthetic fixtures. Partial visibility and occlusion can still be missed on real faces. Bilateral structural evidence is one prerequisite and cannot establish visibility on its own. Haar uses trained classifiers. Manual geometry with a supplied face box and optional point overrides is available without a detector. Optional ONNX remains disabled by default and requires academic approval.

The legacy adapter accepts validated continuous rectangles in source working coordinates, clips partial rectangles, rejects invalid/nonfinite inputs, and records points outside the pixel-center domain as unavailable. Clipping a partially visible Python face before computing its fallback geometry is deliberate. MATLAB's original manual box did not have that policy. The exact formula positions remain available for diagnostics. A modern detected eye or manual point can supply the displayed point while the compatibility record retains the original box formula separately. On ONNX the box-derived compatibility view continues to show estimated box formulas where the provider has no corresponding part rectangle. The modern dense anchors remain available separately. Both source dimensions and working dimensions are shown by Still Studio. The compatibility view draws on the original working raster. A future output-space consumer must use the existing forward landmark solve, which verifies the equation `S(output) = source`. The compatibility layer adds zero image resampling operations.

## GUI integration and compatibility

Use **Geometry source → Classical Haar + image parts → Apply and analyze** in Still Studio. The source overlay colors heuristic anchors violet, estimated amber, detected blue, and manual mint. The panel labels nose and mouth provenance. Its tooltip gives individual coordinates, the ordered legacy list, and candidate failure reasons. Use **Manual geometry** with a working-raster face box and the nose or mouth anchors to override the coordinates. Provider, source and point edits invalidate analysis through the existing session keys, while cosmetic-only changes reuse current analysis. The worker sends immutable point and box records. Revision checks and the one-pending-request limit continue to be enforced.

In Geometry Inspector, select **Classical Haar + Image Parts**, then check **Legacy points**. The output pane shows the numbered references and part rectangles. The read-only list gives working pixel coordinates and provenance and scrolls through all ten entries. The separate **Landmarks** checkbox controls modern anchors. The legacy checkbox reuses the accepted analysis. The Inspector and DSP Laboratory remain lazy and the running analysis continues on the same background lane. No transform or compositor algorithm was modified.

The default and manual regression paths keep their accepted geometry and pixels. For the opt-in path on the bundled portrait at 800 × 750 H × W, the face box and both eye anchors were unchanged. The nose hypothesis was unavailable and the previous modern estimate stayed in use. The accepted mouth candidate box was approximately `(327.34, 414.77, 105.90, 57.54)` in working pixels. Mouth-center, viewer-left and viewer-right anchors shifted by 10.77, 17.67 and 18.61 pixels. All other modern anchors were unchanged. With the same OpenCV RNG seed per segmentation call, 6,387 values differed in each of the skin, outer-lip and cheek masks and 1,600 in the inner-mouth mask. Face oval, eyes, eyelids, eyebrows and hair matched exactly. The red lipstick comparison at strength 0.65 differed at 6,581 RGB pixel positions across providers. These are changes between two computed results. Independent labels are required to determine whether any changed location is more accurate. [Raw geometry comparison](../results/phase4b-geometry/evidence/localization.json)

## Independent annotation workflow

No independently reviewed nose or mouth boxes or matching legacy landmark annotations were available. No independent IoU, normalized landmark error, false-acceptance rate or fallback-rate estimate is reported. The bundled portrait and the controlled images exercise behavior only.

1. Use a permission-cleared local portrait. Generate the blank form with the visual command below, using `--image` to select the local file. Use a face-containing portrait for this reproduction command. Keep the annotated working image and JSON locally.
2. Give the reviewer **only** `annotation-image.png` and `reference-blank.json` from the selected directory. Work at that raster's exact dimensions. The form has a source SHA-256, resize limit and coordinate convention. Keep a separate blank copy.
3. Supply reviewer identifier, permission reference, and review date. Independently enter visible nose and mouth boxes as `[x,y,w,h]` and point labels as `[x,y]`, using viewer-relative sides and the definitions above. Leave invisible or ambiguous items null and record the reason. Record how box extent and point placement were judged. Preserve annotation revisions independently of predictions.
4. Compare reviews with the providers in the same working coordinates after checking source digest and dimensions. For box IoU divide intersection area by union area. Record center and edge pixel errors separately. For visible points use Euclidean pixel error and divide by the independent eye distance only when both labeled eyes exist and their separation is nonzero. Report availability per visible part and false acceptance among known absent/occluded cases. Count estimated fallbacks separately from accepted image candidates. Keep the ambiguous and unscorable counts alongside denominators.

## Reproduction and visual evidence

From Windows PowerShell in the repository:

```powershell
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
.\.venv\Scripts\python.exe -B scripts/demo_facial_parts.py --mode visual --output-dir results/phase4b-repeat
.\.venv\Scripts\python.exe -B scripts/demo_facial_parts.py --mode gui --output-dir results/phase4b-repeat
.\.venv\Scripts\python.exe -B scripts/demo_facial_parts.py --mode benchmark --iterations 100 --output-dir results/phase4b-repeat
```

| Evidence | Local path relative to repository root |
| --- | --- |
| Baseline and enhanced comparison | `results/phase4b-geometry/evidence/before-after.png` |
| Baseline and enhanced individual images | `results/phase4b-geometry/evidence/baseline.png` and `results/phase4b-geometry/evidence/image-parts.png` |
| Downstream lipstick comparison | `results/phase4b-geometry/evidence/lipstick-before-after.png` |
| Synthetic positive evidence | `results/phase4b-geometry/evidence/synthetic-evidence.png` |
| Ambiguous and unilateral evidence | `results/phase4b-geometry/evidence/ambiguous.png` |
| Partial visibility | `results/phase4b-geometry/evidence/partial-visibility.png` |
| Manual edit example | `results/phase4b-geometry/evidence/manual-fallback.png` |
| Actual offscreen Still Studio | `results/phase4b-geometry/evidence/still-studio.png` |
| Actual offscreen Geometry Inspector | `results/phase4b-geometry/evidence/geometry-inspector.png` |
| Blind annotation inputs | `results/phase4b-geometry/evidence/annotation-image.png` and `results/phase4b-geometry/evidence/reference-blank.json` |

No physical camera was opened. Cyan rectangles denote search ROIs. Red rectangles show threshold components that are not drawn as the final part box. The numbered Inspector overlay and provenance list distinguish legacy points from the modern contour and anchor overlay. The Qt screenshots are from the implemented application, rendered offscreen.

## CPU and GUI measurements

A separate Windows x64 process used Python 3.11.9, NumPy 2.4.6, OpenCV 4.14.0, and one thread each for OpenCV, OMP, OpenBLAS, MKL and NumExpr. The CPU raster was 480 × 450 H × W. Persistent providers were constructed once. Each stage discarded five warmups and recorded 100 subsequent measurements. The ROI stages used the same valid eyes and face box from the baseline. Segmentation ran as a separate stage with the corresponding geometry. Timings are wall-clock milliseconds. Separately timed medians and percentiles should not be summed.

| Stage | n | Median (ms) | P95 (ms) |
| --- | ---: | ---: | ---: |
| Existing Haar geometry | 100 | 40.701 | 44.323 |
| Additional nose ROI | 100 | 0.378 | 0.429 |
| Additional mouth ROI | 100 | 0.498 | 0.675 |
| Legacy mapping | 100 | 0.028 | 0.030 |
| Enhanced combined geometry | 100 | 42.780 | 55.914 |
| Baseline downstream segmentation | 100 | 149.122 | 165.644 |
| Enhanced downstream segmentation | 100 | 148.232 | 171.348 |
| Offscreen Still Studio analysis request, baseline | 5 | 123.869 | 307.079 |
| Offscreen Still Studio analysis request, enhanced | 5 | 131.579 | 161.078 |

The GUI sample used a 1,200 × 1,125 H × W working raster with no active effects and alternated providers. The first selection included lazy provider construction. These are short request-to-result series with first-use costs, so the P95 values cannot establish a GUI speedup or live-camera frame rate. The unrelated cold-start gap was outside the experiment. [Raw CPU samples](../results/phase4b-geometry/evidence/cpu-benchmark.json) · [Raw Qt samples](../results/phase4b-geometry/evidence/gui-latency.json)

## Verification

| Check | Actual result |
| --- | --- |
| Full pytest | **416 passed** in 38.54 s, including all 401 previously accepted cases. |
| Classical-only pytest | **408 passed, eight expected ONNX skips** in 36.16 s, using an import blocker. |
| GUI and concurrency | **68 passed** in 24.96 s, including all 66 accepted tests. The new tests exercise background owner, manual supersession, stale rejection, and cached legacy overlay toggling. |
| Added analytic fixtures | 13 tests cover accepted nose/mouth candidates, ambiguity, insufficient evidence, largest-face selection, missing data and provenance, all ten formula results, one-based conversion, non-square scaling, clipping, nonfinite inputs, immutability, deterministic output and the forward warp residual. |
| Ruff and Git whitespace | Full lint and format passed. Both tracked changes and new proposal files passed whitespace checks. |
| Phase 1 | Gaussian and high-boost headless demos passed. High-frequency retention was 10.36% and 318.06% respectively. |
| Offline model integrity and Phase 2 | Both cached models verified with downloading disabled. All 27 masks and 48 overlays matched accepted SHA-256 values. GrabCut replay resets the OpenCV seed for each provider. |
| Phase 3 Batches 1–4 | 18 lipstick records matched hashes and gamut counts. All 40 tint, 77 warp and 33 skin images matched accepted decoded pixels and non-timing records. |
| Phase 3 Batches 5–6 | All 19 still and 19 live images matched accepted decoded pixels and non-timing records. All nine PNG exports matched their accepted quantization. All nine synthetic live scenarios matched. Camera acquisition remained inactive. |
| Revision and scope | HEAD remains `0051b5850afcd2439cdfdf92bfe4b27b8c8bf75f`, main remains `cf56a48d4370507d67778b1d12235f56e8a2f750`, and the index is empty. All 26 original project paths and the dependency and ignore manifests are unchanged. |

[Local replay outputs](../results/phase4b-geometry/regressions/) · [Local replay comparison](../results/phase4b-geometry/verify_replay.py)

## Created and modified files

| File | Change |
| --- | --- |
| `src/dsp_facial_studio/vision/facial_parts.py` | New ROI heuristics and candidate diagnostics. |
| `src/dsp_facial_studio/vision/legacy_landmarks.py` | New immutable compatibility records, coordinate adapters and ten formulas. |
| `src/dsp_facial_studio/vision/classical.py` | Selectable refinement and attached evidence, preserving default face and eye behavior. |
| `src/dsp_facial_studio/vision/contracts.py` | Part localization records and expanded landmark provenance. |
| `src/dsp_facial_studio/vision/inspector.py` | Provider registration and legacy overlay rendering. |
| `src/dsp_facial_studio/still_session.py` | Provider lifecycle and analysis revision integration. |
| `src/dsp_facial_studio/studio_worker.py` | Immutable part and legacy diagnostics in worker results. |
| `src/dsp_facial_studio/studio_controls.py` | Still Studio provider choice. |
| `src/dsp_facial_studio/studio_view.py` | Heuristic anchor color. |
| `src/dsp_facial_studio/studio_workspace.py` | Provenance, coordinates and fallback details. |
| `src/dsp_facial_studio/app.py` | Inspector legacy toggle and scrollable details. |
| `scripts/demo_facial_parts.py` | New local evidence, blank annotation template, offscreen captures, and timing driver. |
| `tests/test_facial_parts.py` | New analytic and synthetic tests. |
| `tests/test_studio_workspace.py` | Added worker revision and cached overlay tests. |
| `docs/phase4b_geometry.md` | This implementation and validation report. |

Fixture images, report data and the replay helper are ignored local results.

## Requirements status and next approval boundary

| Requirement | Evidence | Remaining acceptance |
| --- | --- | --- |
| FR2 | The original largest-face, part region and manual-fallback intent is documented. Still Studio and Inspector offer a bounded CPU heuristic alongside accepted Haar and manual geometry. Analytic candidates and rejection cases pass. The bundled portrait produced an image-based mouth box and estimated nose fallback at all tested sizes. | Reliable automatic nose parity remains open. Population-level mouth localization, independent box/landmark agreement, occlusion behavior and physical Windows GUI testing remain unverified. |
| FR3 | All ten box formulas and assignment order were recovered. Synthetic tests verify zero/one-based translation, non-square scaling, partial clipping, unavailable points, manual overrides and the accepted forward coordinate transport. Inspector and Still Studio expose the results on the original working raster. | Independent anatomical agreement and physical Windows verification remain pending. Current Python individual-eye detection uses different evidence from EyePairBig. |

FR1 camera snapshot handoff, FR5 procedural wrinkles, hair graying and age-specific geometry, FR13 live GUI and hardware validation, FR14 physical synchronized comparison, and FR15 changed-pixel ratio, PSNR, optional face SSIM and face correlation remain open. The 456.54 ms cold-start heartbeat gap remains a Phase 5 investigation item and its cause is undetermined. Physical Windows GUI testing and academic approval for optional ONNX remain open. Prior limitations on mask protection, planar glasses, global warp invertibility, illustrative aging and fixed-luminance hair gamut are unchanged.

Proposed **Phase 4B.3** scope is the remaining FR5 illustrative operations. Use skin-gated wrinkle bands, localized hair gray, and bounded age-specific geometry contributed to the existing single-resampling composition path. Define support and invariance tests and obtain explicit approval before development. Keep FR15 metrics and camera integration as separate work.
