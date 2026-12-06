# Phase 4A Implementation and Validation Report

Phase 4A adds the Still Studio workspace to the existing DSP Facial Studio desktop application. The existing DSP Laboratory and Geometry and Segmentation Inspector are available in the same window. Live Try-On is a labeled Phase 4C placeholder. The physical camera stayed inactive during implementation, testing and screenshot generation.

The starting index and working tree were clean. Branch `feature/dsp-facial-studio-v2` started at `0b6d30fcd58531dc2dd561d0b059d2465a143a48`, and local `main` was `cf56a48d4370507d67778b1d12235f56e8a2f750`. The work uses the accepted dependencies and reuses the Phase 3 effect recipes and renderers.

## Application structure and launch

From the repository root on Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe -m dsp_facial_studio.app
.\.venv\Scripts\python.exe -m dsp_facial_studio.app --image .\sample.jpg
```

The first command opens an empty Still Studio. Choose **Open image…** or **Load sample**. The second command opens the bundled portrait in Still Studio. `Ctrl+O` selects the Still Studio file dialog and `Ctrl+Shift+S` opens export when the current edit is ready. `--headless` retains the Phase 1 diagnostic. The existing `--enable-onnx` flag exposes optional cached geometry in Still Studio and the inspector. Use it only with academic approval. The selected default remains Haar even when the flag is supplied. Manual geometry works without ONNX.

The window uses native Qt controls, a charcoal palette, blue focus and selection states, installed system typography and a three-way splitter with scrollable parameter groups. Below 760 logical pixels, the category list becomes a synchronized selector to preserve room for both image panes. The source row offers open, sample, reset and export. The footer shows source and working dimensions, provider, landmark provenance, worker latency and cache footprint when available. Loading, geometry analysis, rendering, export, error, and manual-geometry states are explicit. Further analysis and effect warnings are available in the footer tooltip. PyQtGraph continues to display the scientific workspaces. Their views fit on first display and when raster dimensions change. Manual zoom and pan are linked across the matched image panes of each scientific workspace.

Still Studio loads JPEG, PNG, BMP, TIFF and WebP through the existing OpenCV decoder, subject to codec support. A working image is capped at a 1,200-pixel longest side, with aspect-preserving area downsampling. The sample is 1,214 × 1,295 W × H natively and 1,125 × 1,200 in this workspace. Both comparison panes use identical pixel-center coordinates, one center and one scale. Wheel zoom is anchored at the cursor. Dragging either pane pans both. **Fit / reset view** recenters, while **100%** maps one working pixel to one device pixel. The focused comparison supports F, 1, plus/minus and arrow keys. Linked zoom, pan, coordinate round-trip and reset are covered by offscreen integration tests.

## Effect controls and geometry

| Group | Controls and accepted contract |
| --- | --- |
| Makeup | Independent enable, validated shade ID and 0–100% intensity for lipstick, eyeshadow and blush. Each card has a separate reset. |
| Skin texture | Off, aging or rejuvenation via one `SkinTextureParams`. Intensity is 0–100%. Aging fine and medium gains are 1.00–1.70× and 1.00–1.40×. Rejuvenation allows 0.35–1.00×, 0.65–1.00× and 0–0.025 linear-luminance lift. Changing mode sets compatible defaults. |
| Hair tint | Independent enable, four accepted shade IDs and 0–100% intensity. The control states that fixed luminance limits color changes on dark hair. |
| Expression | Neutral, Smile, Sad, Angry and Surprise, with 0–100% strength and an independent brow-raise amount. |
| Face shape | Signed eye size from −100% (reduce) to +100% (enlarge) and 0–100% slimming. The sign selects the accepted geometric operation, whose backend strength is nonnegative. |
| Glasses | Both accepted local styles, independent enable, validated catalog scale bounds and 0–100% opacity. The renderer retains its eye-anchor validation and planar fit. |

The widget controls publish one immutable `EffectRecipe` per update. Catalog changes set their associated defaults, and per-card reset blocks intermediate signals before publishing the new state. Individual reset preserves unrelated effects. Reset all uses the empty recipe and displays the exact original working raster. The accepted composition order and cache invalidation stay in `StillImageSession` and `EffectComposer`.

In **Geometry source**, select Haar, Manual, or explicitly opted-in ONNX and click **Apply and analyze**. For Manual, enter a box in working pixels or pick opposite corners on the original. Select a named anchor and enter working X/Y coordinates or pick it in the original. Blank anchors retain geometric estimates. The viewer perspective determines left and right. The application rejects out-of-image points and boxes with no image intersection, and clips partial boxes through the accepted geometry contract. The optional overlay and provenance summary distinguish manually supplied, estimated and detected anchors. Applied preferences are part of the request snapshot. Opening a different source clears manual entries. Automatic nose and mouth localization parity and legacy ten-point mapping verification remain open.

## Worker, ownership and export

A lazily created Qt worker thread is the only owner of `StillImageSession`, its providers and its mutable caches. Source load, detection, segmentation, composition, display-byte preparation and file encoding run there. The GUI thread constructs and updates `QImage` instances. The worker transfers owned RGB8 bytes and immutable diagnostics. The original display raster is prepared once per loaded source. Empty and unchanged renders reuse it.

The GUI-side dispatcher holds one immutable active request and at most one pending request. Rapid edits replace the pending request. A zero-delay Qt timer groups edits already queued in the current event turn. The active computation finishes on its owner. A result may replace the view only when source and recipe revisions match. Source replacement clears comparisons immediately and prevents stale publication. Close discards pending work, disables editing and keeps the Qt event loop running. The worker closes its session and providers when the active call returns. It does not forcibly terminate a worker. An exceptionally long backend call can defer closing for its remaining duration.

Export activates only after the current source and recipe have a result. The dialog selects PNG or JPEG and discloses working dimensions. A reduction from native size requires explicit confirmation. Source and recipe changes invalidate export eligibility. The worker checks that the requested revision matches its completed render again before writing. The existing export function prevents source overwrite and refuses existing destinations through exclusive creation. PNG uses the accepted exact 8-bit quantization. JPEG is lossy and the export does not copy source metadata. Automated tests verified decoded PNG pixels, JPEG decode dimensions, resolution consent, overwrite protection, the save dialog route and stale export rejection.

## Offscreen visual evidence

The probe uses Qt's `offscreen` platform and calls `window.grab()` on the application window. It never captures the physical desktop. The Windows offscreen plugin had an empty font catalog in this environment, so the shell registers already-installed Segoe UI and Consolas locally when that specific condition occurs. Native Qt keeps its system font configuration. Screenshot review also caught the earlier DSP status label forcing an oversized minimum width and image ranges being set before hidden scientific panes were visible. Wrapping the status and fitting the scientific panes when shown resolved those issues.

The nominal-DPI screenshots are under `results/phase4a-final-v2/`. The same states were rendered at a Qt device pixel ratio of 1.5 under `results/phase4a-high-dpi-final/`. Screenshot dimensions are recorded in each directory's `gui-metrics.json`. Layout checking included requested 1,280 × 720, 1,920 × 1,080, resized 1,000 × 620 and the virtual screen's maximized size. Small-window controls that extend below the pane remain accessible via the scroll bar. Offscreen keyboard focus, labels, image fit and clipping were checked. Native Windows window chrome, keyboard interaction across the physical desktop and per-monitor DPI behavior remain pending.

| Evidence | Screenshot filename |
| --- | --- |
| Empty and default | `01-startup-empty.png`, `02-still-default.png` |
| Effect panels | `03-makeup.png`, `04-hair-tint.png`, `05-skin-texture.png`, `06-expression.png`, `07-face-shape.png`, `08-glasses.png` |
| Complete recipe at desktop size | `09-complete-recipe-desktop.png` |
| Manual box and eye-anchor provenance | `10-manual-geometry.png` |
| Linked zoom and pan | `11-linked-zoom-pan.png` |
| Small and maximized windows | `12-small-window.png`, `13-offscreen-maximized.png` |
| Scientific workspaces | `14-dsp-laboratory.png`, `15-geometry-inspector.png` |
| Live placeholder and error state | `16-live-placeholder.png`, `17-loading-error.png` |

## GUI performance

The final run used Windows x64, Python 3.11.9, Qt 6.12.1, the OpenCV single-thread configuration, and one thread each for OMP, OpenBLAS, MKL and NumExpr. The bundled portrait was processed at 1,125 × 1,200 W × H. Qt was offscreen at DPR 1 for the timed run.

GUI timings start when the workspace submits the final request revision. They end after the GUI thread installs the accepted display buffers and updates the workspace status. Worker stages are timed separately. The first-effect sample applies the three default makeup presets after an empty source load, with full geometry and mask analysis for that source. Repeated source loads use the same session, so providers may be warm. Cached changes exercise 32 distinct glasses opacity settings with prior color and geometry stages available. They still rasterize and composite the setting requested.

| Measurement | Samples | Median (ms) | P95 (ms) |
| --- | ---: | ---: | ---: |
| Source load, request to GUI acceptance | 12 | 89.96 | 127.27 |
| Worker decode, source setup and source display bytes | 12 | 67.01 | 96.26 |
| First complete makeup render, request to GUI acceptance | 12 | 659.45 | 779.87 |
| First-render geometry | 12 | 89.32 | 128.41 |
| First-render segmentation | 12 | 436.22 | 505.39 |
| First-render session composition after preparation | 12 | 112.82 | 130.58 |
| Cached glasses opacity change, request to GUI acceptance | 32 | 180.66 | 211.16 |
| Cached glasses stage alone | 32 | 136.99 | 162.48 |
| Qt heartbeat intervals throughout the probe, nominal timer interval 8 ms | 2,496 | 8.00 | 9.53 |

One startup observation took 9.85 ms to construct `QApplication` and 685.84 ms from before Qt initialization through the first event turn with the window shown. This includes current DSP Laboratory startup work and excludes process startup and Python imports. The maximum heartbeat gap over the entire probe was 407.83 ms. The probe includes startup, screenshot capture, workspace changes and worker activity. The measurement does not attribute that single gap to a particular operation. No physical input-to-display or camera FPS measurement was taken.

The controlled update test held one render while submitting 63 slider updates and a source replacement. The dispatcher replaced 63 requests, retained at most one pending request, and rejected one stale result. Twelve heartbeat callbacks were recorded during the 80 ms gate. The in-flight close request returned in 0.73 ms, and the window closed after 132.89 ms including the 80 ms test hold. Idle close took 16.40 ms. Those are individual lifecycle observations. Cached opacity changes increased geometry and segmentation call counts by zero. The bounded latest-request behavior and these measurements support keeping zero-delay event-turn coalescing without adding a fixed slider delay.

Process working set was 74.57 MiB before window creation, 530.16 MiB with the still workflow active, and 361.26 MiB after the first window closed, with a process peak of 632.64 MiB. The after-close measurement retains the process, toolkit and benchmark references. It is a snapshot of this run and does not establish long-duration memory behavior. The renderer cache retains the existing 128 MiB array budget. The raw records separate process working set, cache information and stage latency.

Run from the repository root with fresh ignored output directories:

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
.\.venv\Scripts\python.exe -B scripts/demo_studio.py --output-dir results/phase4a-repeat
$env:QT_SCALE_FACTOR = '1.5'
.\.venv\Scripts\python.exe -B scripts/demo_studio.py --output-dir results/phase4a-hidpi-repeat --layout-only
Remove-Item Env:QT_SCALE_FACTOR
```

The raw records are `results/phase4a-final-v2/gui-metrics.json` and `results/phase4a-high-dpi-final/gui-metrics.json`. The latter verifies 150% rendering and the compact selector in a 531 × 531 logical-pixel virtual maximized window, alongside the representative laptop and desktop sizes.

## Regression and export verification

| Check | Result |
| --- | --- |
| Full pytest | 395 passed in 35.51 s, including all 373 previously accepted cases and 22 new case instances. The existing inspector smoke test now expects the four workspace tabs, with its functional assertions retained. |
| Classical-only pytest | 387 passed and eight expected ONNX skips in 32.85 s, with ONNX Runtime deliberately unavailable. |
| Full Ruff lint and format | Passed. |
| Phase 1 | Both headless Gaussian and high-boost demos passed, retaining 10.36% and 318.06% of the original high-frequency energy respectively. |
| Phase 2 and lipstick | Both cached models verified without downloading. All 27 mask digests, 48 overlay digests and 18 lipstick render/mask/gamut records matched. |
| Phase 3 Batches 2–5 | All 40 tint, 77 warp, 33 skin texture and 19 still workflow images matched their accepted decoded pixels and compared non-timing records. All nine PNG exports matched their accepted quantization. |
| Phase 3 Batch 6 | All nine synthetic scenarios and 19 comparison/support images matched, including the accepted numerical transport and fallback records. |
| Qt workflow and export | Tests covered navigation, legacy workspace preservation, loading and recovery, effect mapping, linked coordinates, manual box/anchor picking, bounded requests, stale render and export rejection, failure handling, close with work active, no camera activation and current-recipe PNG/JPEG export. |
| Git whitespace and scope | Tracked and new-file checks passed. The index is empty. Original MATLAB, README and assets, dependency and ignore manifests, and both Git references were preserved. |

The accepted numerical and image replay for Batches 2–6 is in `results/phase4a-regressions-f0eb617b/`. The Phase 3 benchmark data remain separate from the Phase 4A GUI measurements.

## Requirements status and proposed Phase 4B

FR1–FR15 use the original English README and MATLAB evidence recorded in the Phase 3A traceability report and [Batch 6 report](phase3_batch6.md#final-fr1fr15-traceability). “Verified” below refers to automated offline evidence. Physical Windows GUI validation remains pending for all GUI workflows. Independent anatomical and segmentation validation and approval for optional neural geometry remain open.

| ID | Phase 4A integration and automated evidence | Remaining acceptance |
| --- | --- | --- |
| FR1 | Local file and sample loading, dimensions and corrupt-file recovery integrated and tested. | Explicit camera snapshot handoff belongs to Phase 4C. Physical input validation remains pending. |
| FR2 | Haar, manual boxes and optional ONNX selection exposed. Manual failure recovery and provenance tested. | Automatic nose and mouth localization parity belongs to Phase 4B. Independent part localization remains pending. |
| FR3 | Working-coordinate anchors, overlays and manual point edits tested. | Verify the legacy ten-point mapping in Phase 4B. Independent landmark accuracy remains pending. |
| FR4 | Existing compact inverse warps integrated through face shape and expression recipe controls. | Physical and anatomical review remain pending. Sampled Jacobians cannot establish global invertibility. |
| FR5 | Aging and rejuvenation texture and tone controls integrated and tested. | Procedural wrinkles, hair graying and age-specific geometry belong to Phase 4B. Effects remain illustrative. |
| FR6 | Expression presets, brows, signed eye size and slimming mapped and tested. | Physical control and independent visual acceptance remain pending. Existing geometry cannot synthesize hidden facial content. |
| FR7 | Immutable original, linked comparison and exact empty-recipe reset tested. Accepted support and overlap evidence preserved. | Independently assess structural changes. These checks do not establish biometric identity. FR15 governs legacy proxy reporting. |
| FR8 | Three still makeup controls and presets integrated and tested. | Independent anatomical masks and region protection validation remain pending. |
| FR9 | Existing classical hair segmentation, mask inspector and preserved numerical regression. | Independent bilateral hair coverage and background leakage evaluation remain pending. |
| FR10 | Fixed-luminance hair tint and controls integrated and tested. | Independent visual acceptance remains pending. Gamut-limited dark hair cannot be substantially lightened with fixed-luminance tint. |
| FR11 | Both planar glasses styles, scale and opacity integrated and tested. | Physical placement and independent anchor validation remain pending. |
| FR12 | Accepted tint and frame presets exposed through stable IDs. | Physical keyboard and control smoke test remains pending. |
| FR13 | Existing live pipeline preserved and offline regressions matched. The workspace is a labeled placeholder. | Live GUI integration and physical Windows camera validation belong to Phase 4C and require separate authorization. |
| FR14 | Synchronized Still Studio comparison, shared zoom/pan, coordinate mapping and fit/reset tested in the actual Qt GUI. | Implemented and verified offscreen. Physical Windows comparison acceptance remains pending. |
| FR15 | PNG/JPEG export integrated and validated. Existing DSP and headless diagnostics retained. | Phase 4B must expose changed-pixel ratio, PSNR, optional face SSIM and face correlation with defined scope and unavailable values. |

Proposed Phase 4B scope consists of three separately testable changes. First, recover and verify the ten MATLAB reference points against current viewer-relative coordinates and implement the required classical nose and mouth localization parity with explicit provenance and manual fallback. Second, implement guarded procedural wrinkles, hair graying and age-specific geometry inside the existing masks and composition order. Third, integrate the legacy quality measurements with explicit ROI, precision and unavailable-data rules. These metrics describe image changes and structural similarity. The independent validation plan remains necessary. Live UI and hardware stay reserved for Phase 4C.

For later physical Windows validation, exercise file selection and export dialogs, all effect pages, keyboard-only navigation, splitters, small and maximized windows, and monitor scaling at 100%, 125% and 150%. Verify that close and source replacement remain responsive while a large image is rendering. Physical camera testing needs its own approval and is outside this smoke test.

## Files

| Path | Role |
| --- | --- |
| `src/dsp_facial_studio/app.py` | Shared window, workspace navigation, file shortcuts, scientific view fitting and coordinated close. |
| `src/dsp_facial_studio/still_session.py` | Owner-side native dimensions and geometry status, and shared preparation for explicit geometry analysis. |
| `src/dsp_facial_studio/studio_controls.py` | Validated effect and manual geometry controls. |
| `src/dsp_facial_studio/studio_theme.py` | Shared style, offscreen system font fallback and live placeholder. |
| `src/dsp_facial_studio/studio_view.py` | Shared comparison coordinates, pan, zoom and geometry overlay. |
| `src/dsp_facial_studio/studio_worker.py` | Qt session ownership, bounded dispatch, versions and result transport. |
| `src/dsp_facial_studio/studio_workspace.py` | Still Studio layout and integration, statuses, image lifecycle and export. |
| `scripts/demo_studio.py` | Reproducible offscreen screenshots and GUI timing evidence. |
| `tests/test_inspector_ui.py` | Updated workspace tab expectations for the pre-existing inspector integration test. |
| `tests/test_studio_workspace.py` | Offscreen tests covering the new GUI and concurrency contracts. |
| `docs/phase4a_validation.md` | Implementation and Validation Report. |

Phase 4A ends at the offline checkpoint. Git staging, physical Windows validation and Phase 4B development await separate approval.

## Targeted GUI corrections

Still Studio opens without decoding or analyzing an image for either hidden scientific workspace. On first selection, the DSP Laboratory and Inspector submit their work to separate serialized background queues and show a loading status. Each workspace retains its engine and its most recent accepted result. New sources invalidate old previews and late results, and closing lets active work retire asynchronously. The Inspector uses a compact visible tab title when needed while preserving its full accessible name. Checked controls show a painted Qt check mark. Manual box picking names the next corner and marks the first one on the original pane. Image-loading errors identify the file and retain the technical diagnostic in the status tooltip.

The targeted checkpoint, raw timing samples and 100% and 150% captures are under `results/phase4a-corrections/` locally. The benchmark above remains the original Phase 4A baseline. The targeted run preserved the existing glasses renderer, and its latency remains dependent on image dimensions and the full recipe. Physical Windows GUI testing, independent anatomical validation and academic approval for optional neural geometry remain pending.
