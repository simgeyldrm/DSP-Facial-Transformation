# Phase 4F.1 CPU hybrid quality prototype

Launch from the repository root with `.\.venv\Scripts\python.exe -m dsp_facial_studio.app --hybrid-quality`. Launch without the flag for the classical comparison. The flag enables hair segmentation and natural recoloring in Still Studio and tries YuNet plus ONNX landmarks in Live Try-On. Still Studio starts with its usual Haar geometry selection and also offers ONNX. Live analysis keeps a session for the worker lifetime and retires it on optional-provider failure, then uses Haar for that worker. An ordinary no-face result retains the existing safe behavior. Camera selection and activation use the existing controls. This checkpoint was tested offline.

## Model and reproduction

Download weights manually from the pinned revisions in [Optional Model Attribution & Licenses](model_licenses.md). Place them under the Git-ignored `models/` directory as `selfie_multiclass_256x256.tflite` and `selfie_multiclass_256x256.onnx`. Only the ONNX model is needed by the application. Missing, corrupt or incompatible weights fall back to the classical masks. Natural recoloring remains selected in the opt-in mode and continues to respect the classical masks. Default launch retains the fixed-luminance renderer and classical masks.

The prototype accepts the pinned third-party export by CPU numerical parity against Google's official TFLite. A direct local attempt with `tflite2onnx==0.4.1` stopped on TFLite `SUM` support. The published export was verified rather than regenerated with that converter. ONNX Runtime 1.32.0 loads its Resize operator and may report a deprecation warning. No production dependency changes are required.

```powershell
uv venv --python .venv/Scripts/python.exe results/phase4f1/reference
uv pip install --python results/phase4f1/reference/Scripts/python.exe ai-edge-litert==2.4.1 numpy==2.4.6
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe scripts/verify_selfie_export.py --reference-python results/phase4f1/reference/Scripts/python.exe --output results/phase4f1/model-parity.json
.\.venv\Scripts\python.exe scripts/demo_hybrid_quality.py
```

The parity checks use identical RGB bilinear resize and normalization to `[-1, 1]`. The output is NHWC FP32 raw logits. The check compares each class after softmax and requires absolute logit error at most 0.0002, absolute probability error at most 0.00005 and at least 99.99% category agreement on each fixture.

## Quality and scope

Soft coverage starts from the hair posterior. Confident skin and background classes are hard excluded. The scalp protection uses visible skin evidence because the model has no dedicated scalp class. A head-seeded connected support retains attached thin responses and suppresses detached regions. A bounded local linear filter guided by the source luminance refines uncertain hairlines with reflected image boundaries. Thin or detached hair, unrecognized scalp, and overlapping subjects can still produce errors.

Tint uses mask-normalized Gaussian luminance in linear light. The base shift is bounded and tapers near black and white. The source detail residual passes through the tone step subject to valid luminance bounds. Local light level scales the requested chroma and a smooth gamut knee preserves the adjusted luminance. Inactive pixels are copied bitwise. The baseline and the prototype use the same swatch and strength in the contact sheet.

The demo measures 12 alternating warm samples after two warmups on one bundled portrait, with one OpenCV thread and two ONNX segmentation threads. Segmentation includes mask construction and excludes geometry acquisition and model loading. Recoloring uses existing masks. Reported coverage and leakage are proxies when no independent reference is supplied. Comparing overlap against the model's own protected regions checks guard enforcement. The separate classical skin proxy can disagree around the temples. The renderer also preserves classical protected skin cores. Texture retention uses the ratio of standard deviations after subtracting a sigma-1 Gaussian blur from linear luminance on a common eroded high-coverage interior.

Pass `--reference` a permission-cleared Phase 2 annotation manifest at the same working dimensions to measure independent hair overlap. Its source hash and dimensions must match. Optional human-authored `scalp` and `background` auxiliary masks yield independent leakage sums. The offline replay uses the existing motion sequence and unchanged confidence gates, with additional audited perturbations. Timings exclude capture and display and do not establish physical camera performance.

### Recorded CPU comparison

Five parity fixtures produced identical winning classes, with maximum absolute logit and probability errors of 0.0000372 and 0.0000120. On the 480-row by 450-column portrait, the hybrid mask increased area at alpha ≥ 0.5 from 54,293 to 59,165 pixels. Skin and background guard overlap dropped from 772.8 and 711.7 alpha-pixels to zero by construction. Overlap with the separate classical skin proxy grew from 97.4 to 4,284.4 alpha-pixels before rendering. No independent reference was available.

| Stage | Classical median / P95 | Hybrid median / P95 |
| --- | ---: | ---: |
| Segmentation | 154.39 / 159.88 ms | 103.60 / 108.86 ms |
| Recoloring | 25.43 / 29.02 ms | 46.76 / 51.86 ms |

On the hybrid mask, fixed-luminance recoloring took 22.29 / 23.27 ms. Natural recoloring raised mean linear luminance by 0.0194 and retained 100.2% of the high-frequency standard deviation on the 39,948-pixel common interior. All three outputs preserved pixels outside their effect support exactly.

Both live providers accepted the nine original replay frames and the 8° check. The scene/illumination gate rejected the 18° roll, 40-pixel horizontal shift, dimming, and shear despite fresh detections. Blank, expired and deliberately untrackable cases stayed unmodified. The replay recovered on a fresh keyframe. The ONNX provider therefore changes landmark input while leaving the observed reuse failures open.

The targeted regression groups exited successfully when run in separate processes, with 109 core and 15 GUI passes. One combined run reported all 124 passes and then stalled during process exit. The cause remains undetermined. An offscreen application smoke test applied hybrid hair tint and rendered ONNX-based lipstick with an injected local frame source, then released the source and closed. Ruff lint, formatting and Git whitespace checks passed.

## Final hair refinement

The opt-in renderer maps the Gaussian luminance base toward the swatch on a bounded, monotone curve with fixed black and white endpoints. It retains the signed detail residual and limits shifts near the luminance range endpoints. The chroma transfer tapers in bright regions to keep reflected highlights from taking on too much swatch color. Original presets and the fixed-luminance renderer retain their existing values. Copper and Silver were appended to the shared catalogue.

The hybrid mask attenuates a narrow, warm, bright ridge near the center part when it connects to a confident skin region near the hairline. The ridge combines a horizontal morphological top-hat with color and connectivity tests. It can miss off-center or disconnected parts and can suppress some similarly colored highlights. The existing skin and background guards remain active. The model has no scalp class.

The final comparison used the bundled portrait at 480 × 450 H × W, with the same source raster and full strength for Honey Blonde, Copper, Black and Silver. Honey Blonde median linear luminance increased from 0.0451 to 0.0990 in the common interior, where high-frequency standard deviation was 100.7% of source. Black reduced it to 94.8%. All four presets preserved off-support pixels exactly. The existing Honey Blonde fixed-luminance result matched the pre-refinement capture bitwise.

On the 52-pixel strong-ridge proxy, alpha fell from 52.000 to 0.035 alpha-pixels. The cheek windows and both skin-core proxies had zero final alpha. Forehead and ear windows included hair and retained 297.91, 1747.47 and 2096.17 alpha-pixels, respectively. The windows are inspection proxies. No additional permission-cleared portraits or independent anatomical annotations were available.

```powershell
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe scripts/review_hair_refinement.py --before results/phase4f1-refinement/before.npz
```

The ignored before archive contains the prior-renderer pixels on the same source raster. The comparison rejects a source mismatch. The script writes one contact sheet and a JSON report with the inspection windows, tone statistics, and exact preservation checks.

The 84-test hair and catalogue group passed. Two combined offscreen diagnostic replays passed 133 tests each, reached the Python exit marker, and exited with status zero. The earlier stall did not recur. Its cause remains undetermined and no lifecycle changes were made in this refinement.
