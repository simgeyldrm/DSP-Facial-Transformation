# DSP Facial Studio Phase 2

## Run the Python application

From the repository root on Windows, use the existing Python 3.11.9 environment.

```powershell
.\.venv\Scripts\python.exe -B -m dsp_facial_studio.app
.\.venv\Scripts\python.exe -B -m dsp_facial_studio.app --image sample.jpg
```

The DSP Laboratory and Geometry & Segmentation Inspector open in the same window. The default
inspector offers Classical Haar and Manual Bounding Box. It runs with the standard dependencies
even if the optional ONNX Runtime package or model files are absent.

If automatic detection misses the face, select **Manual Bounding Box**, enter `x,y,w,h` and click
**Apply Box**. Coordinates refer to the resized image displayed by the inspector, with the origin
at the top-left and the axes going right and down. Width and height must be positive. Partly visible
boxes are intersected with the image. A box with zero overlap produces an error. Manual points and
anatomical estimates have distinct provenance.

## Optional neural geometry

Use the following only where the course or instructor permits a neural geometry aid.

```powershell
.\.venv\Scripts\python.exe -B -m dsp_facial_studio.app --enable-onnx
```

Select **ONNX YuNet + 478 Landmarks (ML)** in the inspector to initialize the cached models. OpenCV runs the
trained YuNet CNN face detector. ONNX Runtime runs the MediaPipe landmark export on CPU.
If local model verification, runtime initialization, or inference fails, the inspector displays the
reason and uses Haar. Manual geometry remains selectable. Restart the application after repairing
the local environment or model cache to retry ONNX.

Neural processing is confined to the optional face detection and landmark pipeline. The nine masks
are computed by the classical segmenter for every geometry provider. Classical DSP remains the
requirement for transformations. Process images locally and keep private images, model weights,
and generated evidence out of Git.

### Verify the models offline

The application checks the byte size and SHA-256 of both files against its pinned registry before
constructing a native detector or inference session. Verify the existing files without downloading.

```powershell
.\.venv\Scripts\python.exe -B -c "from dsp_facial_studio.vision.model_registry import MODEL_REGISTRY, ensure_model_file; [print(ensure_model_file(key, allow_download=False)) for key in MODEL_REGISTRY]"
Get-FileHash -Algorithm SHA256 models/*.onnx
git check-ignore -v models/face_detection_yunet_2023mar.onnx models/face_landmarker_Nx3x256x256.onnx
```

The cache lives in the gitignored `models/` directory. Model sources, recorded licenses, sizes, and
digests are documented in [model_licenses.md](model_licenses.md).

## Reproduce the visual and scientific validation

```powershell
.\.venv\Scripts\python.exe -B scripts/validate_phase2.py --image sample.jpg --enable-onnx --output-dir results/phase2-visual
```

Omit `--enable-onnx` for a classical-only grid. To include a manual row, pass
`--manual-box X Y W H` in the resized image coordinates. The command writes a comparison PNG and
`validation.json` to a new directory. It records structural evidence for lip/chin separation,
mouth exclusion, landmark provenance, and left/right hair coverage. Those geometry-relative
measurements cannot establish accuracy. Inspect the grid and compare it with independent labels
before accepting mask quality.

Use permission-cleared local portraits that cover frontal and rotated poses, different skin tones
and lighting, open mouths with visible teeth, eyewear and occlusion, short and long hair, exposed
scalp, and challenging backgrounds. Keep held-out validation portraits separate from images used
to tune thresholds. Have a reviewer label the resized images without seeing provider output.
Record source, permission, annotator, review procedure, and resize dimensions in the manifest.

### Create independent labels locally

Run the annotation tool with a permission-cleared image and a new directory under
`private_images/` or `results/`. Both are ignored by Git.

```powershell
.\.venv\Scripts\python.exe -B -m dsp_facial_studio.annotation --image sample.jpg --output-dir private_images/sample-review --max-dimension 800
```

1. Enter the reviewer name or ID and the image source and permission. The viewer opens on the
   resized source with blank annotation layers.
2. Choose the outer lip, inner lip, face, hair, or background layer. Click around the region and
   select **Finish polygon**. Use the mouse wheel to zoom and **Fit image** to restore the full
   view. Repeat for disconnected areas. Use **Subtract polygon** to remove holes and **Undo** to
   remove the last vertex or completed shape. Optionally delineate the chin region for lip-spill
   scoring.
3. For a closed mouth with no visible opening, select **Inner lip contour** and **Mark empty**.
   Reserve **Mark empty** for a region you reviewed and found absent. A layer that you leave blank
   is omitted from scoring.
4. Choose each viewer-relative eye center and the chin landmark, then click its position. Save the
   bundle. It contains binary mask PNGs, the original clicked points and contours, provenance,
   source SHA-256, and the resized dimensions. The source portrait stays in its original location.

The evaluator uses the outer contour minus the independent inner contour as lip tissue when both
have been reviewed. Explicitly marked background polygons contribute to the background leakage
denominator. Unlabeled pixels outside those polygons are excluded from that denominator.

```powershell
.\.venv\Scripts\python.exe -B scripts/validate_phase2.py --image sample.jpg --annotations private_images/sample-review/annotations.json --enable-onnx --max-dimension 800 --output-dir results/sample-reviewed
```

Add `--annotations path/to/references.json` to score the annotated image. The manifest describes
that one image. The shape below is the sample image resized to a longest side of 800 pixels.
Include only regions for which independent labels exist. Mask paths are relative to the manifest.
Provide binary 0/255 PNGs at the inspection dimensions and put landmark points in viewer-relative
pixel coordinates.

```json
{
  "image_shape_hw": [800, 750],
  "provenance": "Fill in actual image permission, annotator and reviewer details.",
  "masks": {
    "face_oval": "face.png",
    "outer_lips": "lips.png",
    "inner_mouth_exclusion": "mouth.png",
    "hair": "hair.png"
  },
  "allowed_regions": {
    "outer_lips": "allowed-lip-region.png"
  },
  "auxiliary_masks": {
    "subject_foreground": "subject.png",
    "chin": "chin.png",
    "inner_mouth": "mouth.png"
  },
  "landmarks": {}
}
```

When both independent eye centers are available, the script normalizes landmark error by their
interocular distance and reports the matched landmark names. It splits annotated hair at the
reference eye midpoint and reports recall on each side with reference hair. Region scores include
IoU, Dice, precision, recall, and false-positive fraction. The background-leakage denominator is the
pixel count outside the supplied reference or allowed region. The optional subject foreground mask
also provides a leakage score against the independently labeled scene background. The optional
chin and mouth masks quantify lip spill into those areas. Keep per-image scores and document
missed faces and unavailable annotations in the aggregate evaluation.

## Reproduce CPU and allocation measurements

```powershell
.\.venv\Scripts\python.exe -B scripts/benchmark_phase2.py --warm 100 --output results/phase2-benchmark.json
```

Close other compute-intensive work before running the Windows benchmark. The script starts a fresh
child process for every provider and measurement mode. Each latency child loads the same resized
image, measures provider construction and one first pass, discards five further warm-up passes, then
records at least 100 warm samples. Total latency covers geometry and segmentation of the preloaded
image. Image decoding, GUI rendering and provider construction are outside that total.

Haar face search and eye/anatomical landmark work have separate timed boundaries. The ONNX row
times YuNet detection separately from landmark ROI preparation, inference and inverse mapping.
Unassigned geometry work is retained as overhead. Windows process working set and peak working
set are checked after image load, provider initialization, the first pass, and the warm run.
OpenCV thread count defaults to one. Each child records its thread settings and the ONNX
execution provider and session configuration where applicable.

Operation profiling and Python allocation tracing run in separate child processes. Timings for
inclusive hair and skin work overlap their constituent operations. The GrabCut resolution probe
reruns the kernel on the captured color and seed input and compares its foreground with the
current-resolution output on the same image. It is an agreement and latency experiment.
The face-oval, eye, eyebrow, and eyelid masks use a halo-padded crop restored into the original
frame. The benchmark compares the face-oval filter with the original full-frame Gaussian and
compares the combined overlay with the original full-frame compositor using the same cached
masks. The RGB-to-byte conversion and GrabCut resolution experiments are profiling-only.
Python-traced allocation peaks and NumPy conversion timings have narrower coverage than native
process working set. The JSON includes raw samples, units, benchmark boundaries, and metadata.

## Manual GUI smoke test

1. Launch the classical application. In **DSP Laboratory**, load `sample.jpg`, select Gaussian
   low-pass and high-boost, and move the sigma and gain controls. Check that the before/after
   images, spectra, and energy metrics refresh.
2. Open **Geometry & Segmentation Inspector**. Check the geometry, then change **Mask** between
   **Combined Regions**, **Skin**, and **Hair**. Move the opacity slider from 0 to 100. The image
   should redraw while the inspection status continues to show the same detection and segmentation
   timings.
3. Select **Manual Bounding Box**, enter `206,168,355,355` on the bundled sample, and click
   **Apply Box**. Try `1000,1000,50,50` and check for the outside-image error.
4. With academic approval, relaunch with `--enable-onnx` and select the neural provider.
   While an inspection is in progress, switch providers and load another permission-cleared
   local image if available. The latest selection should appear after the current worker
   finishes. Close during a running inspection and check that the window exits after it retires.

## Conditional engineering acceptance

The checkpoint covers automated regression and equivalence checks, offline model verification,
and CPU benchmarking on the bundled portrait. Three acceptance items remain pending.

- **Independent scientific accuracy validation.** Use permission-cleared portraits and references
  reviewed independently of provider output. Report mask overlap, precision and recall, background
  leakage, and landmark localization error once those references are available. The current
  visualization and structural checks provide no independent accuracy scores.
- **Physical GUI smoke testing.** Complete the on-screen Windows workflow above. The existing
  offscreen tests cover inspector controls, rapid reloads, provider changes, and closing during
  inference.
- **Academic approval for optional neural geometry.** Obtain course or instructor approval before
  using the optional provider for academic work. The application launches in classical mode by
  default.

## Current limitations

- Haar is intended for near-frontal faces. Detected eyes may fall back to estimated positions.
- The inspector works on one primary face and one still image per request. Closing retires the
  current worker safely after its native inference finishes.
- Classical color and geometry heuristics can miss flyaway hair, hair that matches the
  background, mouth edges, and landmarks on occluded or strongly rotated faces.
- The sample grid and structural checks demonstrate behavior on one portrait. They do not
  establish across-portrait quality, landmark accuracy, or real-time throughput.
- The optional models have been exercised on Windows x64. macOS runtime behavior remains untested.
