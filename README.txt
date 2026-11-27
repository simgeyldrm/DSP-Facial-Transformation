FACIAL TRANSFORMATION AND VIRTUAL TRY-ON - MATLAB ENGLISH EDITION
================================================================

QUICK START
1. Extract this ZIP into a writable folder.
2. Open FacialTransformation_MATLAB_EN_v2 as MATLAB's Current Folder.
3. Type main in the Command Window and press Enter, or open main.m and click Run.
4. Choose a JPG or PNG portrait. Cancel uses the bundled sample.jpg.
5. If automatic detection fails, drag a rectangle around the face.
6. View the detection window, before/after grid and hair mask.
7. Find eight exported PNG images in the results folder. Metrics and timings
   appear in the Command Window.

All file/function names, variables, comments, dialogs, product names, figure
labels and output filenames in this edition are in English.
The earlier Turkish archive has not been changed.

REQUIREMENTS
- MATLAB R2016b or later.
- Image Processing Toolbox: required for filtering, masks and image operations.
- Computer Vision Toolbox: optional for automatic face/part detection.
  Without it, main requests manual face selection and uses proportional regions.
- MATLAB Support Package for USB Webcams: required only for webcam features.

CAMERA
For a single camera photo, set useCamera = true near the start of main.m.
For a timed live preview, type liveTryOn(30).
Live preview applies lipstick and glasses to the largest detected face. It skips
frames without a detected face. Computer Vision Toolbox is needed for detection.

SELECTING PRODUCTS
Near section 3 of main.m, change lipstickIndex, hairIndex, shadowIndex,
blushIndex or glassesIndex. Available RGB shades are in productCatalog.m.
Each effect is applied to the original photo to make the comparisons clear;
the makeup result combines lipstick, eyeshadow and blush.

FILES AND METHODS
main.m             Load, process, compare and export the photo (FR1, FR14, FR15).
detectFace.m       Cascade detectors plus proportional fallback boxes (FR2, FR3).
localWarp.m        Smooth local translation with backward interp2 mapping (FR4).
localBulge.m       Local eye magnification or shrinkage (FR4).
transformFace.m    Smile, eyebrow raise, eye size and lower-face slimming (FR4, FR6).
ageFace.m          Texture, soft wrinkle lines, gray hair and jaw movement (FR5).
rejuvenateFace.m   Skin smoothing/brightening and mild geometric changes (FR5).
applyLipstick.m    Redness map, explicit Otsu threshold and color transfer (FR8).
applyEyeshadow.m   Eyelid mask and multiply blending (FR8).
applyBlush.m       Gaussian cheek masks restricted by skin color (FR8).
skinMask.m         Fixed YCbCr skin-color thresholds.
hairMask.m         Sample-based YCbCr segmentation and morphology (FR9).
recolorHair.m      Hair recoloring with brightness preservation (FR10).
addGlasses.m       Eye-distance-scaled virtual frames and lenses (FR11).
productCatalog.m   Local virtual product/shade choices (FR12).
liveTryOn.m        Webcam preview with lipstick and glasses (FR13).
qualityMetrics.m   Changed pixels, PSNR, optional SSIM, correlation (FR15).
transferColor.m    Weighted mean color shift preserving local texture.
gaussianBlur.m, ellipseMask.m, segmentDistance.m, cropRegion.m: helpers.
smokeTest.m        Noninteractive processing test using the bundled sample.
example_results.png: English-labeled comparison from the processing test.

TESTING
In MATLAB, type smokeTest. It writes eight PNG images to test_results and
checks sizes, finite values, color ranges, effect changes and basic metrics.
This edition was processing-tested in GNU Octave 11.1 with image package 2.20.
Actual MATLAB execution, manual selection dialogs, automatic cascade detection
and webcam capture were not tested in this environment. Run main on your own
MATLAB installation before presenting. In Octave: pkg load image; smokeTest.
SSIM can appear as NaN if ssim is unavailable; other measurements still work.
The supplied box in smokeTest is for sample.jpg only; main does not use it.

HONEST REQUIREMENT COVERAGE / LIMITATIONS
- FR3: 10 reference points derived from boxes, not a dense facial landmark mesh.
- FR5: illustrative aging/rejuvenation, not target-age prediction or an AI model.
- FR6: smile and raised-brow geometric cues; no full five-expression system.
- FR7: local edits limit changes, but biometric identity preservation is not
  measured or guaranteed. SSIM and correlation are image-similarity proxies.
- FR8: lipstick, eyeshadow and blush only; no foundation or separate eyeliner.
- FR9: color-based hair segmentation, not hairstyle replacement.
- FR11: glasses only; no watch or wrist tracking.
- FR12: small local catalog, not a complete shopping/checkout application.
- FR13: webcam loop performance depends on the computer; no guaranteed frame rate.
- FR15: processing time, changed pixels, PSNR, SSIM and correlation; no ground-
  truth segmentation accuracy, landmark alignment or learned perceptual score.
- One largest face is edited. Frontal portraits with clearly visible features,
  a distinct background and visible hair work best. Hair/lip/skin thresholds
  are simple and can fail with difficult lighting, backgrounds or skin tones.

PRESENTATION SUMMARY
This demo uses classical image processing rather than a neural face-editing
model. Face boxes use MATLAB's cascade detector; fallback regions use face
proportions. Color effects use YCbCr thresholds, Otsu thresholding, morphology
and alpha blending. Geometry uses backward mapping, bilinear interpolation
and the falloff f(d) = (1 - d^2/r^2)^2 inside each local radius. Source code is
split into short, plain .m functions so each method can be explained separately.
