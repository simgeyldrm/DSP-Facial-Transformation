# Phase 0B Engineering Reference

This document preserves the verified findings and approved architectural decisions from Phase 0B for ongoing reference in Phase 1+.

## 1. Confirmed Legacy MATLAB Defects (Do Not Modify `.m` Files Without Approval)

1. **`ellipseMask.m` (Line 2 Syntax/Runtime Defect):**
   - Commit `a3108b0` accidentally removed the leading `%` comment markers on line 2 (`[x y]; radius = [horizontalRadius verticalRadius].`).
   - *Proposed minimal corrective patch (for later approval):* Restore the leading `% ` on line 2 (`% center = [x y]; radius = [horizontalRadius verticalRadius].`).
2. **`smokeTest.m` + `detectFace.m` + `applyLipstick.m` (Chin Lipstick Defect in `example_results.png`):**
   - `smokeTest.m` passes `manualBox = [360 260 510 640] * scale` for `sample.jpg` (`1214x1295`). Without Computer Vision Toolbox cascades, `detectFace.m` places `face.mouth` at `y + 0.74*h`–`0.94*h`, landing on the chin; `applyLipstick.m` then applies min-max normalization + Otsu thresholding on `(R-G)/(R+G)` inside that chin ellipse.
3. **`hairMask.m`:** Single top-forehead seed box + connected-component pruning drops shaded/disconnected hair regions on the left side in `example_results.png`.
4. **`ageFace.m`:** Line 26 desaturates the entire image rather than masking to `faceArea`.
5. **`rejuvenateFace.m`:** Uses linear Gaussian smoothing instead of edge-preserving (bilateral/guided) filtering.
6. **`transformFace.m`:** Sequential `localWarp` / `localBulge` calls accumulate bilinear resampling blur.
7. **`liveTryOn.m`:** Re-instantiates 4 `vision.CascadeObjectDetector` objects per frame in a blocking loop with zero temporal smoothing.

## 2. Recovered Original Functional Requirements (`FR1`–`FR15`, from `cf56a48^:README.txt`)

- **FR1:** Load portrait photo (file or camera), normalize, resize.
- **FR2:** Automatic face and facial part detection with manual fallback.
- **FR3:** Facial reference points / landmarks.
- **FR4:** Smooth local geometric warping (`localWarp`, `localBulge`).
- **FR5:** Aging and rejuvenation effects.
- **FR6:** Facial expression transformations (Phase 1+ target: Smile, Sad, Angry, Surprise, Neutral/reset; plus geometric Eyebrow Raise, Eye Enlargement, Face Slimming).
- **FR7:** Identity preservation proxies (ROI-masked SSIM, PSNR, normalized landmark displacement, background preservation, warp displacement, mask boundary quality, spectral energy — explicitly distinguished from biometric identity verification).
- **FR8:** Virtual makeup (lipstick, eyeshadow, blush).
- **FR9:** Hair segmentation.
- **FR10:** Luminance-preserving hair recoloring.
- **FR11:** Accessory try-on (glasses).
- **FR12:** Local virtual product catalog.
- **FR13:** Live camera virtual try-on.
- **FR14:** Before/after visual comparison.
- **FR15:** Quantitative quality & performance metrics and export.

## 3. Approved Stack & Boundaries

- **Core Stack:** Python 3.11 x64, `uv`, NumPy (2.x preferred), SciPy, OpenCV (`opencv-python`), scikit-image (in later quality/segmentation phase), PySide6, PyQtGraph, `pytest`, Ruff, GitHub Actions.
- **Optional Providers:** MediaPipe or ONNX Runtime strictly behind abstract geometry/segmentation provider interfaces, with a working classical CV fallback.
- **Legacy MATLAB Files:** Remain in repository root during Phase 1; relocation to `legacy_matlab/` will only be considered after the Python application reaches a validated working state.
