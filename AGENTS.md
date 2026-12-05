# DSP Facial Studio — Workspace Rules

## 1. Git Branch & Repository Safety
- Work **exclusively** on branch `feature/dsp-facial-studio-v2`.
- Never modify, commit to, or push to `main`.
- Never automatically push, merge, rebase, force-push, or open pull requests.
- Preserve all existing contributor work and Git history; do not modify or delete legacy `.m` files, `sample.jpg`, `example_results.png`, or `README.md` without explicit approval.
- Ensure `.venv/`, build outputs, and generated test/export folders remain excluded in `.gitignore`.

## 2. Academic & Algorithmic Principles
- All core facial transformations, filtering, warping, color transfers, and spectral/temporal analyses must use **mathematically explainable classical DSP**.
- Never use generative AI to synthesize or alter facial images.
- Keep all image and video processing 100% local; never upload user images or telemetry.
- Machine learning (`MediaPipe` or `ONNX Runtime`) is strictly optional and restricted to face detection, landmark estimation, facial geometry, tracking, and segmentation; maintain a functional classical computer vision and manual fallback that requires zero ML dependencies.
- Distinguish structural preservation proxies (ROI-masked SSIM, PSNR, landmark drift, background preservation) from biometric identity verification.

## 3. Numerical & Engineering Standards
- Canonical internal image format: `numpy.ndarray`, `dtype=float32`, shape `(H, W, 3)` RGB (or `(H, W)` grayscale) in `[0.0, 1.0]`. Use `float64` for filter kernels, FFT/IFFT, Z-transform pole-zero calculations, and quality metrics.
- Document boundary handling, coordinate conventions, and dtype conversions in every DSP module.
- Keep `dsp_facial_studio.core` strictly independent of PySide6/PyQtGraph GUI code.
- Use single-pass inverse mapping (`cv2.remap`) for composed geometric warps and ROI-bounded operations wherever appropriate.
- Reuse persistent detectors/trackers across frames; never re-instantiate detectors per frame.

## 4. Environment, Dependencies & Verification
- Use `Python 3.11.9` (64-bit) via `uv` and `.venv/` (never legacy 32-bit Python 3.7).
- Prefer NumPy 2.x-compatible dependencies unless a verified ML constraint requires otherwise; never install conflicting OpenCV wheels sharing `cv2`.
- Do not install PyTorch, TensorFlow, CUDA Toolkit, Node.js, Docker, or Numba without a measured, approved requirement.
- Verify changes with deterministic `pytest` unit/invariant tests and `ruff check` / `ruff format --check`. Never fabricate test results or performance benchmarks.
- Stop at phase boundaries and request approval before proceeding or committing.
