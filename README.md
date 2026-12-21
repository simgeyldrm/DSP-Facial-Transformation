# DSP Facial Studio

**[Download for Windows](https://github.com/simgeyldrm/DSP-Facial-Transformation/releases/download/v0.1.0/DSP-Facial-Studio-Setup-0.1.0.exe)** · **[Turkish User Manual](https://github.com/simgeyldrm/DSP-Facial-Transformation/releases/download/v0.1.0/DSP-Facial-Studio-0.1.0-TR.pdf)** · **[Academic Preview Release](https://github.com/simgeyldrm/DSP-Facial-Transformation/releases/tag/v0.1.0)** · **[License](LICENSE)**

[English](README.md) · [Türkçe](README.tr.md) · [Windows setup](docs/INSTALL.md) · [Türkçe kılavuz](docs/Kullanim-Kilavuzu.pdf) · [Release notes](RELEASE_NOTES.md)

**Windows x64 · v0.1.0 candidate · EEE 321 Digital Signal Processing**

Simge Yıldırım, Ada Babadağ and Efehan Yılmaz developed DSP Facial Studio to explore how a local change to colour, shape or texture affects an image. Start with a portrait, edit one feature and examine the resulting signal in the spatial and frequency domains. All image processing runs locally.

**Portrait 01 — Natural** · Original → Honey Blonde → Copper → Gold Frame

![Portrait 01 — Natural](docs/images/showcase-01.png)

All three sample portraits are **AI-generated from text**. Each edited panel is a separate result from the application. [Provenance and terms](app/SYNTHETIC-SAMPLES.md)

**Portrait 03 — Curly · Original, Copper, Silver and Black Frame**

![Portrait 03](docs/images/showcase-03.png)

**Portrait 07 — Dark · Original, makeup, smile and eye enlargement, Gold Frame**

![Portrait 07](docs/images/showcase-07.png)

[Sample credits](docs/FIGURES.md) · The first menu item is Natural. Use Signal Chart for filter experiments.

## Try it on Windows

1. Use Windows 11 x64 with .NET Framework 4.8 and the [Microsoft Visual C++ x64 runtime](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist). This review build is **unsigned**. Verify the source and SHA-256 in the release’s SHA256SUMS.txt before opening it. Clean-machine validation is pending.
2. On GitHub, choose **Releases → v0.1.0 → Assets** and download **DSP-Facial-Studio-Setup-0.1.0.exe** and **SHA256SUMS.txt**. The source archives contain no installer. Double-click it and choose a writable parent folder. Setup installs for the current account. No Python installation or terminal commands are required.
3. Select **Use CPU only** for the smaller profile, or clear it on supported NVIDIA hardware. On a compatible device setup recommends CUDA automatically. Review the terms and click **Install** if you agree. Initial internet downloads are approximately 430 MB for CPU or 1.70 GB for CUDA. Allow 4 or 9 GB free respectively.
4. Open **DSP Facial Studio Online** on the desktop. Choose **Still Studio → Load sample → Portrait 01 — Natural**. Increase one effect gradually and export a PNG. Try **Signal Chart** for controlled filtering.

[Setup, removal and rebuild instructions](docs/INSTALL.md) · [Troubleshooting](docs/TROUBLESHOOTING.md) · [Manual in Word](docs/Kullanim-Kilavuzu.docx)

## How an edit becomes a signal

The original MATLAB experiment evolved into four Python workspaces. The public tree contains the desktop implementation. The [MATLAB examples](legacy/README.md) remain available for study. Historical benchmarks refer to the earlier, excluded photograph. Use [the installation guide](docs/INSTALL.md) for the current release. The installer uses app/src, which mirrors src.

| Workspace | Engineering purpose | Source |
|---|---|---|
| Still Studio | Apply a recipe to an immutable source, invalidate only affected stages and export the current revision | [Composition](app/src/dsp_facial_studio/effects/composition.py) |
| Live Try-On | Keep a bounded latest frame, validate motion and pair source and result from the same frame | [Session](app/src/dsp_facial_studio/live_session.py) |
| DSP Laboratory | Compare Gaussian smoothing, detail and high-boost filtering using FFT, phase, energy and residuals | [Signal processing](app/src/dsp_facial_studio/core) |
| Geometry and Segmentation Inspector | Inspect providers, estimated landmarks and soft masks before editing | [Perception](app/src/dsp_facial_studio/vision) |

**Perception.** YuNet detects faces on the CPU. ONNX models estimate landmarks and semantic regions. Hair processing refines uncertain boundaries and uses skin protection. Classical Haar and manual geometry provide alternatives. CUDA accelerates compatible model inference. OpenGL renders depth-tested eyewear independently. The backend display reports actual execution and fallback. No generative synthesis is used.

**Transformation.** For an estimated foreground F, background B and coverage α, the pixel model is I = αF + (1 − α)B. Recolouring the foreground before recomposition limits background tint. Estimation is sensitive to errors where α is small. A composed inverse warp samples the source once. Bilinear interpolation weights the four neighbouring samples by their fractional distances. Pixels outside the warp support remain unchanged by the warp.

![Gaussian smoothing with the input and output spectra](docs/images/fft.png)

**Laboratory.** For the normalized separable Gaussian kernel g, the smoothed image is L = g ∗ I. The residual R = I − L isolates detail. High boost forms I + kR before output range handling. The two-dimensional kernel response is the product of its horizontal and vertical responses. With an unscaled forward transform on M × N pixels, Parseval gives Σ|I|² = Σ|FFT(I)|² / (MN). Use the numerical arrays for energy calculations. The display uses logarithmic magnitude.

## Measured performance

Historical Windows replay on an Intel i7-12700H, 16 GB RAM and RTX 3060 Laptop GPU with 6 GB VRAM. Both profiles used OpenGL, lipstick and glasses. Each row covers the last 120 of 210 synthetic reads at nominal 30 Hz, including fallback frames. Paint rate counts distinct displayed pairs. Latency runs from synthetic read return through the Qt paint handler.

| Inference | Long edge | Painted pairs | Paints/s | Median / P95 latency |
|---|---:|---:|---:|---:|
| CPU | 480 px | 81 | 20.20 | 88.88 / 120.68 ms |
| CUDA | 480 px | 97 | 24.21 | 87.04 / 105.89 ms |
| CPU | 640 px | 51 | 12.47 | 130.96 / 148.65 ms |
| CUDA | 640 px | 61 | 15.13 | 118.75 / 138.60 ms |

At 640 px CUDA increased displayed throughput by about 21%. Camera exposure, capture buffering and monitor scan-out were excluded. These are historical application measurements. The new installer has no clean-machine benchmark. Windows may warn about an unknown publisher. Stop if you cannot verify the download.

## Boundaries and rights

A hair part can be misclassified, ear locations may be estimated and a lost face can suppress an effect. Aging illustrates texture and shape changes. Image similarity cannot establish identity or aesthetic quality. See [limitations](RELEASE_NOTES.md) and [figure credits](docs/FIGURES.md).

Original project code is source-available under [PolyForm Noncommercial 1.0.0](LICENSE). Use, modification and distribution are allowed under its terms. Preserve the terms or official URL and the required notice in [AUTHORS.md](AUTHORS.md). Commercial uses outside the permitted purposes require separate permission from the rights holders. [Third-party terms](THIRD_PARTY_NOTICES) remain independent.

[Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)

[Licensing review](docs/LICENSING.md)
