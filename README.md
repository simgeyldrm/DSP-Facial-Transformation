# DSP Facial Studio

DSP Facial Studio is a local Python desktop application for the EEE 321 Digital
Signal Processing project. Still Studio and Live Try-On apply classical DSP
effects to portraits and video. The DSP Laboratory and Geometry & Segmentation
Inspector show how filters, landmarks and masks affect the results.

## Run on Windows

For the standalone application, follow the [Windows installation guide](docs/phase5b_windows.md).
To launch from a checkout with Python 3.11.9 and uv, run these commands at the repository root.

```powershell
uv sync --locked
.\.venv\Scripts\python.exe -m dsp_facial_studio.app
```

The default setup supports classical and manual geometry. See the
[model guide](docs/model_licenses.md) for optional local models.

## Repository structure

| Path | Contents |
| --- | --- |
| [src/dsp_facial_studio/](src/dsp_facial_studio/) | Desktop workspaces, DSP, perception and rendering |
| [tests/](tests/) | Automated tests and regression fixtures |
| [scripts/](scripts/) | Demos, benchmarks and validation tools |
| [scripts/windows/](scripts/windows/) | Windows launcher, packaging tools and licensed portrait |
| [docs/](docs/) | Requirements, methods and validation reports |
| [legacy/](legacy/README.md) | Original MATLAB project, sample and example results |
| [sample.jpg](sample.jpg) | Source checkout sample shared by the application, demos and tests |
| [pyproject.toml](pyproject.toml), [uv.lock](uv.lock), [.python-version](.python-version) | Python environment and project settings |
| [gpu-requirements.txt](gpu-requirements.txt) | Optional CUDA environment |
