# Phase 4F.4 CUDA inference

The Windows x64 Python 3.11 profile pins ONNX Runtime GPU 1.32.0, CUDA runtime wheel 13.5.76 and cuDNN wheel 9.29.0.40. The tested RTX 3060 Laptop has compute capability 8.6, 6144 MiB VRAM and driver 621.40, with CUDA 13.5 driver support. NVIDIA lists R620 for CUDA 13.5 and Ampere for cuDNN 9.29. ORT requires the compatible CUDA 13 and cuDNN 9 families for this wheel. [CUDA 13.5 release notes](https://docs.nvidia.com/cuda/archive/13.5.0/cuda-toolkit-release-notes/index.html) · [cuDNN matrix](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.29.0/reference/support-matrix.html) · [ORT CUDA provider](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)

```powershell
uv venv --python .venv/Scripts/python.exe results/phase4f4/gpu
uv pip install --python results/phase4f4/gpu/Scripts/python.exe -r gpu-requirements.txt
$env:PYTHONPATH = 'src'
.\results\phase4f4\gpu\Scripts\python.exe -m dsp_facial_studio.app --hybrid-quality --compute auto
```

`--compute cpu` selects ORT CPU. `auto` and `cuda` prefer CUDA with explicit CPU fallback. The application reports actual session providers and fallback reasons on stderr. CPU is the default. Classical mode requires neither optional model runtime. Each ONNX model owns a persistent session and sends a single input tensor and receives only the model outputs. Current downstream DSP uses CPU arrays. The installed OpenCV wheel reported zero CUDA devices and no CUDA DNN targets. YuNet remains CPU.

Run `scripts/benchmark_compute.py cpu` and `scripts/benchmark_compute.py cuda` in separate GPU-profile processes with the same portrait. Timings report warm median/P95 and profiling runs separately. Device-bound upload/download samples include host-side binding or allocation overhead. VRAM records board-wide snapshots on WDDM. Working set is process-scoped. Offline live FPS includes serialized analysis and rendering and excludes camera and GUI. Replay scheduling uses a common 55 ms analysis delay for matched tracking decisions.

CUDA ran both graphs. cuDNN emitted a plan-selection diagnostic on segmentation, with successful inference and CUDA node placement in the sampled profile. The exported segmentation graph also emits an existing Resize deprecation warning. CUDA increased process peak working set from about 410 to 1222 MiB. The sampled still workload used 1705 MiB board-wide, from a 1420 MiB CUDA-process baseline. No system driver changes were made.

The 640-pixel CUDA still sample spent about 97 ms on hair recoloring and 39 ms on glasses in the final timed iteration. The standalone CPU glasses pass measured 34.3/51.8 ms at 480 and 49.5/69.0 ms at 640. This batch leaves the DSP on CPU. No matching GPU DSP implementation was measured.
