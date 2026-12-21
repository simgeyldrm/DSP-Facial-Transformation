> Historical private build only. The public online installer replaces scripts/windows. See [current instructions](INSTALL.md).

# Phase 5B Windows installation

This is an unsigned, private local build for Windows 11 x64. It does not install Python,
modify PATH, install drivers or open a camera on startup. Use the app folder on a
local disk. A shortcut alone can live on a synced Desktop.

## Install and remove

1. Verify the ZIP against the separately recorded SHA-256. Extract the entire archive
   into a new local directory with short paths and at least 4 GiB free. Do not run the
   executable inside the ZIP. Keep personal work outside the application folder.
2. Double-click **Check Installation.cmd**. The check reads every recorded payload
   hash, verifies installed distribution versions, opens the Haar cascades, runs YuNet
   and three ONNX graphs with blank inputs and checks the OpenGL context. The first
   full check may take a minute. A manifest detects accidental changes. It does not
   authenticate a publisher.
3. Double-click **Create Desktop Shortcut.vbs**, or use Windows **Send to Desktop**
   where Windows Script Host is unavailable. Start **DSP Facial Studio.exe**. Use
   **Still Studio → Load sample** to choose **Portrait 1**, **Portrait 2** (local only) or **Signal Chart**.
   **Open** loads your own images. DSP Lab starts with the signal chart.
   **Start CPU.cmd** forces CPU inference and procedural CPU glasses.
4. To upgrade, extract to a new directory, check it, remove the old shortcut and create
   the new shortcut. To uninstall, exit the application and remove its shortcut and
   application directory. Optionally remove logs under `%LOCALAPPDATA%\DSP Facial Studio`.
   Do not delete user exports or calibration files.

The launcher sets private DLL paths for its child and uses CPython isolated mode,
`python311._pth` and a private standard library. The optional inference sessions stay
lazy in normal use. GPU presence does not guarantee execution. Inspect the per-effect
tooltips and `startup.log` to distinguish requested and active providers. CUDA failures
can fall back to CPU and OpenGL can fall back separately. Failed face models select
classical mode. Invalid hair weights reduce segmentation to available methods.
The Windows x64 Microsoft Visual C++ runtime must be available. No GPU is required
for the CPU path. Only the RTX 3060 Laptop system was physically available here.

The complete original CLI remains available in the app folder, including ear calibration.
For example, from that folder with a valid owner-supplied calibration file, run

```powershell
.\runtime\python.exe -I -B -m dsp_facial_studio.app --hybrid-quality --compute auto --eyewear opengl --ear-fit C:\Local\ears.json
```

## Packaging decision and rebuild

[PyInstaller](https://pyinstaller.org/en/stable/operating-mode.html) would add another
build tool and require explicit checks for Qt plugins, dynamically loaded inference
libraries and model data. A private folder preserves the tested wheel layout and
allows direct integrity checks. It costs disk space. This build copies a scoped
[Windows CPython](https://docs.python.org/3.11/using/windows.html) runtime from an existing
3.11.9 installation. It does not copy virtual-environment launchers or editable
project links. Do not install packages into the resulting application.

Use the repository root, the established Python 3.11.9 build environment with
NumPy and OpenCV, the x64 .NET Framework C# compiler, and a local build profile
matching `gpu-requirements.txt`. The profile argument is an input only. It may
be any prepared environment with those pins. The builder checks distribution
metadata and SHA-256 entries in the installed wheel records. It includes colorama
because PyQtGraph imports it on Windows. Keep the four verified ONNX files in
the build machine's ignored `models` folder. Obtain them separately as specified
in the model and conversion notes. No weights or package dependencies download
during packaging. Rebuild into fresh paths. PE timestamps and ZIP timestamps can
vary. The version and file manifest identify the actual output.

```powershell
$env:PYTHONPATH = 'src'
$bundle = '..\DSP Facial Studio'
$profile = 'results\phase4f4\gpu'
.\.venv\Scripts\python.exe -B scripts/windows/build_bundle.py $bundle --profile $profile
& "$bundle\runtime\python.exe" -I -B scripts/windows/smoke.py $bundle results/phase5b/clean-auto
& "$bundle\runtime\python.exe" -I -B scripts/windows/smoke.py $bundle results/phase5b/clean-cpu --cpu
& "$bundle\runtime\python.exe" -I -B scripts/windows/check_fallback.py $bundle
New-Item -ItemType Directory -Force dist
& "$bundle\runtime\python.exe" -I -B scripts/windows/archive.py $bundle dist/DSP-Facial-Studio-0.1.0-win-x64-local.zip
```

The smoke checks use the actual executable, misleading external Python paths, the
private interpreter, a hidden Qt window and an injected source that prohibits camera
use. They check the icon, four workspaces, DSP chart processing, Still Studio readiness
and successful exit. The fallback checks simulate an absent driver and incorrect
manifest hashes in memory. The archive writer hashes each input and verifies ZIP CRCs.
The original 5A regression evidence remains applicable to the unchanged visual engine.

## Redistribution boundary

This is an installation for the owner. Do not publish the ZIP. Retain the embedded
[YuNet MIT notice](https://raw.githubusercontent.com/opencv/opencv_zoo/f12e12798e8314f7c074a6656816c048dcc95b7a/models/face_detection_yunet/LICENSE)
and the notices within the four OpenCV Haar XML files. Retain the Apache 2.0 license,
modification statements and applicable notices for the
[landmarker](https://github.com/yakhyo/mediapipe-face-mesh-onnx/blob/main/LICENSE),
[SelfieMulticlass](https://huggingface.co/senty-au/selfie_multiclass_256x256-ONNX),
[HairSegmenter](https://huggingface.co/litert-community/MediaPipe-ImageSegmenter-Hair)
and [canonical mesh](https://raw.githubusercontent.com/google-ai-edge/mediapipe/cad7f3ab99ebf175947e40c5252c642612aae927/LICENSE).
The [Innerscene](https://www.innerscene.com/tools/library/3d-parts/rectangular-acetate-glasses-a635b3cb)
and [Poly Haven](https://polyhaven.com/license) model assets are CC0. The default build
does not ship reference models, test photos, MATLAB assets or private annotations.
The chart and icon are built from geometric primitives. The approved CC0 photo, **Portrait 1**, is
[Portrait with black hair](https://commons.wikimedia.org/wiki/File:Portrait_with_black_hair,_3080644.jpg)
by himanshugunarathna (Pixabay 3080644), released under
[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). The original 5340 × 3336
JPEG is unchanged. The builder and ZIP writer check `scripts/windows/portrait.sha256`.
The installed `NOTICES.txt` includes the source, license and digest. The packaging smoke
test triggers each available menu action in order and checks native dimensions and export readiness.

**Portrait 2** is the original 1214 x 1295 development JPEG. Its redistribution
rights remain unresolved. For the owner's private installation only, add
`--local-portrait` to the build, smoke and archive commands. The build verifies
`scripts/windows/local-portrait.sha256` and copies the original bytes. The default
build excludes it and the default archiver rejects packages containing it.
Never publish the local ZIP or upload a new copy of this image.

External distribution still requires a packaging review of the actual third-party
binaries, including [Qt module licensing and relinking](https://www.qt.io/development/open-source-lgpl-obligations),
[CUDA](https://docs.nvidia.com/cuda/eula/index.html), the installed cuDNN SDK supplement,
FFmpeg and Microsoft runtime terms. Keep third-party notices and provide required
library sources and downstream terms before considering publication. See
`NOTICES.txt` and the package metadata and licenses included with this build.
