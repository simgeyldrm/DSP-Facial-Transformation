# License scope for the 0.1.0 candidate

The owners approved public publication. This snapshot is prepared for review. The authoritative text for original project-owned code is the byte-for-byte [PolyForm Noncommercial 1.0.0](../LICENSE) file from the [official 1.0.0 tag](https://github.com/polyformproject/polyform-licenses/blob/1.0.0/PolyForm-Noncommercial-1.0.0.md). Its SHA-256 is `c0ea4a896d2c8c394b29f9427589996db826cd501c512279ff0ed3ef48fabbe5`. Attribution appears separately in [AUTHORS.md](../AUTHORS.md). The authors’ notice must travel with copies. Include the license text or its official URL. The text defines permitted purposes, including specified organizations. Use that definition when considering commercial permission. This is a source-available, noncommercial license.

See [THIRD_PARTY_NOTICES](../THIRD_PARTY_NOTICES) for the assets and [figure credits](FIGURES.md) for the screenshots. [Portrait provenance](../app/SYNTHETIC-SAMPLES.md) describes the AI-generated examples and their terms. These portraits are not CC0 photographs. The project-owned MATLAB examples are in legacy/ and excluded from Setup. The old development image and its derivatives are omitted entirely.

## Scope of this source and setup pair

The release contains application source and a downloader. Users obtain the Python runtime, wheels and models from publishers. Neither the source tree nor Setup conveys the installed Qt, FFmpeg, CUDA or ONNX binaries. Do not share populated installations or caches under these instructions.

### Library rights

The noncommercial limitation applies to the authors' code. It does not restrict modification, replacement, debugging or redistribution of third-party libraries under their own terms. In particular, users may reverse engineer the combined work as needed to debug changes to LGPL libraries. Retain the license, attribution and notices for each component. See [LGPL section 4](https://opensource.org/license/lgpl-3-0), [Qt module licensing](https://doc.qt.io/qt-6.12/licensing.html) and the supplied [LGPL text](../app/notices/licenses/LGPL-3.0.txt).

The application uses shared PySide6 libraries. Importing the directly used modules in the pinned 6.12.1 environment loaded Qt Core, Gui, Widgets, OpenGL, Multimedia and Network. None appears on Qt's GPL-only list. The wheel inventory is broader than those imports. Do not add a GPL-only linkage under these terms. This check did not exercise every plugin or camera path.

For a compatible local build, work on a separate installation. With the program closed, replace the relevant shared libraries in runtime/Lib/site-packages, keeping the binding ABI and compatible dependencies. Normal startup skips runtime file hashes but checks package versions. For a different distribution version, update only its version in the local manifest.json packages entry after validating compatibility. The installer pins still apply to fresh installs. The integrity command reports changed hashes by design. Keep the original for recovery. Source for the launcher and bootstrap is included. Replacement with a newly built library remains untested.

### Multimedia

[Qt Multimedia](https://doc.qt.io/qt-6/qtmultimedia-attribution-ffmpeg.html) and [OpenCV Python](https://github.com/opencv/opencv-python#licensing) use FFmpeg. Both cached avcodec-63.dll and opencv_videoio_ffmpeg4140_64.dll identify LGPL 2.1 or later. Their hashes matched both prior installation records. Binary markers support the upstream statements but do not provide a full codec inventory or patent clearance. No codec patent rights are granted here. The application uses local camera frames and still images. For any future runtime bundle, first verify the exact builds, applicable codec rights, matching source, build configuration and user relinking route for each library under the [FFmpeg guidance](https://ffmpeg.org/legal.html). Do not treat this review as clearance for bundling.

### Model downloads

YuNet's MIT text matches the pinned OpenCV Zoo revision. The [landmark publisher's release](https://github.com/yakhyo/mediapipe-face-mesh-onnx/releases/tag/weights) lists the exact SHA-256 recorded in [sources.json](../app/sources.json). The exporter repository and [Google model card](https://huggingface.co/litert-community/MediaPipe-FaceLandmarker) indicate Apache 2.0. This does not independently establish a separate grant for every release asset. The [SelfieMulticlass revision](https://huggingface.co/senty-au/selfie_multiclass_256x256-ONNX/tree/6db8421a7150ac20558f2c24675078eb3a1a04d0) declares Apache 2.0 and its LFS digest matches. [HairSegmenter](https://huggingface.co/litert-community/MediaPipe-ImageSegmenter-Hair) is converted locally. Upstream MIT and Apache terms, modification records and hashes stay separate from PolyForm. Reassess artifact-specific rights before mirroring or embedding weights.

### Practical limits

The current profile involves direct user acquisition, including optional NVIDIA packages governed by the [CUDA](https://docs.nvidia.com/cuda/eula/index.html) and [cuDNN](https://docs.nvidia.com/cudnn/reference/eula/) terms. Use CPU only to omit them. Third-party licensing does not itself establish a requirement to sign the installer or run clean-machine tests. Both are outstanding release-quality items. The official PolyForm URL may be unreachable on some networks. The complete unmodified license is included locally.
