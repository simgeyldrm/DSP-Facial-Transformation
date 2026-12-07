# Optional Model Attribution & Licenses

Optional models cached under the Git-ignored `models/` directory run locally for facial detection, landmark estimation and segmentation.

## 1. YuNet Face Detector (`face_detection_yunet_2023mar.onnx`)
- **Type:** Trained CNN-based face detector (5 keypoints + bounding box)
- **Authors / Upstream:** Shiqi Yu (`libfacedetection.train`), OpenCV Zoo (`opencv/opencv_zoo`)
- **Immutable Commit:** `f12e12798e8314f7c074a6656816c048dcc95b7a`
- **License:** MIT License (`Copyright (c) 2020 Shiqi Yu`)
- **Size & SHA-256:** `232,589` bytes | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`

## 2. MediaPipe Face Landmarker ONNX (`face_landmarker_Nx3x256x256.onnx`)
- **Type:** 478-point 3D facial landmark estimation model (256x256 RGB crop)
- **Original Weights:** Google AI Edge MediaPipe (`face_landmarker.task` v2)
- **ONNX Export:** Yakhyokhuja Valikhujaev (`yakhyo/mediapipe-face-mesh-onnx`, release `weights`)
- **License:** Apache License 2.0
- **Size & SHA-256:** `4,864,717` bytes | `111795f8703cdeb6d0c68a9f3cc966a0f23f8786bb00f4577a11f461fc4276ac`

## 3. MediaPipe SelfieMulticlass

Google MediaPipe published these multiclass segmentation weights under Apache License 2.0. The prototype uses the ONNX conversion by senty-au, pinned separately from Google's reference model. Preserve attribution and license notices if redistributing model files. The application verifies bytes and SHA-256 before creating a CPU session and performs no automatic downloads.

| Artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| [Google-documented LiteRT reference, revision c7b7e9e0](https://huggingface.co/litert-community/MediaPipe-ImageSegmenter-Selfie-Multiclass/tree/c7b7e9e0f1e73c10a12114379077b5257e60c25c) | 16,371,837 | `c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0` |
| [senty-au ONNX conversion, revision 6db8421a](https://huggingface.co/senty-au/selfie_multiclass_256x256-ONNX/tree/6db8421a7150ac20558f2c24675078eb3a1a04d0) | 16,454,560 | `35ec1ecd9ee7f85073c99c00020b7f6751b69506eeacf683bc8665f6117f85b0` |

[Google model documentation](https://developers.google.com/edge/mediapipe/solutions/vision/image_segmenter#multiclass-selfie-segmentation-model) · [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)
