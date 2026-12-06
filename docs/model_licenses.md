# Optional Model Attribution & Licenses

All optional ONNX models cached locally under `models/` (excluded from Git via `.gitignore`) are used strictly for local facial detection and landmark estimation.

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
