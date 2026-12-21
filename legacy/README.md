# Facial Transformation and Virtual Try-On in MATLAB

This directory preserves the original EEE 321 Digital Signal Processing project
from commit `cf56a48`. Its 23 MATLAB files cover face detection, masking,
makeup, hair recoloring, local warps, aging, glasses and quality measurements.
DSP Facial Studio implements these workflows in Python. The MATLAB code remains
available for studying the original algorithms and tracing requirements.

## Working with the original files

Set MATLAB's Current Folder to this directory. The original project uses Image
Processing Toolbox. Automatic detection uses Computer Vision Toolbox.

- [main.m](main.m) opens the still-image demo. Cancel the file chooser to use
  [AI-generated Portrait 01](../sample.png). The demo writes its results under `results/`.
- [smokeTest.m](smokeTest.m) uses the same [Natural portrait](../sample.png) and a portrait-specific box.
- [liveTryOn.m](liveTryOn.m) is the webcam demo. It requires the MATLAB Support
  Package for USB Webcams and automatic detection.

The original [ellipseMask.m](ellipseMask.m#L2) contains a malformed second line
that can interrupt the demos and smoke test. See the [engineering notes](../docs/phase0b_reference.md)
for this and other inherited limitations.

## Historical references

The [historical README](README.original.md) describes the earlier demo. The previous portrait and its output are excluded. See [credits](../THIRD_PARTY_NOTICES).
