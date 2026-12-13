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
  [sample.jpg](sample.jpg). The demo writes its results under `results/`.
- [smokeTest.m](smokeTest.m) reads the sample beside the script and writes to
  `test_results/`. The local sample is a byte-for-byte copy of the
  [Python fixture](../sample.jpg) so both projects retain their original paths.
- [liveTryOn.m](liveTryOn.m) is the webcam demo. It requires the MATLAB Support
  Package for USB Webcams and automatic detection.

The original [ellipseMask.m](ellipseMask.m#L2) contains a malformed second line
that can interrupt the demos and smoke test. See the [engineering notes](../docs/phase0b_reference.md)
for this and other inherited limitations.

## Historical references

The [original repository README](README.original.md) and
[example output](example_results.png) are preserved here. The longer English
project guide predates the branch point. Read it with
`git show 'cf56a48^:README.txt'` from the repository root.
