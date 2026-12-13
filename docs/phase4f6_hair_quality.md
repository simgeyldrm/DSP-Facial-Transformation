# Backend visibility and advanced still-image hair quality

Launch with `--hybrid-quality --compute cpu` or use the existing GPU environment with
`--hybrid-quality --compute cuda`. Still Studio and Live Try-On report the requested
geometry and compute mode separately from the accepted result. The tooltip includes
per-model session providers and fallback reasons. CUDA in this display describes ONNX
inference. DSP compositing and YuNet remain on the CPU.

Only Still Studio hair tint requests the extra 512 model. The existing SelfieMulticlass
segmentation and classical fallback remain available when weights or runtime are absent.
Live Try-On keeps its original geometry, tracking, lip masks, glasses and capture behavior.

## Model and conversion

[Google's MediaPipe HairSegmenter model card](https://huggingface.co/litert-community/MediaPipe-ImageSegmenter-Hair)
declares Apache-2.0. Obtain the official v1 TFLite artifact from the URL in
`vision/hair_segmenter.py`. Place it in the ignored `models/` directory. Reference SHA-256
`2628cf3ce5f695f604cbea2841e00befcaa3624bf80caf3664bef2656d59bf84`.
The deterministic local ONNX export has SHA-256
`b020ed63cff303d8335dd3bb74f274a980cd3f5dee5903775cf44f81936faf21`.
Neither runtime path downloads weights.

The reference metadata specifies mean 0 and standard deviation 255 for byte RGB. Still
inference supplies equivalent unit RGB with a zero fourth channel for the empty previous
mask. The two output channels contain background and hair logits in that order.
The converter translates the pinned graph's pooling and argmax to ONNX MaxPool, unpooling
to a scatter with unique destinations, and biased transpose convolution to ConvTranspose
with an explicit trailing slice for SAME_UPPER padding. Tools run outside production.

```powershell
$env:PYTHONPATH = 'src;.venv/Lib/site-packages'
.\results\phase4f1\tools\Scripts\python.exe -B scripts/convert_hair_segmenter.py models/hair_segmenter_512.tflite models/hair_segmenter_512.onnx
$env:PYTHONPATH = 'src'
.\results\phase4f4\gpu\Scripts\python.exe -B scripts/review_advanced_hair.py --reference-python results/phase4f1/tools/Scripts/python.exe
```

## Local visual set and interpretation

The replay uses the bundled sample and the four public files below. Keep photos, markings,
model weights and evidence under the ignored directories. The cases cover wavy brown
hair with a central part, straight blonde hair, saturated copper curls, dark tightly
coiled hair in sunlight and short swept-back hair. Use images only for this local review.
Photographic copyright status and permission for wider distribution are separate.

| Local file | Source and attribution | License |
| --- | --- | --- |
| `hair-set/blonde.jpg` | [Karen nyberg.jpg](https://commons.wikimedia.org/wiki/File:Karen_nyberg.jpg), NASA | U.S. public domain |
| `hair-set/copper.jpg` | [Woman With Red Hair.jpg](https://commons.wikimedia.org/wiki/File:Woman_With_Red_Hair.jpg), George Hodan | CC0 |
| `hair-set/natural.jpg` | [Natural hair.jpg](https://commons.wikimedia.org/wiki/File:Natural_hair.jpg), @photosbyphab, 960-pixel preview | CC0 |
| `hair-set/side-part.jpg` | [Kayla Barron, NASA portrait (2020) b.jpg](https://commons.wikimedia.org/wiki/File:Kayla_Barron,_NASA_portrait_(2020)_b.jpg), NASA/Josh Valcarcel | U.S. public domain |

The replay reads `results/phase4f6/regions.json`. Spot polygons were marked from original
images before viewing predictions. These cover a sampled part, selected skin patches and
selected strand-edge regions. They do not provide full masks, alpha ground truth or
independent human-review sign-off. Mean effective alpha within these regions tests
coverage and color-spill risk. Texture retention uses luminance residual standard
deviation at Gaussian sigma 1 and 3 within the common eroded interior. A value greater
than 1 can indicate amplification. Visual owner acceptance remains pending.

Continuous fusion uses the 256 model's skin and background evidence and the 512 hair
probability. Guided filtering only adjusts uncertain edges. Agreement can relax the
classical skin prior over confidently classified hair, with eye, lip and semantic skin
protections retained. Remaining scalp tint and side-specific edge misses warrant wider
annotation before generalizing. Trimap matting such as ViTMatte-S could refine ambiguous
strands, but a trimap that marks the scalp as hair cannot correct the semantic mistake.
The replay compares all four presets, profiles actual operator placement and saves
source hashes, parity, support checks and latency in `quality.json`.

On the five local portraits, LiteRT and the converted ONNX graph agreed on every
winning class. The largest hair probability difference was 0.00528. The RTX 3060
profile recorded 273 CUDA node events for HairSegmenter. Warm 512 inference including
preprocessing and transfers was 18.52/20.97 ms median/P95 on CPU and 11.58/13.24 ms
on CUDA. The 256 comparator measured 66.42/71.12 ms on CPU and 9.76/12.24 ms on CUDA.
Largest final CPU/CUDA RGB delta was 0.000953. All 20 renders preserved pixels
outside their effective support bitwise.

Mean effective alpha on the marked sample part fell from 0.625 to 0.600. Across the
marked skin patches, pixel-weighted mean alpha fell from 0.00147 to 0.00133. Strand
spot coverage increased on three of four marked portraits. Across 20 renders, median
absolute deviation from unit relative texture energy at sigma 3 improved from 25.7%
to 18.6%, while sigma 1 deviation increased from 0.6% to 4.1%. The contact sheet still
shows missed hair over the copper portrait's eye and residual scalp tint on the sample.

## Targeted correction

The correction compares against the earlier 4F.6 fused render using the same five
source hashes and unchanged spot polygons. The copper lock above the eye had mean
HairSegmenter probability 0.998 and guided alpha 1.0. The geometric eyebrow
exclusion reduced render alpha to zero. The neighboring occluded eye corner had
render alpha 0.248. Strong hair-model agreement with low semantic skin confidence
now relaxes geometric eye and eyebrow guards, raising those means to 0.850 and
0.850. Visible-eye and visible-brow check regions remain at zero. Lip and
inner-mouth protection remains intact.

A forehead-connected ridge guard follows the local source signal at resolved scales.
The frozen sample scalp spot improved from 0.600 to 0.538 mean final alpha, a 10.3%
relative reduction. The 30% target remains open. The spot includes hair beside the
visible part and was retained as drawn. Marked strand-edge means are unchanged on
all four marked portraits. Fine-scale texture deviation on the curly portrait
improved from 33.9% to 0.23% median across the four presets. This measures luminance
band energy in the common eroded interior. It does not establish aesthetic quality.
All 20 recipes preserved off-support pixels bitwise on CPU and CUDA, with maximum
final RGB difference 0.000967.

ViTMatte-S was exercised locally on the installed CPU ONNX Runtime as an experimental
refinement using a trimap derived from the same unguided mask and the same protected
support. It reduced the scalp spot further to 0.449 but reduced marked strand alpha
on every marked portrait, so guided refinement remains the active method. The
upstream weights are Apache-2.0. The tested FP32 Xenova ONNX conversion has SHA-256
`bf28d2e0be2c073286e88d60ad649d7123da2749a2d99133fd1098d5887e0225`.
[Upstream weights](https://huggingface.co/hustvl/vitmatte-small-composition-1k)
· [ONNX conversion](https://huggingface.co/Xenova/vitmatte-small-composition-1k/blob/main/onnx/model.onnx)

Run the correction replay with the two previous source blobs in
`results/phase4f6b/baseline`. The runner verifies those blobs against the previous
tested snapshot before importing them. The optional model stays under ignored results.

```powershell
$env:PYTHONPATH = 'src'
.\results\phase4f4\gpu\Scripts\python.exe -B scripts/review_hair_correction.py --compare-vitmatte results/phase4f6b/vitmatte-s.onnx
```

The bounded shutdown probe used the previous redirected PowerShell launcher and
recorded six of six ONNX sessions retired by main return and again at interpreter
exit. It completed in 20.94 seconds with exit code 0. The historical stall was
not reproduced, and its cause remains undetermined.

## Phase 4F.15 • Soft trimap and foreground transfer

The guided two-model path now estimates foreground and background colours from
high-confidence seeds in two window sizes. A strand can cross the coarse
background boundary only with support from both models and local RGB separation.
A colour-line residual discounts unrelated colours. Low-contrast and one-sided
windows retain the guided result. Warm flanks attached to the central part use
local ridge contrast with a smooth spatial taper. The skin and mouth exclusions
still bound the final tint.

For mixed pixels, solve for foreground F in linear light from observed I, soft
coverage a and local colour estimates F0 and B0. Minimize
`||I - a F - (1-a) B0||² + (0.2 (1-a))² ||F - F0||²`. Constrain F to permit
both layers in [0,1] and blend toward I when seed support is weak. The multiscale
tone and colour transfer T acts on this foreground. Recompose as
`I + effective_alpha (T(F) - F)`, leaving the background contribution in place.
The effective alpha includes protection and user intensity, independently of
the optical estimate. Background colours can vary inside a window, especially
where hair crosses clothing and sky. Fine tips and curls can still tint unevenly.

Compared with `80289c52` at 85% intensity, the frozen 448-pixel part spot went
from 0.5334 to 0.3722 mean effective alpha. The four marked hair edges improved
from 0.6222 to 0.6560 pooled over 3,642 pixels. The fifth portrait has no marks.
These are spot proxies. The 30% reduction holds for one mixed scalp and hair
spot. Whole-portrait boundary accuracy and broader scalp protection remain open.
The controlled curl tests measure boundary F1 on known mixtures only.

Local replay uses the cached CPU and CUDA predictions and the two verified
baseline modules under ignored `results/phase4f15`. From the repository root run

```powershell
$env:PYTHONPATH = 'src;scripts;tests'
.\.venv\Scripts\python.exe -B results/phase4f15/review.py
```
