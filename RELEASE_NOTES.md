# DSP Facial Studio v0.1.0

Windows x64 academic preview by Simge Yıldırım, Ada Babadağ and Efehan Yılmaz.

## Download and install

In Assets choose DSP-Facial-Studio-Setup-0.1.0.exe and SHA256SUMS.txt. The automatic source archives do not include the installer. Turkish instructions are available in PDF and DOCX. Windows 11 x64, .NET Framework 4.8, the Microsoft Visual C++ x64 runtime and an internet connection for setup are required. Select CPU only for the smaller download.

**Unsigned preview.** Windows may display an unknown publisher or SmartScreen warning. Verify provenance independently. Do not bypass security controls. Clean Windows installation has not been validated. Historical replay rates are not guaranteed camera frame rates.

Original code uses PolyForm Noncommercial 1.0.0. Retain LICENSE, AUTHORS.md and THIRD_PARTY_NOTICES. Third-party libraries, model exports and artwork keep their own terms.

## Included

- Still Studio with reversible recipes, colour and texture processing, expression warps, 3D eyewear, PNG/JPEG export and revision-aware quality metrics.
- Live Try-On with named camera selection, manual index fallback, paired previews and handoff of an original frame to Still Studio.
- DSP Laboratory with frequency plots, filtering and evidence export. Geometry and Segmentation Inspector with mask and landmark views.
- Four samples: Portrait 01 — Natural (default portrait), Portrait 03 — Curly, Portrait 07 — Dark and Signal Chart. Online Setup downloads the appropriate runtime and pinned models. Setup excludes the MATLAB examples. The source includes legacy/ for academic reference and excludes the restricted development portrait, private assets and environments.

## Known limits

The automatic nose detector can fall back to an estimate. Landmark, scalp and segmentation accuracy across a representative population remains unverified. Fine hair, occlusion and large head turns can reveal misalignment. Ear fitting is approximate. CPU eyewear uses different geometry. Positive sampled Jacobians do not prove global invertibility. Recolouring has gamut limits. Aging may amplify noise.

Camera drivers can block reads. During low-confidence tracking the original frame may appear. Physical performance varies. Earlier testing recorded intermittent native shutdown and launcher stalls and a 456.54 ms startup heartbeat gap. Their causes remain unresolved. Avoid repeatedly forcing restarts.

The underlying application has prior offline validation. The updated package has packaging checks only. Full online installation, interrupted downloads, reinstall and removal on clean Windows remain deferred. See [setup](docs/INSTALL.md) and [troubleshooting](docs/TROUBLESHOOTING.md).

The three demonstration portraits are AI-generated from text. Signal Chart is project artwork.
