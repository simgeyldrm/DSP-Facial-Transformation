# Phase 4E.2 · Camera device selection and offline validation

Phase 4E.2 implements named device discovery and an explicit OpenCV index fallback. Integrated, USB and compatible virtual cameras can appear in the Qt catalogue. A named selection displays availability and disables Start because the existing OpenCV entry point cannot verify the corresponding device identity. The manual route starts only on an explicit action. This checkpoint covers offline behavior. Physical device discovery, actual index-to-device identity and driver behavior remain unverified on hardware.

## Device discovery and identity

`CameraDeviceCatalogue` creates a `QMediaDevices` monitor on the first eligible Live Try-On visit. It reads the video input descriptors and their opaque `QCameraDevice.id()` byte arrays. It never creates a `QCamera` or opens a capture stream. The selector uses those IDs to preserve a choice when rows reorder, and adds ordinal suffixes to disambiguate duplicate names. The suffix is a display label. On removal, the selected identity remains visible and unavailable until the owner changes selection or that same identity returns. Qt notifications and **Refresh Devices** retrieve updated metadata. A descriptor with an empty ID is excluded. An unnamed descriptor with an ID is labeled “Unnamed camera.” [Qt device enumeration](https://doc.qt.io/qtforpython-6/PySide6/QtMultimedia/QMediaDevices.html) · [Qt device ID contract](https://doc.qt.io/qtforpython-6/PySide6/QtMultimedia/QCameraDevice.html)

The default **Manual device index (OpenCV)** option uses the integer supplied by the owner, with the existing `CAP_ANY` backend selection. The Qt device ID is neither converted to an integer nor paired with a row ordinal. The Windows MSMF implementation enumerates its own device list at open and selects by index. Even a separately obtained MSMF symbolic-link match would leave an index re-enumeration gap at open, without a public capture API to confirm the opened physical device identity. Catalogue errors keep any existing named selection blocked and explain how to choose manual mode explicitly. A manual open failure reports the selected index and directs the owner to check the index, permissions, and other applications. [OpenCV VideoCapture](https://docs.opencv.org/4.x/d8/dfe/classcv_1_1VideoCapture.html) · [OpenCV MSMF implementation](https://github.com/opencv/opencv/blob/4.14.0/modules/videoio/src/cap_msmf.cpp#L3468-L3509) · [Microsoft device symbolic link](https://learn.microsoft.com/en-us/windows/win32/medfound/mf-devsource-attribute-source-type-vidcap-symbolic-link)

If separately approved, the smallest direct named-capture design is a capture adapter bound to the selected `QCameraDevice` through `QCamera`, `QMediaCaptureSession`, and `QVideoSink`. Resolve and compare the selected ID against a fresh catalogue on explicit Start and fail closed if it disappeared. Keep Qt objects and start/stop on their designated event-loop thread. Copy accepted frame pixels before leaving the Qt frame lifetime, and feed the existing bounded current-frame delivery and revision checks. Require exclusive ownership through completion of camera and callback retirement, and test disconnection, privacy permissions, negotiated format and conversion with fake sources before a device-specific physical check. Keep OpenCV available only through explicit manual selection. This is a design proposal awaiting approval. [Qt camera device binding](https://doc.qt.io/qtforpython-6/PySide6/QtMultimedia/QCamera.html)

## Session lifecycle

- Opening the application or Live Try-On, selecting a row, and refreshing devices never issue Start. Both the UI and the start handler enforce the identity rule.
- Source settings and Refresh stay disabled while the worker owns capture or is retiring. Monitor changes during retirement mark the catalogue dirty for refresh once it can be edited again. A source or resolution change cancels a queued Restart. A new selection requires the old session to retire and another explicit Start. An explicit Restart still works for the unchanged source.
- Capture and analysis continue to use the accepted single-owner workers, latest-frame delivery, current-session and revision checks, synchronized frame pairs, and exact-current-frame fallback. Snapshot availability resets with the session. The original frame and editable recipe transfer to Still Studio and initiate retirement before a future capture can start.
- The default preview long edge is 480 pixels, with 640 pixels available. The raw capture request remains 640 × 480 at 30 fps. Lipstick and glasses remain the two live effects. The capture, live-session, live-analysis, DSP, transformation, and default Classical Haar paths are preserved.

## Offline evidence

The validation used Python 3.11.9 on Windows, PySide6 6.12.1, Qt offscreen and injected camera metadata or synthetic frame sources. The suite runner replaces physical Qt discovery with an empty fixture and makes unexpected Qt or OpenCV capture fail. The selector tests supply their own catalogue, including a fake implementation of the Qt metadata API. Classical-only verification disallows importing ONNX Runtime. Tests use OpenCV with one thread. No physical enumeration or capture was performed.

| Check | Result |
| --- | --- |
| Ruff lint and Ruff format check | Passed. 109 Python files checked for formatting. |
| Full pytest | 498 passed in 59.17 s, including all 486 previously accepted tests. [Log](../results/phase4e2/ordered-full.txt) |
| Classical-only pytest | 490 passed and eight expected ONNX skips in 56.43 s. [Log](../results/phase4e2/ordered-classical.txt) |
| Focused UI and concurrency pytest | 150 passed in 44.64 s, including all 138 previously accepted focused tests. [Log](../results/phase4e2/ordered-focused.txt) |
| Git whitespace and scope | All six paths checked. The index is empty, main and feature HEAD match their starting SHAs, and all 26 original paths are unchanged. |
| Selector and existing Live Try-On tests | 27 passed in the targeted run before the final popup polish. The final five-code-file snapshot was exercised by the full suite. |
| Phase 1 headless demos and model cache | Gaussian and high-boost demos passed. Both cached ONNX files passed offline registry integrity checks. |
| Phase 2 and Phase 3 replays | All 27 masks, 48 overlays, 18 lipstick outputs, 40 tint images, 77 geometric images and 33 skin images matched. Phase 2 original grid pixels and JSON matched. Still replay matched 18 PNGs including nine exports, plus byte-exact JPEG. Live replay matched 19 images across nine synthetic scenarios. |
| Phase 4 evidence | Nine facial-parts and 29 advanced-aging PNGs, plus 52 FR15 PNGs and exact measurement JSON across 17 recipes matched. Phase 4C replay matched 22 lifecycle and applied fields across 11 synthetic states. Phase 4D analytical JSON, pair manifest and all 13 pair NPZ arrays matched, with 13 laboratory screens replayed. |

The first full-suite log ended before a summary. A subsequent run in default test order exited with Windows access violation `0xC0000005` in PyQtGraph's graphics item callback while building the DSP Laboratory for `test_closing_running_preview_retires_source`. The successful full run put the existing test files first and appended the new selector tests. It covered the same collected tests. The native exception's cause and relationship to any prior stall or physical close incident remain undetermined. [Local traceback](../results/phase4e2/verified-full.txt) · [Successful full log](../results/phase4e2/ordered-full.txt) · [Replay manifest](../results/phase4e2/regression-summary.json)

The 12 selector cases cover integrated, duplicate USB and virtual labels, opaque ID routing, a guarded metadata API, reordering, refresh, removal and same-ID return, a different same-name device, missing or failed enumeration, exact manual index and resolution selection, error recovery, no implicit activation, retirement without overlap, stale snapshot rejection, and application close. Existing Live Try-On tests also verify revision rejection, frame pairing, fallback and recipe export.

## Offscreen screenshots

These local images use fake metadata and synthetic frames. The 150% captures exercise Qt device-pixel scaling in the offscreen process. Physical 125% and 150% Windows display validation is still pending.

| State | 100% | 150% |
| --- | --- | --- |
| Menu with integrated, USB and virtual devices | [PNG](../results/phase4e2/final-selector-visuals/01-named-options-menu-100.png) | [PNG](../results/phase4e2/final-selector-visuals/01-named-options-menu-150.png) |
| Named selection with unverified binding | [PNG](../results/phase4e2/final-selector-visuals/02-named-unverified-100.png) | [PNG](../results/phase4e2/final-selector-visuals/02-named-unverified-150.png) |
| Disconnected selected device | [PNG](../results/phase4e2/final-selector-visuals/03-device-disconnected-100.png) | [PNG](../results/phase4e2/final-selector-visuals/03-device-disconnected-150.png) |
| Catalogue error | [PNG](../results/phase4e2/final-selector-visuals/04-catalogue-error-100.png) | [PNG](../results/phase4e2/final-selector-visuals/04-catalogue-error-150.png) |
| Manual fallback | [PNG](../results/phase4e2/final-selector-visuals/05-manual-fallback-100.png) | [PNG](../results/phase4e2/final-selector-visuals/05-manual-fallback-150.png) |
| Running synthetic source | [PNG](../results/phase4e2/final-selector-visuals/06-running-synthetic-100.png) | [PNG](../results/phase4e2/final-selector-visuals/06-running-synthetic-150.png) |
| Capture still retiring | [PNG](../results/phase4e2/final-selector-visuals/07-retiring-ownership-100.png) | [PNG](../results/phase4e2/final-selector-visuals/07-retiring-ownership-150.png) |
| Camera connection error | [PNG](../results/phase4e2/final-selector-visuals/08-connection-error-100.png) | [PNG](../results/phase4e2/final-selector-visuals/08-connection-error-150.png) |

The local [100% manifest](../results/phase4e2/final-selector-visuals/selector-100.json) and [150% manifest](../results/phase4e2/final-selector-visuals/selector-150.json) give exact raster dimensions, button state and availability text.

## Revised files and provenance

| File | Status | Tested Git blob SHA-1 |
| --- | --- | --- |
| `scripts/demo_camera_selector.py` | Added, synthetic offscreen visual evidence | `86f6b39c9d83c3273479112bb07e84cbfd0cb066` |
| `src/dsp_facial_studio/app.py` | Modified, inject catalogue into application shell | `1c0ae7cb2e9506741645cb2a58e1ec7afcb3affc` |
| `src/dsp_facial_studio/camera_devices.py` | Added, metadata catalogue and source controls | `4abfee6c81a8d199b57308058e703a4ae31b4a63` |
| `src/dsp_facial_studio/live_workspace.py` | Modified, selector gating and session ownership integration | `a9b351272d2a801cc60b4be38fee2b19c913ecf6` |
| `tests/test_camera_devices.py` | Added, guarded synthetic cases | `2e3b6988ea670ecb96cc4a38fc93c2948d42f5ac` |
| `docs/phase4e2_camera_devices.md` | Added, implementation and offline validation report | See final manifest for documentation hash. |

The physical protocol, evidence images, logs and manifests are local under ignored `results/phase4e2/`. [Test input hashes](../results/phase4e2/tested-code-blobs-before.txt) · [Post-test hashes](../results/phase4e2/tested-code-blobs-after.txt) · [Final snapshot](../results/phase4e2/final-snapshot.json)

## Physical validation and remaining limitations

The owner must separately approve a specific camera, its known OpenCV index, the allowed scenarios and test window. Start with one device and 480-pixel processing. The Turkish protocol gives the exact launch and activation steps, privacy limits, physical switching and snapshot checks, measurement definitions and the supervised blocked-read procedure. The proposed measurement observer collects scalar telemetry only and would need separate approval before wiring it to a physical session. [Turkish physical operator checklist](../results/phase4e2/operator-camera-checklist-tr.md)

A native driver read that never returns prevents guaranteed retirement or release. A blocked worker keeps exclusive ownership. This batch retains cooperative stopping and does not release a handle concurrently with a read or force-stop a production thread. Actual camera throughput, resource release and restart on available hardware, FR1 physical snapshot handoff, and FR13 physical validation remain open. GUI acceptance counts and read-return timing describe software events. Sensor-to-display timing and physical display FPS require separate measurements.

FR2 automatic facial-part localization remains partial. Independent anatomical and segmentation validation, optional neural geometry academic approval, physical 125% and 150% Windows scaling, and owner acceptance remain open. The earlier-revision save-message ambiguity, historical focused-test stall and initial Phase 4E.1 Windows close responsiveness incident remain unresolved. The 456.54 ms cold-start heartbeat gap remains a Phase 5 investigation item with an undetermined cause. Previously documented transformation, mathematical, scientific and performance limits continue to apply.
