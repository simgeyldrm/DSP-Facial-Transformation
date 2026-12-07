# Phase 4E.2B · Direct Qt named camera capture

Live Try-On can start a named device through Qt Multimedia or a manually entered OpenCV index. The adapter has offline engineering coverage. The Windows driver, real device binding, permissions, and physical release and reopening still require separate owner-approved validation. Every test and demonstration blocked physical camera discovery and acquisition.

## Device binding and lifecycle

The selector shows Qt descriptors with names, duplicate-name suffixes, stable opaque byte identities, a Refresh button, and an unavailable-device state. Device descriptions and row order are presentation data. The selector compares ID bytes by value because Qt can wrap Python `bytes` in a QVariant and a lookup on a different Python object can miss an equal ID. Selecting a row, refreshing, visiting the workspace, and starting the application use no capture API. Named Start looks up a fresh descriptor on the capture lane, requires exactly one non-null exact-byte match, and gives that descriptor to `QCamera`. The adapter checks the bound descriptor before starting and again on activation or a device-change signal. Monitor changes can fail the session if the ID disappears. An unavailable, ambiguous or substituted ID fails closed. Manual OpenCV index selection remains independent.

```text
Exact QCameraDevice → QCamera → QMediaCaptureSession → QVideoSink
    → one pending retained frame → CPU RGB8 conversion → fitted float32 RGB
Manual OpenCV index → existing pull source → BGR8 to fitted float32 RGB
Both paths → existing LiveSession latest frame slot → temporal analysis → DSP → paired GUI preview
```

`QtCameraSource` starts a dedicated Qt event-loop thread from the existing non-GUI capture worker. The main GUI application already exists. All multimedia QObjects, their connections and their timer are created, used and destroyed on that Qt lane. The owning capture worker waits for the lane to finish. No camera object moves between threads. An installed Qt 6.12.1 smoke case creates a genuine capture session and video sink, attaches the sink, delivers a real synthetic `QVideoFrame`, verifies affinity and destroys both on a `QThread`. Physical `QCamera` activation, Media Foundation/driver paths, and negotiated formats remain untested. This follows the documented Windows Qt Multimedia COM ownership model. [Qt Multimedia on Windows](https://doc.qt.io/qt-6/qtmultimedia-windows.html) · [QObject affinity](https://doc.qt.io/qtforpython-6/overviews/qtdoc-threads-qobject.html)

The GUI controls Inactive, Starting, Running, Stopping and Failed. Explicit Start captures the selected source identity, recipe, and preview limit. First accepted output enters Running. Manual Stop, workspace exit, snapshot handoff or application close invalidates the current revision and clears preview state before waiting for retirement. Capture failure invalidates that source and reports the failure. The Qt producer closes ingress, disconnects its sink callback, detaches the sink, stops the camera, waits for inactivity, detaches the camera, and processes deferred deletion on its owner thread. The session also waits for the analysis and rendering workers. A different selection requires an explicit Start after retirement. Explicit Restart can repeat the same selection after its previous owner retires. Native driver calls can still block; Qt inactivity and object destruction are software milestones that require physical release/reopen verification on Windows. No worker is forcibly terminated in production.

## Frames and backpressure

The Qt sink calls a **direct** Python ingress function. The callback timestamps entry with `perf_counter_ns()`, retains one ref-counted `QVideoFrame` value behind a lock, and replaces earlier pending frames without sending Qt events per frame. The owning lane's 5 ms timer drains the latest slot. A conversion can be in progress while one newer frame is pending. A retired lane rejects late callbacks. The adapter measures its own ingress high-water mark, overwrites and stale drops. Internal camera, driver and Qt plugin buffering is outside those counters. The existing session slot adds capture, render and revision fencing. The ordered `(workspace generation, frame sequence)` token distinguishes sessions, with a strictly increasing sequence within a generation. Qt arrival timestamps and OpenCV read-return timestamps are application clocks. Neither identifies the camera sensor exposure time. [QVideoSink](https://doc.qt.io/qt-6/qvideosink.html) · [QVideoFrame](https://doc.qt.io/qt-6/qvideoframe.html)

The adapter selects the closest advertised CPU-compatible format to 640 × 480 at 30 fps. When the device reports no list, the backend negotiates a default and runtime validation still applies. The source reports its actual negotiated properties when Qt marks it active. Acquired dimensions come from the raw frame. The independent working limit is still 480 or 640 pixels long edge, fitted using the existing preview policy. No GUI-thread DSP processing was added.

| Input | CPU policy and evidence |
| --- | --- |
| BGRA8888, premultiplied BGRA8888, BGRX8888, RGBA8888, RGBX8888 | Real Qt CPU mappings and Qt RGB888 conversion. Synthetic tests verify channel order, alpha removal, padded rows, unmapping and ownership after producer reuse. |
| NV12, NV21, YUV420P, YV12, YUYV, UYVY | Real Qt CPU mappings. Plane stride and lengths are checked before reading. BT.601 and BT.709 use separate matrices, with full or video range from the declared metadata. Undefined space and range use BT.601/video defaults. Real mappings tested for all six layouts. BT.709/full range was also checked on real synthetic NV12. |
| JPEG | The CPU path passes mapped JPEG data to Qt's image decoder and requires the declared dimensions. Physical JPEG delivery and the mapped compressed-buffer path have no direct fixture coverage. |
| Other layouts | Unsupported, invalid, inaccessible, HDR and GPU handles are rejected. No unsupported format is reinterpreted. A sustained absence of valid frames produces a clear capture error. |

Qt frames are mapped read-only and always unmapped after successful mapping, including on conversion failure. The working image owns its pixels. Surface scan direction, logical viewport, rotation and mirror are applied once, followed by frame-level rotation. The presentation-only selfie mirror is omitted consistently from the paired previews and stored snapshot. The normalized RGB working frame is contiguous and read-only. Phase 4E.2B adds no GPU processing. [Qt frame formats](https://doc.qt.io/qt-6/qvideoframeformat.html) · [Qt Windows wrapper policy](https://doc.qt.io/qt-6/qtmultimedia-windows.html)

The snapshot payload carries the accepted original working raster, the source identity, frame sequence, capture revision, and editable lipstick/glasses settings. Validation uses the current session generation and revisions before handing off. Still Studio creates a new Still source and resets its geometry using the existing workflow. Its PNG and current FR15 JSON exports retain their established schema. Nothing records or persists a camera frame automatically.

## FR1–FR15 acceptance matrix

| FR | Current offline evidence | Open acceptance |
| --- | --- | --- |
| FR1 | File loading and explicit named/manual preview handoff to a new Still source, with editable lipstick and glasses. | Physical source and snapshot acceptance. |
| FR2 | Default Classical Haar, manual fallback and opt-in image-part localization. | Partial automatic nose/mouth localization and independent analysis. |
| FR3 | Legacy ten-point formulas, order, conventions and provenance. | Independent anatomical verification. |
| FR4 | Compact inverse maps with at most one RGB resampling. | Global invertibility remains unproven. |
| FR5 | Multiscale tone/texture, procedural wrinkles, hair graying and age geometry. | Illustrative effects and independent/physical review. |
| FR6 | Classical expression and shape cues. | Availability, pose, and precision of anchors limit expression. |
| FR7 | Immutable original and effect support and diagnostics. | Independent mask and anatomical evaluation. |
| FR8 | Still makeup and Live lipstick through synthetic named/manual frames. | Physical appearance and independent mask protection. |
| FR9 | Hair mask generation and structural checks. | Independent hair-coverage annotation. |
| FR10 | Fixed-luminance hair tint. | Limited dark hair lightening and gamut limit. |
| FR11 | Planar glasses in Still and Live. | Physical fit, pose and anchor reliability. |
| FR12 | Local products and workspace controls, including named/manual source selection. | Owner and physical DPI acceptance. |
| FR13 | Exact named Qt source, manual OpenCV fallback, bounded frame ingress, synchronized previews and live effects in guarded synthetic runs. | Physical capture, driver lifecycle, actual compatibility and displayed FPS. |
| FR14 | Linked source/result comparison and synchronized original/try-on pairs. | Other physical Windows configurations and owner acceptance. |
| FR15 | Four original metrics with on-demand calculation and current-revision JSON for Still sources, including snapshot workflows. | Physical named-camera export acceptance and documented MATLAB differences. |

## Offline evidence and physical handover

The validation artifacts, exact file manifest, benchmark measurements and 100%/150% screenshot index are local under `results/phase4e2b/`. Physical testing requires separate device-specific consent and is outside this checkpoint. [Turkish owner checklist](../results/phase4e2b/operator-checklist-tr.md)

### Test execution history

- The first targeted launch found an incorrect Qt enum import and stopped during collection. The corrected test uses the installed rotation enum exposed by the frame format.
- The next run reached 15 passing CPU and ownership checks before the named selection test failed. Two focused runs narrowed the failure to `QComboBox.findData` comparing wrapped objects where equal opaque bytes originated in two different objects. The selector now uses byte-value equality. The test deliberately recreates equal ID objects on catalogue refresh.
- The next targeted run had 22 passes and one failure in a test assertion that used the wrong Still Studio control access path. After correcting it to the existing recipe contract, the first targeted suite passed all 50 cases.
- Additional guards verified CPU BT.709/full-range handling, the explicit hardware authorization check before discovery, and cross-thread replacement of 39 of 40 pending frames. Initial Ruff import and line-length findings were corrected before the final campaign. Ruff format and lint passed on the candidate.
- The first camera-targeted campaign passed **53** cases, and its full campaign passed **526** tests in each of three original-order runs, **518** classical-only plus eight expected skips, **150** prior focused tests, **40** prior targeted cases, and the repeated-window stress. [Camera-targeted](../results/phase4e2b/camera-targeted/pytest.txt) · [Full run 1](../results/phase4e2b/default-1/pytest.txt) · [Full run 2](../results/phase4e2b/default-2/pytest.txt) · [Full run 3](../results/phase4e2b/default-3/pytest.txt)
- The initial 100% screenshot process found a UI state discrepancy. Metadata refresh correctly blocked named Start in the action handler, but the button could stay enabled after the selected camera disappeared while idle. The selector now notifies the workspace when availability changes separately from source selection. The regression verifies removal disables Start and the same opaque ID returning restores it without activating capture. The final camera-targeted suite passed **54 cases**, including 27 adapter cases. [Initial screenshot log](../results/phase4e2b/visual-1.0.txt) · [Final camera-targeted log](../results/phase4e2b/final-camera-targeted/pytest.txt)
- The confirmed final snapshot passed **527 tests in each of three fresh default-order runs** in 69.82 s, 70.17 s and 69.76 s. Collection checks verified the previous 500 node IDs in their original sequence. No native access violation was observed. The classical-only run passed **519 tests** with eight expected ONNX skips in 67.65 s. [Final run 1](../results/phase4e2b/final-default-1/pytest.txt) · [Final run 2](../results/phase4e2b/final-default-2/pytest.txt) · [Final run 3](../results/phase4e2b/final-default-3/pytest.txt) · [Final classical-only](../results/phase4e2b/final-classical/pytest.txt)
- All **150** accepted focused cases passed in their original order. All **40** accepted targeted lifecycle cases passed. The standalone graphical stress completed **20** offscreen application-window lifecycle cycles. The existing stress test completed 120 cycles across the six final runs that included it. Existing `DeferredDelete` handling and test assertions were retained. [Focused](../results/phase4e2b/final-focused/pytest.txt) · [Accepted targeted](../results/phase4e2b/final-accepted-targeted/pytest.txt) · [Stress](../results/phase4e2b/final-stress/pytest.txt)
- All accepted numerical, image, export and synthetic live replays matched. They include both Phase 1 headless demos, both offline model checks, 27 mask and 48 overlay digests, color and geometry regressions, the still PNG/JPEG export set, FR15's 52 PNGs and JSON across 17 recipes, 22 Phase 4C lifecycle and applied-effect fields, the Phase 4D pair JSON and 13 arrays, and both prior selector manifests. [Replay manifest](../results/phase4e2b/regression-summary.json) · [Replay log](../results/phase4e2b/replay-log.txt)

### Checkpoint scope

The production changes are confined to the selector, the capture interface, the Qt CPU adapter, the common live session boundary and the Live/Still handoff. `scripts/demo_named_camera.py` and `scripts/named_camera_fixture.py` keep physical calls guarded during demonstrations. `tests/test_qt_camera.py` contains the new regression cases. No original project path, dependency or ignore manifest, face detector, accepted DSP algorithm, or teardown fixture was changed. The Git index remains empty. [Final Git blob manifest and per-file diff counts](../results/phase4e2b/final-snapshot.json)

Proposed commit message

```text
feat: enable named Qt camera capture with bounded live frame delivery
```

### Actual offscreen screenshots

The demonstrations use synthetic camera delivery of the existing bundled portrait. At 150% the narrow control column scrolls independently of the two previews. The different states below were saved at each scale. [100% manifest](../results/phase4e2b/visuals-final/named-screens-100.json) · [150% manifest](../results/phase4e2b/visuals-final/named-screens-150.json)

| State | 100% | 150% |
| --- | --- | --- |
| Manual selected, inactive | [PNG](../results/phase4e2b/visuals-final/01-inactive-manual-100.png) | [PNG](../results/phase4e2b/visuals-final/01-inactive-manual-150.png) |
| Named selected, inactive | [PNG](../results/phase4e2b/visuals-final/02-named-selected-100.png) | [PNG](../results/phase4e2b/visuals-final/02-named-selected-150.png) |
| Named source running | [PNG](../results/phase4e2b/visuals-final/03-named-synthetic-running-100.png) | [PNG](../results/phase4e2b/visuals-final/03-named-synthetic-running-150.png) |
| Lipstick and glasses | [PNG](../results/phase4e2b/visuals-final/04-lipstick-and-glasses-100.png) | [PNG](../results/phase4e2b/visuals-final/04-lipstick-and-glasses-150.png) |
| Stop awaiting retirement | [PNG](../results/phase4e2b/visuals-final/05-stopping-100.png) | [PNG](../results/phase4e2b/visuals-final/05-stopping-150.png) |
| Selected name unavailable | [PNG](../results/phase4e2b/visuals-final/06-unavailable-100.png) | [PNG](../results/phase4e2b/visuals-final/06-unavailable-150.png) |
| Switched to manual | [PNG](../results/phase4e2b/visuals-final/07-switched-to-manual-100.png) | [PNG](../results/phase4e2b/visuals-final/07-switched-to-manual-150.png) |
| Manual source running | [PNG](../results/phase4e2b/visuals-final/08-manual-synthetic-running-100.png) | [PNG](../results/phase4e2b/visuals-final/08-manual-synthetic-running-150.png) |
| Capture error | [PNG](../results/phase4e2b/visuals-final/09-qt-capture-error-100.png) | [PNG](../results/phase4e2b/visuals-final/09-qt-capture-error-150.png) |
| Still snapshot handoff | [PNG](../results/phase4e2b/visuals-final/10-snapshot-still-studio-100.png) | [PNG](../results/phase4e2b/visuals-final/10-snapshot-still-studio-150.png) |

### Synthetic performance

Each case ran in a fresh offscreen process for about six seconds with the same 750 × 800 bundled raster, lipstick and glasses settings, nominal 30 Hz input request, and one OpenCV compute thread. The raw frames fit to 450 × 480 or 600 × 640. The actual Qt fake-source timer delivered at about 21 Hz. The existing paced BGR fixture delivered at about 30 Hz, so this was a comparison of nominally matched configurations with different realized input rates. The figures describe synthetic application endpoints. They provide no physical camera throughput, display FPS, sensor-to-display latency, or isolated backend speed comparison.

| Route and limit | Input frames / Hz | Source publications / Hz | Rendered / published pairs | GUI accepted / Hz | Pending ingress cap reached | Ingress / session overwrites | Fallback rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qt 480 | 128 / 21.32 | 127 / 21.16 | 127 / 127 | 126 / 20.99 | 1 | 0 / 0 | 7 / 127 (5.5%) |
| Qt 640 | 127 / 21.16 | 127 / 21.16 | 126 / 126 | 125 / 20.83 | 1 | 0 / 0 | 8 / 126 (6.3%) |
| OpenCV 480 | 180 / 29.99 | 180 / 29.99 | 179 / 179 | 171 / 28.49 | No push slot | 0 / 0 | 9 / 179 (5.0%) |
| OpenCV 640 | 179 / 29.81 | 179 / 29.81 | 170 / 170 | 161 / 26.81 | No push slot | 0 / 8 | 10 / 170 (5.9%) |

Rendered and session-published rates were 21.16 Hz at Qt 480, 21.00 Hz at Qt 640, 29.82 Hz at OpenCV 480, and 28.31 Hz at OpenCV 640. No ingress, obsolete render, analysis, or GUI stale rejection was recorded during these four steady windows. Overload and late rejection are independently exercised by the guarded regression tests. One input in the Qt 480 run arrived by the observation boundary without yet reaching the source publication counter.

| Route and limit | Conversion median / P95 in ms (samples) | GUI heartbeat median / P95 / max in ms (samples) | First accepted frame / Stop call / confirmed retirement in ms | Peak working set |
| --- | ---: | ---: | ---: | ---: |
| Qt 480 | 1.15 / 1.46 (127) | 15.23 / 22.60 / 26.10 (384) | 72.29 / 0.39 / 45.86 | 326.3 MiB |
| Qt 640 | 1.18 / 1.55 (127) | 15.33 / 24.90 / 28.67 (384) | 89.97 / 0.50 / 11.62 | 352.8 MiB |
| OpenCV 480 | 5.55 / 7.15 (180) | 15.27 / 23.35 / 24.90 (383) | 17.28 / 0.95 / 23.51 | 327.5 MiB |
| OpenCV 640 | 7.27 / 8.93 (179) | 15.09 / 26.70 / 30.68 (384) | 42.32 / 0.80 / 36.27 | 365.0 MiB |

Qt conversion is CPU map-to-owned-RGB8 time. The OpenCV conversion sample includes BGR conversion, normalization and working resize. Qt normalization and working resize are excluded from its conversion column, and counted in its source publication path. The nominal heartbeat timer interval was 5 ms. The peak process working set includes the whole demo process. GUI-confirmed retirement measures from the Stop request through the Inactive state after all workers retire. Each case also completed five extra Start/Stop cycles. Their first-acceptance latencies ranged from 18.62 to 69.44 ms, and their retirement durations ranged from 76.69 to 122.94 ms. All samples, including the per-cycle Stop call duration, are retained in the four data files. [Qt 480](../results/phase4e2b/benchmarks/benchmark-qt-480.json) · [Qt 640](../results/phase4e2b/benchmarks/benchmark-qt-640.json) · [OpenCV 480](../results/phase4e2b/benchmarks/benchmark-opencv-480.json) · [OpenCV 640](../results/phase4e2b/benchmarks/benchmark-opencv-640.json)

The historical Phase 4D stall and native access violations, Phase 4E.1 close incident, 456.54 ms cold-start heartbeat gap, and indefinitely blocked OpenCV native-read limitation remain open. Their causes remain separate or unknown. Independent anatomical and segmentation validation, academic approval for optional neural geometry, untested physical Windows DPI configurations, owner acceptance, and physical camera acceptance remain pending.
