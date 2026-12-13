# Phase 4C · Live Try-On and Still Studio snapshot handoff

Phase 4C connects the existing classical lipstick and glasses pipeline to the
Live Try-On tab and adds source-frame capture into Still Studio. Camera access
is inactive on startup and on tab entry. The implementation was exercised with
injected sources and offscreen Qt on Windows. Physical camera and desktop
acceptance remain open.

## Original FR1 and FR13 evidence

The recovered English README at `cf56a48^:README.txt` says, “For a single
camera photo, set useCamera = true near the start of main.m.” In section 1
of `main.m`, the original camera branch calls `webcam`, obtains one frame
with `snapshot(cam)` and clears the camera. That frame enters the same
`im2double`, grayscale expansion, and working-image path as an opened file.
Phase 4C implements that camera-input capability as a transfer from the
most recent accepted Live Try-On preview into the existing Still Studio
source path. [Original FR1 source](../legacy/main.m#L3)

The README also says, “Live preview applies lipstick and glasses to the
largest detected face. It skips frames without a detected face.”
`liveTryOn.m` opens the webcam, resizes acquisitions to half size, calls
`detectFace(frame, [], true)`, applies lipstick at 0.8 and then glasses if
a face exists. Its loop displays the original frame when no face is
detected and reports reciprocal iteration time. The default demo duration
is 30 seconds and it clears the camera after the loop. The Phase 3A audit
found no separate throughput target. [Original FR13 source](../legacy/liveTryOn.m)
· [Batch 6 contracts and accepted offline evidence](phase3_batch6.md)

## Workspace and camera lifecycle

The existing tab order, shell and visual theme are retained. The Live
workspace displays a linked original/try-on pair, device index, 480/640
long-side choices, start/stop/restart, existing lipstick and glasses
controls, a frame status and counters, and **Capture to Still Studio**.
Both effects start disabled. Reset restores the card's first preset and
default parameters with its effect disabled. Configuration edits apply to
the current session and invalidate its older recipe's frames.

| State | Transition and controls |
| --- | --- |
| Inactive | The application starts here. Opening the tab prepares controls only. Device and size settings can be changed. |
| Starting | Explicit Start constructs one session and requests the selected index. No preview or snapshot is available until a current frame pair is accepted. |
| Running | One capture, analysis and render session owns the selected device and working size. Effect changes keep the same acquisition. |
| Stopping | Stop, leaving the tab, snapshot completion or closing clears the displayed pair and requests cancellation immediately. The application waits asynchronously for workers to exit. Device selection and another start are disabled. Explicit Restart queues one subsequent start after complete retirement. Leaving the tab or closing cancels that queued restart. |
| Failed | Opening, permission, read or worker errors and unexpected source termination clear the pair and show the error. A new explicit Start is available after all previous workers exit. |

OpenCV device selection uses an explicit numeric index. This workspace
does not enumerate devices by opening them. For an open failure it exposes
the backend error and prompts the operator to check the index, Windows
camera access and competing applications. No retries are triggered by
failure. The Start action sends the existing 640 × 480, nominal 30 FPS
device request. Those properties are advisory. The workspace separately
displays the requested settings, actual dimensions from returned frames
and actual processing dimensions. The processing maximum is 480 by default
and 640 is selectable while inactive. Existing aspect-preserving area
downsampling is used when necessary, without an adaptive resolution policy.

Capture construction, open, read and release belong to the single capture
thread. The GUI requests zero-wait cancellation and polls for retirement.
It never releases a handle while the capture worker is reading. A blocked
native driver is allowed to finish its own call, so launch of another
session can be delayed indefinitely by a driver that does not return.
The application close event remains deferred during that interval. The
worker is never forcibly terminated. Capture components and their timers
remain inert during ordinary Still Studio startup.

## Synchronized preview and bounded delivery

The Batch 6 backend still uses persistent Classical Haar geometry for the
largest face, a separate focused analysis worker, sparse optical flow and
the validated geometry reuse checks, refresh and current-frame fallback.
The accepted effect algorithms and temporal tolerances are unchanged. The
live renderer uses no ONNX. Glasses use the existing preset, opacity and
scale, with the existing default requirement for eligible eye anchors.

The backend keeps at most one pending input, one pending analysis request,
one analyzed keyframe, and one published result. A published result now
contains a read-only reference to its own unprocessed working RGB, the
processed RGB and support, acquired dimensions, sequence and generation,
configuration/raster epoch, and a selected-face revision. The renderer
validates the epoch and selected face before publishing. Qt polls one
atomic stats-and-result snapshot at a 16 ms interval and checks the
current session, frame/raster dimensions and revision tags before painting
both panes together. Capture and rendering emit no per-frame queued Qt
signals. Qt presents the latest pair and can skip intermediate publications
under event-loop pressure. A second pair cannot queue behind it for display.

On stop, source failure, device or size transition, recipe change, or
selected-face invalidation, the old accepted pair becomes unavailable.
An unavailable or invalid projected geometry uses the **same current
frame**, not a previous edited portrait. The GUI can show the latest valid
pair between polls. Snapshot eligibility performs a fresh check against
the mailbox, so a backend failure or an invalidated epoch can make capture
unavailable even before the next paint.

## Snapshot and privacy

Capture takes an immutable copy of the accepted pair's **unprocessed,
unmirrored working-resolution RGB**. It does not retain a corresponding
native-resolution frame. Both Live Try-On panes use the original orientation,
and Still Studio preserves that orientation. No disk round trip or lossy
intermediate is involved. The selected lipstick preset and strength and
glasses preset, opacity and scale carry over as editable parameters.
An effect stays editable even if the live preview used fallback at the
capture instant. The still worker runs its own normal source analysis and
rendering, so live and still effect coverage can differ.

If Still Studio has an active edit or a changed geometry choice, it asks
for replacement confirmation. Upon confirmation the application rechecks
the live context and the still revision. A changed context cancels the
transfer. A single handoff guard blocks duplicate prompts and duplicate
transfers. The new source gets a new ID, clears the prior comparison,
manual coordinates and metrics, and enters the usual render dispatcher.
The application requests camera stop and selects Still Studio as soon
as the handoff is queued. A prior blocked native read can retire in the
background **without publishing or resuming acquisition**. A still
export remains explicit and uses the normal PNG, JPEG or FR15 JSON workflow.
The source frame, preview history and telemetry are neither automatically
recorded nor transmitted.

## Synthetic evidence and reproduction

The demo uses deterministic affine transforms of the bundled portrait,
an empty-face fixture and explicit failure/blocked-read injection. It blocks
physical acquisition and makes no physical device queries. Both visual
scales cover the inactive state, active original, lipstick only, glasses
only, combined effects, configuration change, no-face fallback, fresh
geometry, failure, stopping and the captured image in Still Studio.

| Synthetic state | Normal scale | Compact 150% |
| --- | --- | --- |
| Inactive | [inactive-100.png](../results/phase4c/final-evidence/inactive-100.png) | [inactive-150.png](../results/phase4c/final-evidence/inactive-150.png) |
| Active, effects disabled | [active-original-100.png](../results/phase4c/final-evidence/active-original-100.png) | [active-original-150.png](../results/phase4c/final-evidence/active-original-150.png) |
| Lipstick only | [lipstick-100.png](../results/phase4c/final-evidence/lipstick-100.png) | [lipstick-150.png](../results/phase4c/final-evidence/lipstick-150.png) |
| Glasses only | [glasses-100.png](../results/phase4c/final-evidence/glasses-100.png) | [glasses-150.png](../results/phase4c/final-evidence/glasses-150.png) |
| Combined | [combined-100.png](../results/phase4c/final-evidence/combined-100.png) | [combined-150.png](../results/phase4c/final-evidence/combined-150.png) |
| Configuration change | [configuration-change-100.png](../results/phase4c/final-evidence/configuration-change-100.png) | [configuration-change-150.png](../results/phase4c/final-evidence/configuration-change-150.png) |
| No face | [no-face-fallback-100.png](../results/phase4c/final-evidence/no-face-fallback-100.png) | [no-face-fallback-150.png](../results/phase4c/final-evidence/no-face-fallback-150.png) |
| Geometry refresh | [geometry-refresh-100.png](../results/phase4c/final-evidence/geometry-refresh-100.png) | [geometry-refresh-150.png](../results/phase4c/final-evidence/geometry-refresh-150.png) |
| Capture failure | [failure-100.png](../results/phase4c/final-evidence/failure-100.png) | [failure-150.png](../results/phase4c/final-evidence/failure-150.png) |
| Stopping during held read | [stopping-100.png](../results/phase4c/final-evidence/stopping-100.png) | [stopping-150.png](../results/phase4c/final-evidence/stopping-150.png) |
| Still Studio snapshot | [snapshot-still-100.png](../results/phase4c/final-evidence/snapshot-still-100.png) | [snapshot-still-150.png](../results/phase4c/final-evidence/snapshot-still-150.png) |

The compact capture was inspected offscreen. It retains both image panes,
the selected input size, and editable intensity, opacity and scale.
The snapshot capture shows the source unchanged alongside the re-rendered,
editable result. The failure, no-face and stopping images document
different states using the same synthetic acquisition path. The run
manifests bind each screenshot to its sequence, revision and pipeline state.
[Normal-scale record](../results/phase4c/final-evidence/visual-100.json)
· [150% record](../results/phase4c/final-evidence/visual-150.json)

From the repository root, choose a new ignored output directory:

```powershell
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
.\.venv\Scripts\python.exe -B scripts/demo_live_workspace.py --mode visual --scale 1.0 --output-dir results/phase4c-repeat
.\.venv\Scripts\python.exe -B scripts/demo_live_workspace.py --mode visual --scale 1.5 --output-dir results/phase4c-repeat
.\.venv\Scripts\python.exe -B scripts/demo_live_workspace.py --mode performance --size 480 --output-dir results/phase4c-repeat
.\.venv\Scripts\python.exe -B scripts/demo_live_workspace.py --mode performance --size 640 --output-dir results/phase4c-repeat
```

## Measurement definitions

The paced comparison uses a nominal 30 Hz source and 450 acquisitions per
size with both effects enabled. It requests 640 × 480 and observes
800 × 750 H × W from the synthetic fixture. Processing dimensions are
480 × 450 and 640 × 600 H × W. A run starts at the explicit Start request
and ends with acceptance of the last sequence. Counts and rates share
that elapsed-wall-time denominator. Capture is a frame admitted after
read return and working-raster conversion. Analysis rate counts completed
attempts and refresh rate counts starts. Render rate includes finished
work later rejected by publication checks. Publication includes unmodified
fallbacks and is independent of Qt acceptance. Capture overwrites and
stale renders or analyses are separate counters. The reuse and fallback
fractions use published frames as denominator. The footer rates use elapsed
time since Start and update four times per second. A first frame can arrive
immediately, so a startup screenshot can show a short-interval rate above
the nominal source pace.

Latency samples are the Qt-accepted pairs. Processing spans tracking and
rendering and excludes capture conversion and asynchronous detection.
Read-return to publication starts before conversion and includes waiting
for the render worker. Publication to acceptance includes the next Qt poll
and update of the two presentation rasters. GUI acceptance means the
pair was handed to the view. Physical screen scanout and sensor latency
are outside these observations.

The timer heartbeat samples event-loop gaps using a 5 ms timer. Repeated
start/stop cycles use cooperative paced reads. Blocked-read measurements
use a deliberate test hold, recording the stop call separately from
retirement after release. Working set is reported as current and peak MiB,
including Python, Qt, fixture assets and backend allocations. Post-close
readings still include the running process. These short synthetic runs
cannot establish long-run memory or physical-driver behavior.

### Sustained and lifecycle results

Each final run used Python 3.11.9, one OpenCV thread, and one thread each
for OMP, OpenBLAS, MKL and NumExpr. Qt ran offscreen in a fresh process at
100% scale. Both runs sent 450 acquisitions from the paced portrait fixture.

| Endpoint | 480 × 450 | 640 × 600 |
| --- | ---: | ---: |
| Duration | 15.03 s | 15.07 s |
| Captured, count / per second | 450 / 29.94 | 450 / 29.86 |
| Analyses completed, count / per second | 45 / 2.99 | 45 / 2.99 |
| Renders completed, count / per second | 450 / 29.94 | 370 / 24.55 |
| Published, count / per second | 450 / 29.94 | 370 / 24.55 |
| GUI-accepted pairs, count / per second | 448 / 29.80 | 368 / 24.42 |
| Capture overwrites | 0 | 80 |
| Suppressed stale renders / stale analyses | 0 / 0 | 0 / 0 |
| GUI invalidations / rejected pairs | 1 / 0 | 1 / 0 |
| Published pairs skipped by GUI | 2 | 2 |
| Geometry refresh starts | 45 | 45 |
| Validated reuse, count / % published | 439 / 97.56% | 359 / 97.03% |
| Exact-frame fallback, count / % published | 11 / 2.44% | 11 / 2.97% |
| Peak pending capture / published slot / GUI delivery queue | 1 / 1 / 0 | 1 / 1 / 0 |

| Timing, median / P95 | 480 × 450 | 640 × 600 |
| --- | ---: | ---: |
| Tracking and render on accepted pairs | 18.81 / 24.17 ms (n=448) | 39.99 / 48.53 ms (n=368) |
| Read return to publication | 25.15 / 31.29 ms (n=448) | 64.23 / 81.18 ms (n=368) |
| Publication to GUI acceptance | 11.45 / 19.02 ms (n=448) | 16.27 / 23.71 ms (n=368) |
| Event-loop timer gaps | 5.00 / 7.65 ms (n=2,999) | 4.99 / 13.31 ms (n=2,629) |
| Maximum timer gap | 10.57 ms | 17.37 ms |
| Start to first pair over 10 cycles | 24.47 / 25.64 ms | 27.15 / 27.97 ms |
| Stop command over 10 cycles | 0.13 / 0.23 ms | 0.26 / 0.40 ms |
| Stop to retired over 10 cycles | 92.80 / 107.73 ms | 122.91 / 132.12 ms |
| Sustained run stop command / retirement | 0.76 / 13.81 ms | 0.29 / 6.94 ms |
| Snapshot request to accepted Still Studio render | 310.39 ms | 387.02 ms |
| Idle close to hidden, after snapshot retirement | 15.67 ms | 9.43 ms |

| Blocked/failure fixture, one observation per scale | Normal | Compact 150% |
| --- | ---: | ---: |
| Failure trigger to failed and retired | 25.97 ms | 22.09 ms |
| Explicit start after failure to first combined pair | 166.80 ms | 170.74 ms |
| Stop command during blocked read | 0.31 ms | 0.44 ms |
| Release gate to retired state | 30.69 ms | 25.89 ms |
| Snapshot request to accepted still while read remained blocked | 286.03 ms | 278.32 ms |

| Process working set / peak, MiB | 480 × 450 | 640 × 600 |
| --- | ---: | ---: |
| Baseline | 81.90 / 81.90 | 82.00 / 82.00 |
| Sustained run active | 321.07 / 342.90 | 332.27 / 379.09 |
| Before repeated cycles | 292.82 / 342.90 | 294.90 / 379.09 |
| After ten cycles | 295.50 / 342.90 | 297.90 / 379.09 |
| After window close | 298.22 / 342.90 | 299.88 / 379.09 |

At 480 × 450 the current synthetic run kept up with the paced source and
Qt accepted 448 of 450 publications. At 640 × 600 the capture slot replaced
80 inputs to keep work bounded. Batch 6 reported headless processing median /
P95 of 16.71 / 21.13 ms at 480 × 450 and 28.61 / 32.55 ms at 640 × 600.
Those endpoints span tracking through render, broadly comparable to the
processing rows. Batch 6 used a headless consumer, a different paced
motion sequence with scene cuts, and different run lengths. The current
latency percentiles also sample only GUI-accepted pairs. The differences
do not isolate Qt overhead or predict physical throughput.
[480 raw performance and lifecycle samples](../results/phase4c/final-evidence/performance-480.json)
· [640 raw performance and lifecycle samples](../results/phase4c/final-evidence/performance-640.json)

## Automated verification and regression replay

All executable code and tests below were fingerprinted before and after
the final suite runs. Physical access was blocked in every automated
test process and evidence run. Controlled-source tests cover startup,
no-probe device selection, start, stop, restart, capture and worker
failure, unexpected termination, a blocked read, retirement and close.
The pair tests verify the newest bounded delivery, current-frame fallback,
tracking loss and refresh, frame provenance and rejection across recipe
changes. Snapshot tests exercise the working dimensions and orientation,
an immutable copy, duplicate and stale requests during confirmation,
editable recipe transfer, Still Studio revision invalidation, PNG export,
and identity FR15 export on that new source.

An initial full run exposed a race in the new test fixture. Analysis could
complete and correctly retire a pending preview before the test observed
it. The final fixture independently gates the in-flight render and analysis,
so the test controls when that transition occurs and still requires the
old recipe's render to be rejected.

| Check | Result |
| --- | --- |
| Full pytest | **473 passed in 46.35 s**, including all 458 previously accepted tests. |
| Classical-only pytest | **465 passed, eight expected ONNX skips in 44.13 s**. The runner blocked ONNX Runtime imports. |
| Focused pytest | **125 passed in 32.23 s**, including all 110 previously accepted focused tests and 15 new Live Try-On cases. |
| Ruff and Git whitespace | Full lint and format checks passed for 101 Python files. Tracked and new paths passed Git whitespace checks. |
| Phase 1 and cached models | Both headless demos passed. High-frequency retention was 10.36% for Gaussian and 318.06% for high-boost. Both local model files passed integrity checks with downloads disabled. |
| Phase 2 | All 27 masks and 48 overlay digests matched. The separately replayed original CLI grid was pixel-exact and its structural JSON matched. |
| Phase 3 | All 18 lipstick records, 40 tint images, 77 warp images, 33 skin images and associated non-timing diagnostics matched. All 18 still PNGs, nine image-export checks and the JPEG fixture matched. All nine synthetic live scenarios and their 19 images matched. |
| Phase 4A and 4B.1–4B.2 | Accepted shell, concurrency and scientific workspace cases passed in the focused run. Nine geometry PNGs and both geometry and blank annotation JSONs matched. |
| Phase 4B.3 | All 29 advanced-aging PNGs and the numerical JSON matched. |
| Phase 4B.4 | All 52 FR15 PNGs and the full measurement JSON across 17 recipes matched. |

[Full test log](../results/phase4c/pytest-full.txt)
· [Classical-only log](../results/phase4c/pytest-classical.txt)
· [Focused log](../results/phase4c/pytest-focused.txt)
· [Replay summary](../results/phase4c/regression-summary.json)

### Proposed files and tested Git blobs

Work started at `05885ee60f86242908964c7b33449f5b800fdbb5` on
`feature/dsp-facial-studio-v2` with an empty index and clean working tree.
Local `main` remains `cf56a48d4370507d67778b1d12235f56e8a2f750`.
The 26 original project paths, dependency and ignore manifests, classical
detector, camera implementation, and transformation algorithms remain
unchanged. Replay outputs and screenshots live in ignored folders.
All proposed paths remain unstaged. The [final snapshot manifest](../results/phase4c/final-snapshot.json)
includes the separately hashed completed report and per-file diff counts.

| Status | Path | Tested Git blob SHA-1 | Purpose |
| --- | --- | --- | --- |
| Added | `scripts/demo_live_workspace.py` | `33dfd1e78adbf17f4ff1b1f7b0c088307842d1a0` | Offscreen visual and sustained synthetic measurements. |
| Modified | `src/dsp_facial_studio/app.py` | `8aa8b41bf079bd8b760e79f7947fb1e686e9f41f` | Tab, snapshot confirmation and close integration. |
| Modified | `src/dsp_facial_studio/live_session.py` | `7ea850e1d19b0dd2a4c2043d65283981fd0d00a5` | Pair and revision metadata, atomic polling and thread-start failure recovery. |
| Added | `src/dsp_facial_studio/live_workspace.py` | `a17ea1cf4b5db16e45c2d1966c55a7d5600249d4` | Live tab, lifecycle, bounded display delivery and snapshot selection. |
| Modified | `src/dsp_facial_studio/still_session.py` | `a4ad852c19f7a23e2cbdda57d4e2676c5b39c1fe` | In-memory source loading and export support for a source with no file path. |
| Modified | `src/dsp_facial_studio/studio_controls.py` | `ecb6b7a516e72c24eca73cfada5d2e1c62afe29c` | Restore editable lipstick and glasses settings on handoff. |
| Modified | `src/dsp_facial_studio/studio_theme.py` | `659927d52b90fac438ce04bf49cbc9355daa06d8` | Remove the superseded Live Try-On placeholder. |
| Modified | `src/dsp_facial_studio/studio_worker.py` | `eb3e54947352b9234e06d8160609dec97513eece` | Route captured RGB through the existing still worker. |
| Modified | `src/dsp_facial_studio/studio_workspace.py` | `1089611cc24472e999b51be956e008a505b93be1` | New source and revision handling, labels and local export defaults. |
| Added | `tests/test_live_workspace.py` | `6686317f6c9993ed9542515304cba2a60c6a1b71` | Deterministic synthetic lifecycle, synchronization and handoff tests. |
| Added | `docs/phase4c_live.md` | In the final manifest | This report, completed after validation. |

## Requirements traceability

| ID | Implemented and checked offline | Outstanding acceptance or implementation |
| --- | --- | --- |
| FR1 | File loading and explicit local camera-preview snapshot to a new Still Studio source, with editable live parameters | Physical camera handoff and Windows acceptance pending. |
| FR2 | Default Haar, manual fallback, and opt-in image-part localization | Partial. Automatic nose/mouth parity and independent localization accuracy remain open. |
| FR3 | Ten-point legacy formulas, order, conventions and provenance | Accepted offline. Physical and independent verification pending. |
| FR4 | Compact inverse maps and one RGB resampling when needed | Sampled checks do not establish global invertibility. |
| FR5 | Texture, tone, wrinkles, hair gray and age geometry | Accepted offline as illustrative effects. Independent and physical validation pending. |
| FR6 | Classical expression and shape cues | Pose, anchor accuracy and visibility constrain results. Missing content is outside the representation. |
| FR7 | Immutable sources, support invariants and structural diagnostics | Independent anatomical and segmentation validation pending. Metrics do not establish biometric identity. |
| FR8 | Lipstick, eyeshadow and blush in Still Studio. Lipstick also works in Live Try-On | Physical and independent appearance validation pending. Protection depends on masks. |
| FR9 | Classical hair masks and structural checks | Independent full-hair annotation comparisons pending. |
| FR10 | Fixed-luminance hair tint | Gamut and limited dark-hair lightening remain documented. |
| FR11 | Planar glasses in Still Studio and Live Try-On | Fit depends on eligible anchors, pose and visibility. Physical fit pending. |
| FR12 | Local product presets and workspace controls | Physical control verification pending. |
| FR13 | Explicit camera lifecycle, synchronized preview, bounded delivery, classical lipstick and glasses, with synthetic-source verification | Physical camera/device behavior, displayed FPS and mechanical driver recovery remain open. |
| FR14 | Linked source/result image comparison with existing Still Studio controls | Physical synchronized-comparison verification pending. |
| FR15 | Four original metrics, on-demand calculation and current-revision JSON export, including a captured source | Accepted offline. Physical Windows verification remains open and the MATLAB toolbox differences remain documented. |

Independent anatomical and segmentation validation, academic approval for
optional neural geometry and the existing limitations on local image
similarity, masks and geometric stability remain in scope for later
acceptance. The **456.54 ms cold-start heartbeat gap** remains a Phase 5
investigation item with an undetermined cause.

## Proposed Phase 4D scope

Integrate the accepted spectral, spatial, geometry and support diagnostics
into the existing scientific workspaces with an explicit source selection
and region policy. Compare a selected still render to its immutable source
using shared axes, stated units and revision-safe background requests.
Keep Phase 1 filtering and FR15 metrics intact, and link the laboratory
documentation to the original MATLAB DSP objectives. Physical camera
validation and academic approval remain separate acceptance items.
