# Phase 4F.3 motion-robust tracking

Hybrid Live Try-On uses the new tracker through `--hybrid-quality`. Classical and manual geometry retain the previous transport rules and renderer selection. The existing capture, analysis and rendering owners still share one latest-frame slot and one pending inference slot. A tracking loss fences older analysis sequences and invalidates the previous preview pair. The application displays current pixels during whole-face rejection. Individual effects can also be withheld when their local evidence fails.

## Tracking and safety

The scene-cut candidate requires a consecutive-frame structural mismatch across most of the thumbnail. A valid face-region registration can override the candidate under strong lighting or background changes. Before forward/backward LK, a bounded gain and offset align intensity quantiles in the central face. The existing minimum track count, inlier fraction, spread, displacement, rotation, and scale limits still apply. Registered upper-face, eye and mouth windows then check normalized correlation and edge energy. A keyframe must also show sufficient local detail. The mouth check runs separately so a new expression can suspend lipstick while the eyes remain valid.

Yaw and pitch come from fresh ONNX landmarks fitted by the existing pose estimator. Forward/backward tracks at the nose and eye landmarks flag parallax when a 2D similarity no longer represents the pose. Glasses are withheld during that cue and re-enabled on a suitable fresh analysis. Landmark refresh can come sooner during motion, marginal tracking or effect-local loss, subject to a minimum 75 ms interval under the default policy and the existing one-slot bound.

The timestamped One Euro filter operates on absolute eye center, log scale and roll in pixel-equivalent units. A separate filter stabilizes yaw and pitch. Velocity-dependent limits relax filtering on deliberate motion and cap how far the overlay moves from the current observations. Filter history resets on loss or a stream, face, recipe or clock discontinuity. Lipstick is warped directly from its original keyframe planes using the same bounded screen correction as the glasses. The current frame remains the sole RGB source.

## Offline comparison

```powershell
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe -B scripts/replay_motion_tracking.py
```

The replay uses identical portrait-derived sequences at 30 Hz, the same effect recipe, and a single simulated 55 ms inference slot for all three variants. Actual ONNX detection, pose and segmentation times are recorded separately. The report contains per-frame results, a shared set of observed motion frames for tracking error and lag, and IoU against transported reference masks. Stationary jitter is the P95 pixel displacement around the per-eye median after warmup. Lag is fitted to the known horizontal trajectory. Recovery starts when the original portrait returns after the scene cut. CPU timings exclude capture, display, and the separate analysis worker.

The replay exercised stationary noise, known in-plane motion, dimming, mouth occlusion, strong blur, scene cuts and recovery. Perspective and expression warps are proxies for changing viewpoints and face shape. They exercise rejection and refresh behavior. Real out-of-plane motion, natural occlusions and physical-camera performance remain open.

The 65 focused tracker, session and glasses tests completed with exit code zero. The Qt workspace group reported 15 passes, then stalled during process exit. A bounded three-test snapshot and pair-synchronization rerun also reported all passes without a clean exit. The existing intermittent teardown issue remains open.

## Final filter refinement

The screen-space One Euro correction now tapers from 10 to 24 pixel-equivalent units per second and retains 4% of the stationary correction cap at high speed. The prior tune tapered over 10 to 40 and retained 12%. The stationary settings and the yaw and pitch filter keep their accepted parameters.

Replay the prior tune, unfiltered transport and the refinement on the same portrait-derived sequence using the preserved, hash-checked prior source stored in ignored results.

```powershell
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe -B scripts/replay_motion_tracking.py --prior-filter results/phase4f3-refinement/prior_live_tracking.py --output results/phase4f3-refinement
```

Across the 34 shared active motion frames, P95 anchor error was 1.247 px with the prior tune, 1.010 px without the filter and 1.035 px with the refinement. Stationary P95 was 0.075, 0.139 and 0.075 px, respectively. Horizontal lag was 3, 1 and 2 ms. All three modes accepted 92 of 125 frames across the full replay, including 34 of 36 motion frames. Post-cut recovery was 66.7 ms under the same simulated 55 ms inference delay. Each mode produced zero overlays on labeled hard-loss frames and kept all 33 fallback frames pixel-exact. The refined outer-lip and inner-mouth median IoUs were 0.959 and 0.410.

Two bounded offscreen Qt diagnostics each reported 15 passes and terminated with exit code zero. Their Python thread stacks were captured at shutdown, with only the main Python thread observed. The intermittent stall did not recur and has no confirmed lifecycle cause.
