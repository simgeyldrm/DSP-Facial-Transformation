# Live stability and eyewear fitting

## Phase 4F.9 owner replay

Use the same local launch command below. Start manually. Label the time ranges of
front-facing motion, turns, blinks, low light, occlusion and intentional exits.
Test each style independently at 640. Include a still interval on each side
of a turn. Check the pupils, hinge and ear contact. No frames or landmark
positions are required in the trace. Stop before examining the log.

The current hybrid path requests exact analysis for every active recipe.
One extra landmark crop is allowed only after a presence rejection on a
strong current YuNet detection. The `analysis.crop_recovered` and
`analysis.crop_failed` counts record outcomes. Pose, mouth and pupil checks
remain separate. The inference deadline, recipe cancellation and face
revision fences still apply. The fallback Haar path keeps its reuse policy.

- `continuity.tracking` records a direct accepted eye observation.
- `continuity.uncertain` requires a fresh confident pose, eye and nose agreement,
  forward and reverse motion evidence after registration, and both orbital
  patches. Eyelid closure moves the correlation check to the brow. Uncertain
  samples cannot renew the 160 ms reference or carry a prior overlay.
- `continuity.reacquiring` awaits new ocular evidence. `continuity.lost`
  clears the reference. Missing analysis never authorizes an old result.
- A live asset placement veto now withholds the frame accessory. Re-entry
  requires an extra pixel of pupil clearance. A genuine OpenGL failure
  switches to the CPU backend for the session. Still Studio retains the
  previous placement fallback. Actual rendering counts are in `published`.

Compare visible and total publications per recipe in the labeled ranges.
Count transitions only between consecutive frames with the same requested
recipe. Report cold start, deadline misses, capture overwrites and accepted
GUI frames separately. Synthetic perspective and eyelid compression do not
reproduce a physical head turn or a real blink.

### Frame fitting and hair

Black uses the original, logo-free parametric design in `effects/acetate.py`.
It contains no imported geometry, branding, or texture and introduces no
third-party redistribution conditions. The old mesh remains in the package
for provenance. Gold retains the original mesh and its existing asset terms.
Pass a frozen `FrameDimensions` to `OpenGLEyewear` at construction for optional
Black calibration. Width, height, bridge, frame, spread, unfolded temple length,
vertex distance and pantoscopic tilt are nominal measurements in mm or degrees
before wearer-specific scaling. Fit limits prevent overlapping apertures.

Nasal landmarks 122 and 351 adjust the bridge against their projected span.
Temple landmarks 127 and 356 supply lateral fit. No pinna landmark is measured.
The nominal ear bend starts near canonical z = 7 cm. Single-view hair and
face contours cannot establish actual ear depth. Prefer individual temple
length and spread calibration over guessing ears from skin color. Profile
CAD views inspect the product only. Face pose acceptance is bounded to 43°
yaw, 32° pitch and 45° roll with additional reprojection and visibility gates.

Still hair uses local foreground and background estimates to refine uncertain
edges. The scalp and skin guards remain downstream. Faint isolated curls can
remain uncolored where both segmenters favor background. The marked regions
are proxy samples and are unsuitable for anatomical accuracy claims.

## Historical Phase 4F.8 changes

The hybrid GUI now requests a frame-matched analysis for active glasses, including combinations with lipstick. The persistent analysis worker and single latest capture slot remain. The render worker waits at most 75 ms for that frame, interruptible by shutdown or revision changes. Busy and overdue results yield the unmodified current image. The active Haar fallback and lipstick-only path retain the earlier reuse policy. A pose alone cannot authorize an overlay. Both eye patches still need contrast, sharpness and valid bounds. For current-frame PnP only, the Laplacian check normalizes low contrast by at most 2×. Reuse thresholds are unchanged.

Use the diagnostic command below. Divide each recipe's published visible count by the corresponding published total. Include pending and loss frames for whole-session availability. Separately note the first successful render and the times of normal visible-face movement. Placement rejection can lead to a successful procedural draw. Count that as visible, and report the different geometry separately. Failure codes now include worker and exception type. An old failure category alone cannot establish its cause.

For matched synthetic Gold runs, use `scripts/replay_live_stability.py --compute cuda --gold-only` with the GPU Python below, adding `--direct` for same-frame observations. The delayed variant simulates one 55 ms slot and uses the installed renderer. Historical 4F.7 comparison data used the verified earlier renderer and tracker. The direct replay measures serial analysis and drawing without camera pacing, GUI scheduling or the live deadline. Check those separately with the threaded workspace. The contrast fixture modulates the existing moving portrait around an offset. Heavy blur and blank scenes require bitwise identity.

The shader now uploads signed fractional arch offsets with glUniform1f. Asset fitting seats Gold closer to the nose and reverses the misplaced acetate pad assembly. The existing opaque-pupil check still applies to both styles. Dark side lighting can mimic hair in the live temple cue. Physical ear contact and owner-session availability remain unverified. The hybrid scalp guard fades inside the search bounds, with strand-scale feathering. Source-only spot measures remain proxies.

## Owner diagnostic session

Run from the repository root in PowerShell.

```powershell
$env:PYTHONPATH = 'src'
.\results\phase4f4\gpu\Scripts\python.exe -m dsp_facial_studio.app --hybrid-quality --compute cuda --eyewear opengl --live-diagnostics
```

In Live Try-On, choose the working size and camera, enable glasses, then press Start camera. Pause frontally, slowly turn each way, return to center and repeat with lipstick. Hover over the processing label to see the active OpenGL device and any fallback reasons. Note when either the entire view or only the eyewear disappears. Stop promptly afterward. Repeat for the other style or size in a separate session.

Stop saves session totals and the latest 4,096 timestamped events to `results/live/session-*.json`. No images, landmark coordinates, camera identifiers or raw exception messages are saved by this trace. Capture sequence links analysis, publication, GUI acceptance and Qt paint. Paint may repeat or skip accepted pairs. It does not measure monitor refresh. Compare these signals.

- `analysis.yunet_missing`, `landmark_presence`, `pose_reprojection`, `pose_angle`, `haar_fallback` and `compute_fallback` describe fresh inference.
- `published.flow`, `registration`, `parallax`, `eye_registration` and `eye_reacquire` describe loss or regional suspension. On whole-face loss the current original is published unchanged.
- `gl_pupil` and `gl_bounds` indicate placement rejection. `gl_failure` indicates a backend problem. A procedural CPU retry may still succeed. The two meshes look different.
- `rejected` distinguishes stale analyses, stale renders and GUI mismatches. `paint.source_only` shows both panes using the last displayed source until a new pair arrives. Old geometry and snapshot eligibility are revoked. `paint.blank` means no source, including lifecycle clears. Compare with `view.resize` and effect transitions.

## Historical offline scope

Run `python scripts/replay_live_stability.py` using the CPU environment and the same PYTHONPATH. It uses OpenGL, CPU perception, 30 Hz simulated capture and a 55 ms analysis slot. The fast clip repeats every second motion sample twice as a sequence. Transitions include initial acquisition. Render timing covers the combined recipe on glasses-visible frames. Anchor errors compare transported eye centers with known synthetic image motion.

Registered exposure and rotation compensate patch motion before parallax testing. The original rejection limits and post-loss inference fences remain. Shortening the adaptive interval and delaying every recovery by one good frame gave inconsistent benefits in offline probes. Exaggerated perspective warps can still lose track.

The two asset arms are fitted to the canonical temple width adjusted from landmarks 127 and 356. Lens spacing, bridge correction and rear hair attenuation are retained. Two orbital depth triangles prevent far-arm leakage. Ear position is approximate. Extreme yaw can still trigger pupil rejection. Physical fit, owner-reported fallback and camera stability require a physical retest.
