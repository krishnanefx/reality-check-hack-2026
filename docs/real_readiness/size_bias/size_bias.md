# Real-frame size bias — calibration follow-up

**Independent cross-check: I do not reproduce right 1.108 / left 0.963.** At the visible fixture landmarks I measure **right 1.0252 / left 1.0279** (mean across four starts). At episode 000, the fixture is **+8.22 px right and +8.04 px down** in the right view; **−5.28 px left and +2.56 px down** in the left view. These numbers are for an image-space scale plus translation of the nominal fixture projection, not a whole-image lens calibration. See the per-camera residuals below.

**Scope:** This cross-check uses the pinned original policy (`5ababfa`). The geometry-only harness experiment further down completed **before the validation request changed**. It is not a validation of Stanley's commit or of rescaling detector inputs. The fix-validation replay and sim digest comparison are separate, pending.

## Size ratios

Ratio = predicted **M number** divided by the M number of the observed demo terminal seat, not a physical measurement of diameter, bolt length, or fit. For instance, M30→M36 is 1.20 and M24→M30 is 1.25; using bolt shaft length instead would give 100/70 for the latter, not a common multiplier either.

Of the **81 matched targets**, **32** have a same-kind terminal-seat reference: 23 flagged, nine exact. There are 29 more same-kind comparisons against the earlier, lower-confidence silhouette estimate, a wrong-kind match (081), and 19 matched targets without a reference size. The latter 20 have no meaningful ratio; a tray is not a size reference. The two label/outcome conflicts (029 and 044) are included in the 23 because the frame-based criterion follows the visible terminal seat, not the task label. Removing them gives 21 flags, still unchanged after calibration.

| Demo-seat nominal class | Fused ratio mean ± population SD (n) | Raw left ratio (n) | Raw right ratio (n) |
|---|---:|---:|---:|
| M24×70 bolt | 1.2500 ± 0.0000 (8) | 1.2500 ± 0.0000 (1) | 1.2500 ± 0.0000 (8) |
| M30×100 bolt | 1.0000 ± 0.0000 (5) | — (0) | 1.0000 ± 0.0000 (5) |
| M30 nut | 1.1579 ± 0.0815 (19) | 1.2000 ± 0.0000 (12) | 1.1474 ± 0.0881 (19) |

Raw columns use the class winning at the matched detector peak for that camera. They include only views supporting the original matched estimate, so the samples are paired where both views contribute but are neither complete single-camera recall measurements nor equally sized. For M30 nuts, the fused detector says M36 in **15/19** and M30 in **4/19**; the right raw detector says M36 in **14/19**, and the left in **12/12** of the supported peaks. The 23 flagged ratios are thus **15 × 1.20 and 8 × 1.25**, not one scale factor; the nine correct seat ratios are 1.00. Even the class with an invariant wrong ratio here (M24 bolts, n=8) shows a categorical substitution, not a continuous size measurement.

For the 29 silhouette comparisons, the fused results were M16 bolt **1.875** (n=1), M24 bolt **1.25** (n=1), M30 bolt **0.9857 ± 0.0515** (n=14), M36 nut **1.0** (n=2), and M33 washer **1.0** (n=11). The companion [evidence JSON](size_bias_evidence.json) has the per-episode ratios (including nulls), per-size/per-camera breakdowns, anchor pixels, and full-precision correction parameters.

## Camera geometry

I checked the organizer camera numbers against the pinned policy's baked-in `SIDE_NOMINAL` and `SIDE_FOVY`. These use 54.9° vertical FOV (346.5148 px focal length at 640×360), centered principal point, and the cell side-camera extrinsics with the policy's 187 mm base-to-world Z offset. The planner weights' `cell.json` has the fixture/base pose but no camera calibration. I projected the nominal fixture at (0.594 m, 0.009 m, −90°). The previous report said 11 right-view anchors; its saved dictionary actually contains **12** (six structural points and six seat centers), and I used all 12. In three additional right frames I checked the six structural points. In the left view I marked eight visible structural points in each frame; many of the original right-view points are occluded or too foreshortened to mark reliably there.

The apparent scale is an isotropic least-squares slope on centered 2-D corresponding points, with no image rotation fitted. The signed offsets are the observed fixture-anchor centroid minus the nominal projected centroid (u right, v down). This effective image scale is **not** a measurement of focal length alone. RMS is Euclidean reprojection error in pixels.

| Camera | Episode | Anchors | Real / nominal scale | Centroid Δu, Δv (px) | Nominal RMS | After 2-D scale + shift | Pinned estimator camera RMS | Tracked pose+FOV fit, held-out frame RMS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Left | 000 | 8 | 1.0293 | −5.28, +2.56 | 6.75 | 1.89 | 1.61 | 1.30 |
| Left | 033 | 8 | 1.0284 | −5.28, +2.69 | 6.76 | 1.86 | 1.41 | 1.36 |
| Left | 054 | 8 | 1.0276 | −13.97, +2.56 | 14.71 | 2.85 | 1.45 | 1.50 |
| Left | 089 | 8 | 1.0263 | −15.65, +2.50 | 16.27 | 2.70 | 1.86 | 1.43 |
| Right | 000 | 12 | 1.0243 | +8.22, +8.04 | 11.65 | 1.38 | 1.90 | 1.46 |
| Right | 033 | 6 | 1.0227 | +8.19, +7.55 | 11.28 | 0.91 | 1.66 | 0.71 |
| Right | 054 | 6 | 1.0269 | +6.19, +8.78 | 10.94 | 1.02 | 1.80 | 0.78 |
| Right | 089 | 6 | 1.0269 | +6.19, +8.78 | 10.94 | 1.02 | 2.87 | 0.78 |

Across the four samples, mean scale ± population SD was **1.0279 ± 0.0011 left / 1.0252 ± 0.0018 right**. The left image has a clear horizontal shift between sampled stretches; the right horizontal offset is smaller in later frames. This identifies a mismatch between the nominal projection and the real fixture image, not uniquely a camera focal/pose error: slight fixture placement or geometry differences can contribute. The locked fixture and hand-picked landmarks cannot independently identify focal length. With template alignment, holding FOV at 54.9° and fitting pose alone had pooled RMS **1.21 px left / 0.99 px right**; freeing FOV improved those to only **1.17 / 0.97 px**. These small differences do not establish a distinct focal-length error.

**Direct comparison with Stanley's factors:** Forcing right **1.108** on the same manual correspondences, and still giving it the best translation, increases RMS from **0.91–1.38 px** to **4.59–5.77 px**. Forcing left **0.963** increases RMS from **1.86–2.85 px** to **6.41–6.70 px**. Even the alternative free-focal pinhole fit gives focal ratios of **1.0415 right / 1.0239 left**, rather than 1.108/0.963. Thus those factors do not best explain this fixture footprint under my models. I did not have Stanley's exact anchors, fit definition or distortion model to compare directly. A scale inferred after fitting different extrinsics or over another image region need not equal this image-space fixture slope. These anchors do not rule out radial distortion or a larger local zoom error where the parts lie away from the fixture.

### Do the real data support the positive-y claim?

The location skew is real in this audit: **74/90** hand-marked target centers back-project to **y > 0** in the robot world frame. Median y is **+0.091 m** across all starts, **+0.087 m** in the 81 matched targets and **+0.134 m** in the 47 tray starts (40/47 positive). The tray-only median is close to +0.14 m; the full dataset median is not. These coordinates come from a right-image back-projection using an assumed part-center height, not from measured 3-D part poses.

The real frames do **not** show size-down as the dominant error at y > 0: among **25** positive-y matched targets with a comparable terminal seat, **17** were sized up, **8** matched and **0** were sized down. Including the lower-confidence silhouettes gives **19 up / 27 exact / 1 down** across 47 positive-y comparisons. This says nothing conclusive about the reported **sim** size-down behavior or about the support of the training spawn distribution: the audit did not load the training manifests or rerun matched simulated y sweeps.

## Earlier calibration-only replay (not the submitted fix)

Fitted the four manually reviewed frames per camera after aligning them to episode 000. During replay, registered each JPEG's fixture patch against the episode-000 blue-chroma template. The left tracked shifts were (0,0) for 79 starts; the other 11 shifted by −1 to −10 px horizontally. On the right, 82 starts tracked at (0,0), seven at (−2,+1), and one at (−1,0). For each offset, re-solved a pinhole pose against the reference-anchor projections translated by that offset. The fit uses fixture points only; no part/seat label feeds the correction. The holdout column omits one manual frame's marks from the calibration fit but still tracks its fixture image against the episode-000 template; it is not an independent live camera trial.

The replay monkeypatches the estimator camera initializer and fixed-fixture camera solver in real mode, before ray back-projection and association. It does not resize input images, change the detector, relabel classes, or introduce ghost thresholds. It runs the same 90 schema-v3 starts and ideal-tracking first-plan dry run and matches the same marked visible targets as the initial audit. The 0.80 correlation-gated variants let the native right-camera solve run on five frames; the 0.70 sensitivity run uses both corrected cameras on all 90 frames.

### Correction values

Relative to the code's cell camera pose, in the episode-000 template coordinates. Apply position delta in world axes and right-multiply camera-to-world rotation by `Rotation.from_rotvec(radians(local_rotvec))`. The 3-D pose delta is in mm and the axis-angle vector components are in degrees (not Euler angles).

| Camera / fit | World Δx, Δy, Δz (mm) | Local rotation vector (°) | Vertical FOV (°) | Focal (px) |
|---|---|---|---:|---:|
| Left, fixed FOV | −18.523485, +5.177446, +0.384466 | −0.101121, +0.711827, −0.628249 | 54.900000 | 346.514751 |
| Right, fixed FOV | −15.048978, +9.062323, −3.186499 | +0.537955, +1.554471, +0.374596 | 54.900000 | 346.514751 |
| Left, fitted FOV | −9.443501, +10.499141, +5.176331 | −0.494217, +0.605624, −0.565676 | 53.802110 | 354.783193 |
| Right, fitted FOV | +5.792632, +2.121376, +16.833877 | +0.529461, +1.636640, +0.371503 | 53.015552 | 360.901482 |

The helper `~/out/size_bias_tools.py measure` emits the full-precision camera matrices, per-frame template offsets and manual/nominal/fitted pixels. `replay` records the full per-episode applied parameters. The fit is a diagnostic tied to the pinned fixture and this dataset, not a proposed deployment calibration.

### Before/after results (90 starts in each column)

| Metric | Pinned baseline | Tracked pose, fixed FOV | Tracked pose and FOV, guarded | Tracked pose and FOV, both views on all starts |
|---|---:|---:|---:|---:|
| Size flags, terminal seat | 23 | 23 | 23 | 23 |
| Size flags, approximate silhouette | 3 | 3 | 3 | 3 |
| Missing / wrong-kind target | 9 / 1 | 9 / 1 | 9 / 1 | 9 / 1 |
| Starts with unmatched estimates | 24 | 23 | 23 | 23 |
| Unmatched estimates (left-only / right-only) | 27 (22 / 5) | 26 (21 / 5) | 26 (21 / 5) | 26 (21 / 5) |
| Parsed goal mismatches: visible seat / target | 21 / 4 | 21 / 4 | 21 / 4 | 21 / 4 |
| Dry run: no goals / complete / needs images / dead end | 52 / 31 / 6 / 1 | 52 / 31 / 6 / 1 | 52 / 31 / 6 / 1 | 52 / 31 / 6 / 1 |

- **The one removed extra was a duplicate, not a detector peak that vanished.** Episode 027 originally emitted two M33 washers, one from each side. With calibration they associate into one two-view estimate. This is a useful geometric win, but it does not suppress isolated ghost detections. “Unmatched” uses the same visual audit proxy as before, not an exhaustive clutter inventory.
- **No goals or plan-status outcomes changed episode by episode.** In the all-tracked run, 22 starts had a different number of dry-run steps, but 089 still chose the left-only M30 extra and failed with `no reachable way to put the part down tilted` (115 steps before, 109 after). No real hardware, contact, or runtime retry was tested.
- **Why the size bias survived:** `_infer` produces the part-class heatmaps from image pixels; `_decode` samples the class scores at each peak; `_part_from_cluster` chooses the size ID from the scores, not from metric head–tip length. Camera parameters change back-projection, cross-view association and fusion, but not the raw per-view winning classes. The replay verified identical raw peak pixels and winning IDs across all three corrections. This rules out runtime projection calibration alone as a remedy here. It does **not** rule out camera appearance/scale during training or testing, or a new geometry-based size estimator that explicitly uses calibrated measurements.

**Next step for Stanley:** Keep improving fixture registration for localization and duplicate association, but evaluate size classification and ghost rejection as separate changes. Check known M24/M30 bolts and M30/M36 nuts in both views and under occlusion, and test whether an explicit metric-size cue is reliable on those parts before overriding class IDs. Include episodes 027 and 089 to separate duplicate association from rejection of an isolated false peak.

No policy code or weights changed, no pack files were exported, and nothing was pushed.
