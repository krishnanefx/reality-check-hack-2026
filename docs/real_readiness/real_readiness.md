# Real-camera readiness — pinned scripted policy

**The real/sim switch worked; part perception is not ready to sign off.** The unchanged policy selected real mode on **90/90** starts and returned the intended nominal fixture pose every time. The substantial risks are missing parts, size errors that send parts to the wrong seat, and a same-kind extra detection that can win goal selection. These risks persist independently of the dataset's generic tray wording. This is an offline replay, not a physical success or safety certification.

## Inputs and method

- Policy: `stanley/sim-data` at `5ababfa5db7bc4b946dbebe034a4a3941dfd1036`; weights: `Stanleyhoo1/rc-scripted@28fbe259bb589330e05ca352ca8bdc75017e2c46`. Dataset: `w3joe/reality-check-dataset@v3.0`, resolved to `39a058fa0a71ab0ae60dbdc14a83bab9e4964551`. The converted revision contains **90** episodes and 22,410 frames; its release notes explain that the original first three were removed. Episode numbers below are the converted dataset indices.
- Used the pack's `docs/api.md` and policy-image encoder to check the schema, not as replay data. For each view, decoded the LeRobot MP4 at the episode's video offset plus the sample timestamp; verified frame/episode/timestamp alignment to 20 Hz. Encoded 640×360 RGB as base64 JPEG (Pillow, q90, 4:4:4, non-progressive, non-optimized). These are API-format replicas from already-compressed dataset video, not original live capture bytes. LeRobot camera streams are not guaranteed hardware-synchronized.
- Built the schema-v3 request with episode/step/task IDs, the actual dataset sentence, three current views and three end-frame stand-ins for the organizer goal images. The policy ignores `goal`. Used LeRobot joint positions, velocities, and gripper opening as recorded, preserving its J6 convention; recomputed base-frame palm position and wxyz quaternion by FK, not the old raw pose. The policy uses joints/images, not that palm field, for scene initialization.
- Called `RCScriptedPolicy._start`, the episode-start call from `act`: it uses the real base64/Pillow decoder, estimator, planner-world wiring and actual parser. Ran a CPU dry run of the first planner pass using the same expert and safety delta guard, assuming the measured joints instantly reach the command target and the grip can hold a piece. No contact, real servo lag, protective-stop enforcement, or retry/recovery loop was simulated. A request for new post-action images stops that replay; feeding old frames there would not test the policy correctly.
- Independently reviewed the right-side target and end-frame seat, cross-checking side views for notable examples. Matched detections to the marked right-image target center within 24 px (projecting left-only detections when needed). Approximate XY uses an independent right-camera fit to 11 manual fixture anchors at nominal pose (1.23 px anchor reprojection RMS), then back-projection to an assumed part-center height. It is not measured robot-frame truth. Sizes use visible terminal seat where possible (not a caliper measurement); else a size is reported only when the approximate silhouette test separates it from alternatives. Missing and extra flags are relative to the visible demo target, not an exhaustive object inventory. End-frame pose/seat evidence is inconclusive when occluded or ambiguous.

Full [90-episode comparison CSV](real_episode_comparison.csv) includes confidences, every part ID/size/state/position, annotations and dry-run status. [Raw 97-sample JSONL](real_step_audit.jsonl) also has part rotations, per-view support, class scores, joint state and camera estimates. Replay scripts and source frame cache are local under `~/real-readiness/work/`.

## Classifier and fixture

| Measure | Step 0 (90) | Mid-episode (7) |
|---|---:|---:|
| Real mode | 90 | 7 (latched); all 7 also pass independently |
| Minimum left/right scores | 0.991833 / 1.000000 | 0.999911 / 1.000000 |
| Minimum wrist score (all frames; not necessarily counted) | 1.000000 | 0.999574 |
| Fixture output vs nominal | 0.0 mm / 0.0° in all 90 | 0.0 mm / 0.0° in all 7 |

The vote requires two scores strictly above 0.99. Wrist is eligible only within 0.05 rad of HOME on every joint: 77 starts and none of the seven mid-frames. Both side cameras passed on every sampled frame; displayed scores of 1.0 reflect float32 saturation, not a calibrated guarantee. The closest decision was episode 067's left view (0.991833). The pinned estimator and planner assets agree on **(0.594 m, 0.009 m, −90°)**. In real mode the estimator holds that fixed and corrects the side cameras, not the fixture. Its fixture confidence field is a constant 0.5; the zero errors above are by design, not independent verification of where the physical fixture was.

## Step-0 failures and frame evidence

Counts overlap. Links show a representative q90 camera frame; the matching wrist/left/right triplets are in [frames/](frames/).

| Observation | Episodes | Example |
|---|---:|---|
| Visible target missing | **9/90** (8 empty scenes; one only an extra) | [003 bolt](frames/missing-bolt-003-0000-right.jpg), [035 nut](frames/missing-nut-035-0000-right.jpg) |
| Visible target at matched location, wrong kind | **1/90** | [081 hex nut](frames/wrong-kind-081-0000-right.jpg) → `washer_m33` (0.382) |
| Size disagrees with visible terminal-seat proxy | **23/36** with a visible fixture seat | [030 start](frames/wrong-size-nut-start-030-0000-right.jpg), [end](frames/wrong-size-nut-end-030-0270-right.jpg): `nut_m36` vs M30 seat. [045 start](frames/wrong-size-bolt-start-045-0000-right.jpg), [end](frames/wrong-size-bolt-end-045-0262-right.jpg): `bolt_m30x100` vs M24 bore. In total: 15 M30→M36 nut flags, 8 M24→M30 bolt flags. |
| Size disagrees with approximate silhouette | **3/31** silhouette-size references | [001](frames/wrong-size-silhouette-001-0000-right.jpg): smaller-looking bolt → `bolt_m30x100`. Lower-confidence reference than a seat. Size unestablished on another 23 starts. |
| Wrong state label / rotation inconsistent with visible state | **8 / 9** | [006](frames/wrong-pose-006-0000-right.jpg): lying bolt called leaning with near-vertical fitted axis. [017](frames/rotation-disagreement-017-0000-right.jpg): called lying, but fitted axis also near vertical. The planner receives the rotation, not just the label. |
| Approximate XY error >20 mm | **17/81** matched targets; median 9.1 mm, p90 25.7 mm | [088](frames/xy-offset-088-0000-right.jpg): largest estimate, ≈58 mm. The assumed height and camera fit affect this number. |
| Unmatched extra estimate / possible hallucination | **24/90** (27 extras; 22 left-only) | [067 left](frames/suspected-extra-067-0000-left.jpg): spurious-looking bolt by the fixture; [right](frames/suspected-extra-067-0000-right.jpg) shows demo target. Check both views before treating an unmatched estimate as a confirmed hallucination. |
| Parsed goal uses a different seat from visible outcome | **21/38** starts with goals (all 21 marked complete by the dry run) | [030](frames/wrong-size-nut-end-030-0270-right.jpg): goal `hex_m36`, visible end at `hex_m30`. Matching-seat instructions take the **predicted** size; successful IK does not validate that size. |
| Parsed goals do not include the matched visible target | **4/38** starts with goals | [089](frames/wrong-selection-tilt-dead-end-089-0000-right.jpg): selects a left-only extra instead of the bolt in the right view. |
| Visible outcome contradicts task label | **2/90** | [044](frames/label-conflict-start-044-0000-right.jpg): label and sentence refer to a nut, footage shows a bolt. Treat these as data conflicts, not independent policy failures. |

## Parser and planning

| Original dataset task | Starts | No goals | Dry run complete | Requires fresh images | Planner dead end |
|---|---:|---:|---:|---:|---:|
| Tray | 47 | 47 | 0 | 0 | 0 |
| Nut to fixture | 25 | 5 | 20 | 0 | 0 |
| Bolt to fixture | 18 | 0 | 11 | 6 | 1 |
| **Total** | **90** | **52** | **31** | **6** | **1** |

- **Tray wording is a separate confound.** All 47 say “Move the object from the table into the tray.” The [002 frame](frames/generic-tray-prompt-002-0000-right.jpg) has a visible and correctly detected bolt, but the parser finds no supported part noun in that sentence. Published tray prompts name the bolt or washer. In a diagnostic using the same frozen scenes but naming the manually observed kind, **35/47** scripted plans completed on the matched visible target, **6/47** completed on a different estimate and **6/47** still had no goals. This is not actual final prompt coverage, and it does not validate physical placement. Of the 5 nut no-goals cases, three lacked a matching nut (035/040/084), one was detected as a washer (081), and one was a data conflict (044).
- **Fresh images are required behavior, not six proven failures.** [054](frames/needs-fresh-images-054-0000-right.jpg) is representative: the bolt rotation triggers toppling; after returning home the planner needs the new part pose. Real mode deliberately bypasses wrist refinement. The replay stops at the side-view re-observation rather than making up how the piece landed.
- **Verified replay failure: 089.** The estimator emitted two M30 bolts: the right-supported visible target (0.934 score) and a left-only extra (0.767). For an unqualified singular part, `instructions._select` sorts candidates by size and takes the last unused one; that tie selected the extra. The planner consumed its head-up rotation, entered the topple/regrasp path, and rejected all candidate tilted drops: `no reachable way to put the part down tilted` after 115 ideal-tracking steps. Removing only the unmatched extra in the frozen-scene replay changed selection to the visible bolt and reached the fresh-image checkpoint at 207 steps; it did **not** show successful insertion. Runtime recovery and physical reachability beyond this offline replay were not verified. No unknown-seat exception was observed.

## Mid-episode stress samples

These were scene restarts from seven frames near each selected episode midpoint, not closed-loop policy rollouts. Each passes the side-view domain test independently. The grasped or occluded objects are not directly comparable to the step-0 tabletop position metric.

| Episode:step | Visible part/context | Estimated parts, state | Diagnostic planner |
|---|---|---|---|
| 000:112 | Bolt by gripper, arm/hand occludes side view | M24 nut, flat | No goals |
| 017:114 | Bolt at gripper | M20 washer + M24 nut, flat | No goals |
| 037:140 | Nut visible at/in gripper, [wrist frame](frames/mid-nut-missed-037-0140-wrist.jpg) | None | No goals |
| 047:143 | Grasped bolt, [left frame](frames/mid-bolt-as-washer-047-0143-left.jpg) | M33 washer, flat | No goals |
| 065:141 | Bolt in gripper | M30×100 bolt, leaning | No goals |
| 075:132 | Washer in gripper | M33 washer, flat + M24×70 bolt, lying | No goals |
| 089:196 | Grasped bolt, [right frame](frames/mid-tilt-dead-end-089-0196-right.jpg) | M30×100 bolt, head-up | Tilted-drop dead end; not a valid fresh tabletop start |

## Recommendation and sim check

1. **Keep nominal fixture mode and the existing domain gate.** No failure here warrants a new clamp or threshold.
2. **First retest size and selection with known parts and exact final-style prompts** on the nominal fixture, especially known M30 nuts, M24 bolts, an explicit small-bolt prompt, and two same-kind candidates. Include more than one size of each kind and scenes in which the right camera is occluded. Then test a fresh side frame after a topple through the normal safety-controlled evaluation process. The dataset establishes a risk, not the true confusion matrix for the final.
3. **Only consider narrow, real-only changes after that check.** A same-kind/same-size tie-break favoring corroborated evidence is a candidate, but many true targets here are single-view and a ghost can score highly or be spatially plausible. A left-only ban or blanket confidence rise can discard valid objects. Do not map all M36 predictions to M30 or all M30 bolts to M24: both sizes are legitimate. Likewise, forcing estimated bolts flat could break genuinely upright or leaning tasks. Only consider an “object” fallback if the final contract actually uses it and the target can be selected unambiguously; do not guess with distractors.

**No source or weights changed.** The branch `devin/real-readiness` remains at the requested base; there is no patch and no push. Simulation decisions are unchanged by construction, not by extrapolation from six runs. The [baseline trace file](sim_baseline.jsonl) records canonical action-response digests for six closed-loop sim repetitions in the real-cell room (two public tasks, seeds 0–2): **6/6 successful, all latched sim mode**. The repository self-test ended `10 passed · 0 skipped · 0 notes / ALL PASS` and the parser suite ended `TOTAL 84/84`. There is no separate after-change run because there was no change to compare.
