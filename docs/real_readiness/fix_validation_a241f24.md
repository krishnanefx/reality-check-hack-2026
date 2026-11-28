# Stanley perception-fix validation

**The default filter reduced suspected extras and wrong selections, but missed two previously detected real targets and did not fix episode 089 or the size bias.** The candidate changed all six sim action digests relative to the submission baseline, but matched its direct parent in all six; the sim differences were already present before this perception commit.

## Qualifying candidate: `a241f24b6b055944c3223e9bec5322dff3d838eb`

Found at 18:28:43 UTC on the second scheduled fetch (first was 18:13:43 UTC). The branch tip at detection was `23ff6f2`; I tested the qualifying commit itself in a detached worktree, not later planner/tooling commits. The message says rescaling defaults to off, references the existing v3 weights, and says the v6 retrain is in progress; it does not name a new weight revision to use. All runs use the pinned weights and dataset below.

The default path removes a single-camera estimate if confidence is below 0.5 or a same-kind estimate supported by both cameras is within 80 mm in XY. The opt-in `RC_REAL_RESCALE=1` fits side-camera pose and focal scale against fixture keypoints and conditionally rescales the image about its center. It is a separate ablation, not the default candidate result. The real/sim classifier latched real mode in all seven mid-frame checks for both settings. Fixture output was nominal by construction, not a measured physical pose.

### Before/after — 90 real starts

The size rows use the number of available same-kind matches with that reference as the denominator. A missing target cannot earn a size flag. A wrong selection means goals exist but none selects the visually matched estimate. The direct parent `e52e9a636eff27d085a45c16d6d2201057858bbe` had the same counts and selected goals as the submission baseline.

| Metric | Submission baseline | Candidate, defaults |
|---|---:|---:|
| Real mode | 90/90 | 90/90 |
| Visible target missing | 9 | 12 |
| Matched estimate wrong kind | 1 | 0 |
| Size flags, visible terminal seat | 23/32 | 23/32 |
| Size flags, approximate silhouette | 3/29 | 3/28 |
| Suspected ghosts, episodes / unmatched estimates | 24 / 27 | 11 / 11 |
| Wrong selections | 4 | 1 |
| Goals not targeting the observed terminal seat | 21 | 21 |
| Dry run completed | 31 | 31 |
| Dry run hit planner dead end | 1 | 1 |
| Dry run needed fresh post-action images | 6 | 5 |
| Dry run produced no goals | 52 | 53 |
| Sim action digests equal to submission baseline | 6/6 | 0/6 |
| Sim action digests equal to the candidate's direct parent | 0/6 | 6/6 |

Unmatched estimates are suspected ghosts, not independently verified false detections. Of the three additional misses, **004 and 048** lost correctly matched single-view targets; **081** lost an already incorrect washer-as-nut match. The three corrected selections were **051, 056, 057**. The unchanged completion count hides a trade-off: 051 completed instead of needing new images (still using a size flagged by the silhouette), while 048 stopped producing a goal.

### Worst-case episode diffs

| Episode | Submission baseline → candidate defaults |
|---|---|
| **089** | Unchanged: visible right-only `p0_bolt_m30x100` (leaning), but selected left-only `p1_bolt_m30x100` (head-up) for `bore_m30`. The extra's confidence is 0.767 and there is no two-view bolt, so neither ghost rule drops it. Start and mid-frame dry runs still fail with `no reachable way to put the part down tilted` at 115 and 127 steps. [Start frame](frames/wrong-selection-tilt-dead-end-089-0000-right.jpg); [mid frame](frames/mid-tilt-dead-end-089-0196-right.jpg). |
| 004 | Visible right-only M30 bolt matched at confidence 0.442 → dropped. Generic tray prompt gave no goals in both cases. |
| 048 | Visible right-only M24 bolt matched at confidence 0.449; `bore_m24` dry run completed in 280 steps → target dropped, no goals. |
| 051 | Left-only M30 selected, fresh images needed at 243 steps → extra removed, visible bolt selected, 250-step completion. The M24 silhouette still reads M30, so it still routes to `bore_m30`. |
| 056 | Left-only M30 selected → extra removed, right-supported target selected. Both need fresh images (225 → 209 steps). |
| 057 | Left-only M30 selected → extra removed, right-supported target selected. Both need fresh images (224 → 211 steps). |
| 081 | Visible M30 nut misread as a right-only M33 washer (confidence 0.382) → washer dropped, target missing. No goals either way. |

### Sim equivalence — fail vs. submission, pass vs. direct parent in tested trials

Six closed-loop repetitions in the real-cell sim room (two public tasks, seeds 0–2); all succeeded and latched sim mode. For every seed, the candidate defaults, opt-in rescaling setting, and direct parent had **identical full action digests, call counts, steps, score and status**. Digests shown abbreviated:

| Task | Seed | SHA-256 prefix, submission → candidate | Steps | Score |
|---|---:|---|---|---|
| bolt_to_tray | 0 | `80f4c4f54001` → `d6e27021fe70` | 159 → 146 | 104.16 → 105.39 |
| bolt_to_tray | 1 | `433919f45806` → `fcd7279ea3f5` | 157 → 158 | 104.34 → 104.25 |
| bolt_to_tray | 2 | `ddd848f736b1` → `cd7c41092e53` | 164 → 152 | 103.71 → 104.81 |
| bolt_and_nut_to_fixture | 0 | `32ff44883873` → `844f7d836b86` | 437 → 425 | 88.48 → 88.59 |
| bolt_and_nut_to_fixture | 1 | `f5a25492c5fe` → `3f41598d7704` | 880 → 853 | 74.40 → 74.22 |
| bolt_and_nut_to_fixture | 2 | `b62edee30b9a` → `6992fac9f93a` | 730 → 709 | 81.51 → 81.68 |

The new filter and rescaling are inside `_estimate_real()`; that branch was not entered in these six sim trials. The direct-parent comparison locates the sim differences in branch history, not this perception change. It does not show general equivalence to the submission SHA.

## Earlier bolt-axis filter: partial control

The bolt-axis filter by itself did not improve the 90 real starts. It does not implement self-calibration or rescaling.

## Revisions and method

- Submission baseline: `5ababfa5db7bc4b946dbebe034a4a3941dfd1036`.
- Partial candidate: `7f1ee61d2c86cf658dac994e1c47dc33209331e2`, tested in a separate detached worktree. Its direct parent is `e25ef1753d2e6c0a94f0abb13a83a55dfe10acea`.
- Weights: `Stanleyhoo1/rc-scripted@28fbe259bb589330e05ca352ca8bdc75017e2c46` for all runs. The candidate message did not name new weights.
- Real data: `w3joe/reality-check-dataset@v3.0` resolved to `39a058fa0a71ab0ae60dbdc14a83bab9e4964551`. Reused the exact audit inputs (90 episode starts and the same seven mid-episode frames), JPEG encoder, original instructions, annotation labels, and matching rule (nearest within 24 px of the annotated right-image target; use a calibrated projection if no right detection exists). No camera monkeypatch. The dry run stops when it needs unavailable post-action images; it cannot demonstrate physical completion.

## Real replay — 90 episode starts

| Metric | Submission baseline | Bolt-axis candidate | Change |
|---|---:|---:|---:|
| Real mode | 90/90 | 90/90 | 0 |
| Visible target missing | 9 | 9 | 0 |
| Matched estimate wrong kind | 1 | 1 | 0 |
| Size flags, visible terminal seat | 23 | 23 | 0 |
| Size flags, approximate silhouette | 3 | 3 | 0 |
| Suspected ghosts, episodes / unmatched estimates | 24 / 27 | 24 / 27 | 0 / 0 |
| Goals without the visible target | 4 | 4 | 0 |
| Goals not targeting the observed terminal seat | 21 | 21 | 0 |
| Dry run completed | 31 | 31 | 0 |
| Dry run hit planner dead end | 1 | 1 | 0 |
| Dry run needed fresh post-action images | 6 | 6 | 0 |
| Dry run produced no goals | 52 | 52 | 0 |
| Sim action digests equal to submission baseline | 6/6 | 0/6 | −6 |

Unmatched estimates are suspected ghosts, not independently proven hallucinations. All 47 generic tray prompts still generated no goals; that is a prompt/parser limitation, not a measured final-prompt failure rate. No start changed flags, selected goal, part ID, pose label, or view support. Twenty completed nut dry runs became 15 steps shorter, but the direct-parent replay already showed those shorter plans: all 97 real observations agreed with the candidate on identities, pose labels, views, goals, plans, mode, and fixture. All seven mid frames still latched real mode.

### Worst-case episode diffs

| Episode | Before → after |
|---|---|
| **089** | Right-supported `p0_bolt_m30x100` (leaning) was still the visible target. The planner still chose left-only `p1_bolt_m30x100` (head-up) for `bore_m30`, then failed after 115 steps: `no reachable way to put the part down tilted`. The left-only estimate is 407 mm from the higher-confidence bolt's head–tip segment in XY (filter threshold: 25 mm). Its mid frame at step 196 still fails for the same reason (127 steps). [Start frame](frames/wrong-selection-tilt-dead-end-089-0000-right.jpg); [mid frame](frames/mid-tilt-dead-end-089-0196-right.jpg). |
| 051 | Visible M24 bolt still matched an M30 estimate (right-supported); left-only M30 still selected for the M30 bore. Fresh images required at 243 steps in both runs. |
| 056 | Right-supported M30 still matched by image location; left-only M30 still selected instead. Fresh images required at 225 steps in both runs. |
| 057 | Right-supported M30 still the visible target; left-only M30 still selected instead. Fresh images required at 224 steps in both runs. |
| 015, 018 | Visible M30 bolts still missed; neither produced detections or goals. |
| 035 | Visible M30 nut still missed; only a left-only bolt estimate remained, and no goal was produced. |
| 081 | Visible M30 nut still matched a washer estimate; no goal was produced. |
| 040, 084 | Visible M30 nuts still missed; neither produced detections or goals. |
| 030 | Visible M30 nut still sized M36 and routed to the M36 pocket; dry run completed in 187 → 172 steps. |

## Sim action digests

Six closed-loop trials in the real-cell sim room (two public tasks, seeds 0–2); every run latched sim mode and succeeded. Hashes below are abbreviated SHA-256 digests of the canonical policy action-response streams; equality was checked on full digests.

| Task | Seed | SHA-256 prefix, baseline → candidate | Steps, before → after | Score, before → after |
|---|---:|---|---|---|
| bolt_to_tray | 0 | `80f4c4f54001` → `d6e27021fe70` | 159 → 146 | 104.16 → 105.39 |
| bolt_to_tray | 1 | `433919f45806` → `fcd7279ea3f5` | 157 → 158 | 104.34 → 104.25 |
| bolt_to_tray | 2 | `ddd848f736b1` → `cd7c41092e53` | 164 → 152 | 103.71 → 104.81 |
| bolt_and_nut_to_fixture | 0 | `32ff44883873` → `844f7d836b86` | 437 → 425 | 88.48 → 88.59 |
| bolt_and_nut_to_fixture | 1 | `f5a25492c5fe` → `b32860ea92a4` | 880 → 933 | 74.40 → 76.72 |
| bolt_and_nut_to_fixture | 2 | `b62edee30b9a` → `6992fac9f93a` | 730 → 709 | 81.51 → 81.68 |

The direct-parent control reproduced **all six candidate digests**, so adding the bolt-axis filter did not change the tested sim actions relative to its parent; all six submission-baseline differences were already present at the parent. The filter is **not real-mode gated**: both modes call the changed `_merge_duplicates()`. Equality on the six parent-control trials does not establish sim equivalence on other scenes.

No policy edits, pushes, physical-arm commands, or pack-file exports.
