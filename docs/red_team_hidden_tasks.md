# Hidden-style red team

**32 local tasks, 256 rollouts on `perception@fae5f53`.** With controller-skills merged, the oracle controller averaged **65.13 points** (189/256 finished, 73.8%): **65.82** on public (95/128) and **64.44** on the wider `eval` profile (94/128), our closest hidden-task proxy. On the same matrix, the pre-merge baseline (`a6174d2`) averaged **49.36** (142/256), with **47.99** on public (69/128) and **50.74** on `eval` (73/128). These are oracle-controller scores on a team-authored corpus, not estimates for the judged image policy or organiser task mix.

The independent text probe got **24/64 exact plans (37.5%)**: 7 tasks passed both phrasings, 10 passed one, and 15 passed neither. It returned the correct goals for 28/64 and the correct ordered plan for 7/18 instructions that required order. Text accuracy is not a sim score.

## Corpus and method

The [task files](../tasks/red_team) were committed in `6a29212` before inspecting the controller or parser. They span 1–4 goals, minimum/median/extreme size selection, different destinations for same-class parts, shared trays, duplicate parts, stacks, sequencing, and alternate starting positions, orientations, clutter and decoys. Thirty-one have goal signatures not found in the original 11 `x_*` tasks; `rt_02` instead varies the selection problem (median of three rather than larger of two) while retaining the M24 bore. These are team-authored stress tests, not sampled organiser tasks.

The published kit (`lucasucal/reality-check-contestants@8eda78f`, MuJoCo 4.0.1) allows four hidden wire IDs and at most four task parts, accepts washers only lying, and rejects spawn envelopes that touch the fixture. The final packs respect these limits; the runner loads each file independently, so reuse of wire IDs 1–4 is intentional. All 32 loaded and reset at all four seeds on both profiles (256/256 resets). Successful reset is not proof that every scene is physically solvable.

The audit calls `policy.instruction.parse` with perfect part class/ID, nominal spawn XY and nominal fixture seats. It excludes jitter, clutter spawns, images, the goal-view combiner and the controller. An exact match requires all and only the expected part/seat/stack/pose tuples; ordered tasks also require the intended sequence and an ordered parser result. The branch's `ExpertPolicy.load` uses an oracle scene, not this text parser; its manifest still points at the example policy. Neither the oracle nor a future image-enabled policy inherits these text failure rates directly.

## Ranked text-parser failures

| Priority | Example tasks | Observed symptom and evidence | Suggested fix |
|---|---|---|---|
| 1 | `rt_01, rt_05, rt_06, rt_09, rt_10, rt_12, rt_16, rt_30, rt_31` | Exclusions become positive moves. For `rt_09`, “Do not put the nut there” creates a second chunk and adds `nut → tray` at 0.92 confidence. For `rt_30`, “Leave the washer alone” does the same. Removing just the exclusion returns both intended goals on each unchanged scene, ruling out duplicate identification or wrong tray selection for those examples. A decoy in a goal seat can zero the repetition. | Keep negative/leave-alone clauses separate from positive goal resolution. |
| 2 | `rt_03, rt_12, rt_14, rt_21, rt_24, rt_25, rt_28, rt_32` | Destination-first, coordinated or deferred destinations misbind or omit parts/seats. In `rt_25`, the shared “use the matching seats throughout” version produces no units; giving each action its own explicit destination on the same scene returns all four goals in order. Its seat-first alternative sends all four pieces to `bore_m30` at 0.87 confidence. | Bind subjects and destinations within their clauses; support a trailing “their matching seats” cue. Reject duplicate use of single-occupancy seats unless explicitly stacked. |
| 3 | `rt_04, rt_13, rt_22, rt_23, rt_25` | Required order is lost or reversed. In `rt_13`, “After that” sets `after_mid` and `parse` moves its second unit before the first. “Then” on the same scene returns the right order. In `rt_23`, “In this order:” returns the right sequence but lacks the ordered flag. | Distinguish backward “A after B” from forward “After that, B”; recognize explicit sequence frames. |
| 4 | `rt_02, rt_03, rt_06, rt_16, rt_29` | “Neither the longest nor the shortest” picks the shortest under an ambiguity fallback, while the explicit median phrasing picks M24. “Flat ring … standing shank” drops the stack goal, while the explicit washer/bolt phrasing passes. | Normalize common indirect part names and bounded comparisons; when resolution is uncertain, defer to goal-view evidence rather than choosing the first part. |

## Ranked pre-merge baseline controller failures

Ten tasks never finished on the pre-merge baseline. All 114 baseline failures reached the 1,200-step limit; none were protective stops or decoy violations.

| Priority | Task(s) | Observed failure and likely cause | Suggested fix |
|---|---|---|---|
| 1 | `rt_14, rt_15, rt_26–28` | Only 1/40 finished. Trace of `rt_14` public seed 0 shows the inside grasp succeeded, then `pick_and_place` dispatched the washer to bolt-specific `place_in_hole` with holding command 1.0. The washer missed the bore while the nut reached the tray. With only the washer moved to the tray instead at the same spawn and seed, it finished (107.63), ruling out a general pickup failure. The bore path uses bolt geometry and `OPEN` to release, which still holds an inside-gripped washer. | Use a dedicated flat, centered release that closes the fingers; stage a seated washer to test the second half of a stack separately. Baseline insertion ignores `goal.on`, but that is not sufficient to explain stack failures when the first placement already missed. |
| 2 | `rt_09, rt_17, rt_20` | 0/24 finished. The first bolt exhausted five grasp attempts, leaving all goals unmet. Trace: in `rt_17`/`rt_20` public seed 0 the leaning short bolt rose under 0.01 mm; `rt_09`'s lying short bolt rose just 17.6 mm, below the controller's 40 mm pickup threshold. Changing just `rt_20`'s short bolt to a lying start on the same seed let the complete task finish (72.85 points). | Add a short-bolt grasp and a tilt/relay fallback for tray-bound leaning bolts; vary approach direction after a miss rather than only depth. |
| 3 | `rt_18` | 0/8 finished. On public seed 0 the bolt was transported but ended 94.6° off head-down; the same spawn and seed finished when the tray no longer required the standing pose (104.43). Baseline tray placement did not rotate for `goal.pose`. | Add a head-down rotation, controlled tray release and an uprightness check. |
| 4 | `rt_29` | 0/8 finished. On public seed 0, tracing the washer placement found the post no longer satisfied `base_ok` immediately after the generic placement, before the nut was moved. The nut reached the tray in all eight repetitions, but doing so before the washer was seated violated required order. The same washer grasp succeeded when sent to the tray on seed 0 (105.59). The seat-less baseline path descends toward the bearing face while the inside-grip fingers are still in the washer; this is consistent with the post being hit before release. | Keep this test as a baseline-unsupported route. Use the separate controller-skills `place_on_bolt` tip-height release and verify the post remains undisturbed before starting the next goal. |
| 5 | `rt_04, rt_25, rt_30, rt_32` | Only 12/32 finished. On `rt_04`, five runs stalled at the first large-bolt insertion and the other three placed two bolts but missed the last. On `rt_30`, the first nut seated in all eight runs but four missed the relayed second nut. Logs locate the failed stages; they don't isolate the cause of every insertion/relay miss. | Check pose and grasp after relay, retry by failed seat/part rather than terminating the list, and reserve steps for later goals. |

### Controller-skills comparison and review follow-up

We first tested the separate `controller-skills` head `b11ae5a` with the same task JSON, profiles and seeds. We reproduced the old initialization on the real engine: its first `world.scene` raised `AttributeError: 'SimWorld' object has no attribute '_draw'` at step 0. The runner now sets the profile through the conventions used by both branches, calls `SimWorld.reset`, and checks the engine's actual profile. The first-action smoke test passed after rebasing onto the merged controller.

On `rt_29` public seed 0, the trace entered the skills controller's `place_on_bolt`, which releases above the shank tip. Immediately after placement both `base_ok` and the washer goal were true. It finished in 388 steps (84.52 points); the baseline failed on that same seed (2.14 points). No placement logic or task goals were changed to obtain this result.

The merged controller finished all 8 repetitions of `rt_29`, versus 0/8 for the baseline. The overall improvement compares two controller versions; the traced `rt_29` smoke verifies the dedicated placement path actually ran.

### Why the washer-over-bore results differ

The **1/40** was pre-merge full-task finishes, not a rate for controller-skills or for an isolated washer move. On the merged controller, these tasks finished **14/40** (7/20 per profile); the washer goal was met at episode end in **16/40**. The public comparison `x_washer_on_hole` is a single washer goal. All six tasks use the same default fixture, `bore_m30` and a lying M33 washer; none overrides the fixture or uses an edge start.

| Task | Nominal washer XY (m) | XY jitter per axis (m) | Yaw ± jitter | Other goals | Baseline finishes | Merged finishes | Merged washer goal met |
|---|---|---:|---:|---|---:|---:|---:|
| `x_washer_on_hole` | (0.72, −0.22) | 0.05 | 0° ± 30° | None | 0/8 | 6/8 | 6/8 |
| `rt_14` | (0.64, 0.365) | 0.012 | 23° ± 20° | Nut in tray | 0/8 | 0/8 | 0/8 |
| `rt_15` | (0.93, −0.34) | 0.012 | 0° ± 20° | Nut in pocket | 0/8 | 0/8 | 0/8 |
| `rt_26` | (0.79, 0.40) | 0.012 | 16° ± 20° | Short bolt in its own bore | 0/8 | 1/8 | 1/8 |
| `rt_27` | (0.79, 0.40) | 0.012 | 19° ± 20° | Bolt through washer, then nut | 1/8 | 5/8 | 7/8 |
| `rt_28` | (0.64, 0.365) | 0.012 | 2° ± 20° | Nut first, then bolt through washer | 0/8 | 8/8 | 8/8 |

The table uses seeds 0–3 on both public and `eval`. The team's 30/32 on each profile was reported at `d20b270`, which used a 28 mm washer pinch height. In the same local kit at the merged controller's default 40 mm height, `x_washer_on_hole` finished **26/32 public and 29/32 eval** on seeds 0–31 (2/4 and 4/4 on the matched seeds). A 28 mm override reproduced 30/32 public but not eval (29/32); all 64 override runs exceeded 150 N, versus none at 40 mm. This is not a reason to lower the pinch height to recover finishes.

**A real retreat gap, masked by the single-goal benchmark.** At public seed 0, the merged controller's `place_washer_on_hole` centres and releases the washer. In `rt_14`, the centre is **1.27 mm** off after release and the small XY correction, then jumps outside the **5 mm** tolerance on the first retract step and settles **6.73 mm** off (flat, at the correct height). The nut succeeds, but the episode times out. In `rt_15`, the same stage shifts the washer from **1.54 to 7.26 mm** off. Changing just the retreat to smaller initial up-steps with short holds preserves centring and makes both original tasks finish on that seed; changing only `rt_14`'s nominal XY to the public task's did not restore completion.

The same seed of `x_washer_on_hole` normally succeeds at step 180, during the release hold **before** the retract. In a diagnostic continuation past that success, the unchanged retract leaves its washer **6.30 mm** off centre. Removing just the nut and its goal from `rt_14` likewise allows early success at step 157; forcing the retreat still leaves it **6.73 mm** off. So the tasks and runner are valid, but the single-goal score can hide a release that will not survive the arm clearing the part. Slow the first part of the withdrawal, check centring with a fresh observation once clear, and recover an off-centre washer before moving to the next goal. The slower motion was a diagnostic control on one seed, not a validated production fix.

## Per-task results

### Simulator on rebased perception

| Task | Public finishes | Public mean score | Eval finishes | Eval mean score |
|---|---:|---:|---:|---:|
| `rt_01_shortest_bolt` | 4/4 | 90.52 | 4/4 | 87.75 |
| `rt_02_middle_bolt` | 4/4 | 92.06 | 4/4 | 92.14 |
| `rt_03_long_and_short` | 4/4 | 84.94 | 3/4 | 64.57 |
| `rt_04_descending_bolts` | 0/4 | 10.25 | 1/4 | 25.53 |
| `rt_05_smallest_nut` | 4/4 | 90.67 | 4/4 | 91.09 |
| `rt_06_median_nut_tray` | 4/4 | 91.09 | 3/4 | 68.58 |
| `rt_07_outside_nut_sizes` | 4/4 | 78.69 | 4/4 | 77.98 |
| `rt_08_middle_pocket_only` | 4/4 | 97.52 | 4/4 | 97.74 |
| `rt_09_two_bolts_tray` | 0/4 | 0.00 | 0/4 | 0.00 |
| `rt_10_two_nuts_tray` | 4/4 | 84.92 | 4/4 | 85.07 |
| `rt_11_three_classes_tray` | 4/4 | 86.33 | 4/4 | 86.33 |
| `rt_12_bolt_tray_nut_pocket` | 4/4 | 81.25 | 3/4 | 63.09 |
| `rt_13_nut_tray_bolt_bore` | 4/4 | 81.81 | 4/4 | 82.55 |
| `rt_14_washer_bore_nut_tray` | 0/4 | 9.59 | 0/4 | 9.59 |
| `rt_15_washer_bore_nut_pocket` | 0/4 | 9.60 | 0/4 | 9.60 |
| `rt_16_washer_far_tray` | 4/4 | 104.48 | 4/4 | 104.30 |
| `rt_17_vertical_short_tray` | 4/4 | 94.90 | 3/4 | 68.93 |
| `rt_18_vertical_long_tray` | 4/4 | 96.95 | 3/4 | 73.54 |
| `rt_19_large_bolt_tray_small_bore` | 0/4 | 9.56 | 0/4 | 9.57 |
| `rt_20_small_bolt_tray_large_bore` | 2/4 | 45.17 | 3/4 | 62.06 |
| `rt_21_large_nut_tray_small_hex` | 4/4 | 81.18 | 4/4 | 82.39 |
| `rt_22_small_nut_tray_large_hex` | 4/4 | 79.32 | 4/4 | 79.63 |
| `rt_23_medium_first_three_classes` | 3/4 | 57.96 | 4/4 | 74.40 |
| `rt_24_four_allocation` | 4/4 | 77.89 | 4/4 | 77.56 |
| `rt_25_four_seats` | 1/4 | 26.10 | 2/4 | 40.58 |
| `rt_26_washer_and_short_bolt` | 1/4 | 25.47 | 0/4 | 9.60 |
| `rt_27_stack_then_nut` | 2/4 | 39.08 | 3/4 | 56.39 |
| `rt_28_nut_then_stack` | 4/4 | 79.07 | 4/4 | 78.02 |
| `rt_29_standing_shank_and_tray` | 4/4 | 81.98 | 4/4 | 82.00 |
| `rt_30_two_same_nuts_tray` | 3/4 | 67.15 | 4/4 | 86.47 |
| `rt_31_two_same_washers_tray` | 4/4 | 92.48 | 4/4 | 92.49 |
| `rt_32_four_mixed` | 3/4 | 58.31 | 2/4 | 42.39 |

### Text parser

| Task (prefix `rt_`) | Exact text plans / 2 | Task (prefix `rt_`) | Exact text plans / 2 |
|---|---:|---|---:|
| 01 shortest bolt | 0 | 17 vertical short tray | 1 |
| 02 middle bolt | 1 | 18 vertical long tray | 2 |
| 03 long and short | 0 | 19 large bolt tray / small bore | 2 |
| 04 descending bolts | 0 | 20 small bolt tray / large bore | 2 |
| 05 smallest nut | 0 | 21 large nut tray / small pocket | 1 |
| 06 median nut tray | 0 | 22 small nut tray / large pocket | 1 |
| 07 outside nut sizes | 2 | 23 medium first, three classes | 1 |
| 08 middle pocket only | 2 | 24 four-way allocation | 0 |
| 09 two bolts tray | 0 | 25 four seats | 0 |
| 10 two nuts tray | 0 | 26 washer on large bore / small bolt in small bore | 2 |
| 11 three classes tray | 1 | 27 stack then nut | 2 |
| 12 bolt tray / nut pocket | 0 | 28 nut then stack | 0 |
| 13 nut tray / bolt bore | 0 | 29 standing shank and tray | 1 |
| 14 washer bore / nut tray | 1 | 30 two identical nuts tray | 0 |
| 15 washer bore / nut pocket | 1 | 31 two identical washers tray | 0 |
| 16 far-side washer tray | 0 | 32 four mixed goals | 1 |

## Reproduce

```sh
# From this repository with NumPy installed:
python tools/red_team_hidden_tasks.py text > red-team-text.jsonl
jq -rs '[length, (map(select(.goals_ok and .order_ok)) | length)]' red-team-text.jsonl

# With the organiser's practice engine and assets available (Linux):
cd "$PRACTICE_KIT/engine"
PYTHONPATH=. MUJOCO_GL=egl .venv/bin/python "$REPO/tools/red_team_hidden_tasks.py" reset > "$HOME/red-team-reset.jsonl"
PYTHONPATH=. MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 .venv/bin/python "$REPO/tools/red_team_hidden_tasks.py" sim --workers 8 > "$HOME/red-team-sim.jsonl"
```

Defaults: seeds 0–3 on both the public profile and the team's wider profile guess (`eval`), for 256 expected rows per command. Sim uses the in-process oracle controller, not the judged HTTP policy, for at most 1,200 steps. It emits simulator success, score, quality, grasp path and per-goal placement. Load/reset/rollout errors are recorded separately and make the command exit nonzero. On a complete run, average the engine's scores, including valid unsuccessful repetitions, weighting each task equally and reporting each profile separately. Do not count infrastructure errors as zero-scoring manipulations.

To repeat the public washer comparison from the kit's engine directory, run `PYTHONPATH=. MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 .venv/bin/python "$REPO/expert/scripted.py" --task x_washer_on_hole --profile public,eval --seeds 0-31 --procs 4`. The pre-merge red-team baseline is reproducible from `a6174d2` using that checkout's red-team runner. Neither run measures the judged `/act` response-time budget.
