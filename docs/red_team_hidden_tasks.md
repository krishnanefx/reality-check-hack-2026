# Hidden-style red team

**32 local tasks, 256 baseline rollouts.** The baseline oracle controller averaged **49.36 points** (142/256 finished, 55.5%). The wider `eval` profile is the closest of these tests to a hidden-task proxy: **50.74 points** (73/128 finished, 57.0%). Public variation on the same hidden-style tasks scored **47.99** (69/128 finished, 53.9%). Ten tasks never finished. All 114 failures reached the 1,200-step limit; none were protective stops or decoy violations. These are oracle-controller scores on a team-authored corpus, not estimates for the judged image policy or organiser task mix.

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

## Ranked baseline controller failures

| Priority | Task(s) | Observed failure and likely cause | Suggested fix |
|---|---|---|---|
| 1 | `rt_14, rt_15, rt_26–28` | Only 1/40 finished. Trace of `rt_14` public seed 0 shows the inside grasp succeeded, then `pick_and_place` dispatched the washer to bolt-specific `place_in_hole` with holding command 1.0. The washer missed the bore while the nut reached the tray. With only the washer moved to the tray instead at the same spawn and seed, it finished (107.63), ruling out a general pickup failure. The bore path uses bolt geometry and `OPEN` to release, which still holds an inside-gripped washer. | Use a dedicated flat, centered release that closes the fingers; stage a seated washer to test the second half of a stack separately. Baseline insertion ignores `goal.on`, but that is not sufficient to explain stack failures when the first placement already missed. |
| 2 | `rt_09, rt_17, rt_20` | 0/24 finished. The first bolt exhausted five grasp attempts, leaving all goals unmet. Trace: in `rt_17`/`rt_20` public seed 0 the leaning short bolt rose under 0.01 mm; `rt_09`'s lying short bolt rose just 17.6 mm, below the controller's 40 mm pickup threshold. Changing just `rt_20`'s short bolt to a lying start on the same seed let the complete task finish (72.85 points). | Add a short-bolt grasp and a tilt/relay fallback for tray-bound leaning bolts; vary approach direction after a miss rather than only depth. |
| 3 | `rt_18` | 0/8 finished. On public seed 0 the bolt was transported but ended 94.6° off head-down; the same spawn and seed finished when the tray no longer required the standing pose (104.43). Baseline tray placement did not rotate for `goal.pose`. | Add a head-down rotation, controlled tray release and an uprightness check. |
| 4 | `rt_29` | 0/8 finished. On public seed 0, tracing the washer placement found the post no longer satisfied `base_ok` immediately after the generic placement, before the nut was moved. The nut reached the tray in all eight repetitions, but doing so before the washer was seated violated required order. The same washer grasp succeeded when sent to the tray on seed 0 (105.59). The seat-less baseline path descends toward the bearing face while the inside-grip fingers are still in the washer; this is consistent with the post being hit before release. | Keep this test as a baseline-unsupported route. Use the separate controller-skills `place_on_bolt` tip-height release and verify the post remains undisturbed before starting the next goal. |
| 5 | `rt_04, rt_25, rt_30, rt_32` | Only 12/32 finished. On `rt_04`, five runs stalled at the first large-bolt insertion and the other three placed two bolts but missed the last. On `rt_30`, the first nut seated in all eight runs but four missed the relayed second nut. Logs locate the failed stages; they don't isolate the cause of every insertion/relay miss. | Check pose and grasp after relay, retry by failed seat/part rather than terminating the list, and reserve steps for later goals. |

### Controller-skills comparison and review follow-up

We tested the separate `controller-skills` head `b11ae5a` with the same task JSON, profiles and seeds without merging that branch into this PR. We reproduced the old initialization on the real engine: its first `world.scene` raised `AttributeError: 'SimWorld' object has no attribute '_draw'` at step 0. The runner now sets the profile through the conventions used by both branches, calls `SimWorld.reset`, and checks the engine's actual profile. The first-action smoke test passed on both branches.

On `rt_29` public seed 0, the trace entered the skills controller's `place_on_bolt`, which releases above the shank tip. Immediately after placement both `base_ok` and the washer goal were true. It finished in 388 steps (84.52 points); the baseline failed on that same seed (2.14 points). No placement logic or task goals were changed to obtain this result.

Across all 256 matched rollouts, controller-skills averaged **65.13 points** (189/256 finished, 73.8%), with 65.82 points on public (95/128) and 64.44 on `eval` (94/128). It finished all 8 repetitions of `rt_29`, versus 0/8 for the baseline. The overall improvement compares two controller versions; the traced `rt_29` smoke verifies the dedicated placement path actually ran.

## Per-task results

### Baseline simulator

| Task | Public finishes | Public mean score | Eval finishes | Eval mean score |
|---|---:|---:|---:|---:|
| `rt_01_shortest_bolt` | 4/4 | 93.50 | 4/4 | 93.77 |
| `rt_02_middle_bolt` | 4/4 | 88.95 | 4/4 | 91.64 |
| `rt_03_long_and_short` | 4/4 | 77.85 | 3/4 | 63.35 |
| `rt_04_descending_bolts` | 0/4 | 3.08 | 0/4 | 5.36 |
| `rt_05_smallest_nut` | 4/4 | 94.78 | 4/4 | 95.04 |
| `rt_06_median_nut_tray` | 3/4 | 70.34 | 3/4 | 71.05 |
| `rt_07_outside_nut_sizes` | 4/4 | 80.87 | 4/4 | 80.67 |
| `rt_08_middle_pocket_only` | 4/4 | 95.12 | 4/4 | 95.34 |
| `rt_09_two_bolts_tray` | 0/4 | 0.00 | 0/4 | 0.00 |
| `rt_10_two_nuts_tray` | 3/4 | 64.89 | 4/4 | 86.50 |
| `rt_11_three_classes_tray` | 4/4 | 88.00 | 4/4 | 87.94 |
| `rt_12_bolt_tray_nut_pocket` | 3/4 | 63.76 | 4/4 | 83.80 |
| `rt_13_nut_tray_bolt_bore` | 4/4 | 82.49 | 3/4 | 65.36 |
| `rt_14_washer_bore_nut_tray` | 0/4 | 2.06 | 0/4 | 0.10 |
| `rt_15_washer_bore_nut_pocket` | 0/4 | 0.34 | 0/4 | 2.39 |
| `rt_16_washer_far_tray` | 4/4 | 106.18 | 4/4 | 105.97 |
| `rt_17_vertical_short_tray` | 0/4 | 0.00 | 0/4 | 0.00 |
| `rt_18_vertical_long_tray` | 0/4 | 2.78 | 0/4 | 2.81 |
| `rt_19_large_bolt_tray_small_bore` | 3/4 | 61.12 | 2/4 | 41.82 |
| `rt_20_small_bolt_tray_large_bore` | 0/4 | 0.00 | 0/4 | 0.00 |
| `rt_21_large_nut_tray_small_hex` | 1/4 | 25.49 | 4/4 | 82.09 |
| `rt_22_small_nut_tray_large_hex` | 4/4 | 80.99 | 3/4 | 60.19 |
| `rt_23_medium_first_three_classes` | 3/4 | 58.89 | 3/4 | 57.91 |
| `rt_24_four_allocation` | 4/4 | 78.16 | 4/4 | 78.31 |
| `rt_25_four_seats` | 1/4 | 25.53 | 2/4 | 42.39 |
| `rt_26_washer_and_short_bolt` | 0/4 | 0.88 | 0/4 | 1.01 |
| `rt_27_stack_then_nut` | 0/4 | 0.96 | 1/4 | 17.89 |
| `rt_28_nut_then_stack` | 0/4 | 5.00 | 0/4 | 5.00 |
| `rt_29_standing_shank_and_tray` | 0/4 | 2.14 | 0/4 | 2.14 |
| `rt_30_two_same_nuts_tray` | 1/4 | 28.76 | 3/4 | 67.79 |
| `rt_31_two_same_washers_tray` | 4/4 | 93.88 | 4/4 | 93.83 |
| `rt_32_four_mixed` | 3/4 | 58.80 | 2/4 | 42.32 |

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

To repeat the skills comparison, export just `tasks/red_team`, `tasks/profiles/eval.json` and `tools/red_team_hidden_tasks.py` from this PR into a separate checkout of `controller-skills@b11ae5a`, then point `$REPO` at that checkout for the `sim` command. Neither run measures the judged `/act` response-time budget.
