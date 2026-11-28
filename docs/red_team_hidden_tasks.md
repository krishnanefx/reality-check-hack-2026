# Hidden-style red team

**32 local tasks, 64 instructions.** The text parser produced the intended goals and required ordering for **24/64 (37.5%)** instructions: 7 tasks passed both phrasings, 10 passed one, and 15 passed neither. It returned the correct goals for 28/64 and the correct ordered plan for 7/18 instructions that required order. **Sim reset, completion rate and hidden-task score: not measured.** The organiser practice kit, including `rc_engine` and its assets, was absent. The runner failed at import before any scene loaded. Text accuracy is not an estimate of sim score or judged-policy performance.

## Corpus and method

The [task files](../tasks/red_team) were committed in `6a29212` before inspecting the controller or parser. They span 1–5 goals, minimum/median/extreme size selection, different destinations for same-class parts, shared trays, duplicate parts, stacks, sequencing, and alternate starting positions, orientations, clutter and decoys. Thirty-one have goal signatures not found in the original 11 `x_*` tasks; `rt_02` instead varies the selection problem (median of three rather than larger of two) while retaining the M24 bore. These are team-authored stress tests, not sampled organiser tasks. The engine's acceptance of the packs, edge-pose and duplicate-part cases, and physical feasibility of the more crowded arrangements remain to be checked.

The audit calls `policy.instruction.parse` with perfect part class/ID, nominal spawn XY and nominal fixture seats. It excludes jitter, clutter spawns, images, the goal-view combiner and the controller. An exact match requires all and only the expected part/seat/stack/pose tuples; ordered tasks also require the intended sequence and an ordered parser result. The branch's `ExpertPolicy.load` uses an oracle scene, not this text parser; its manifest still points at the example policy. Neither the oracle nor a future image-enabled policy inherits these text failure rates directly.

## Ranked text-parser failures

| Priority | Example tasks | Observed symptom and evidence | Suggested fix |
|---|---|---|---|
| 1 | `rt_01, rt_05, rt_06, rt_09, rt_10, rt_12, rt_16, rt_30, rt_31` | Exclusions become positive moves. For `rt_09`, “Do not put the nut there” creates a second chunk and adds `nut → tray` at 0.92 confidence. For `rt_30`, “Leave the washer alone” does the same. Removing just the exclusion returns both intended goals on each unchanged scene, ruling out duplicate identification or wrong tray selection for those examples. A decoy in a goal seat can zero the repetition. | Keep negative/leave-alone clauses separate from positive goal resolution. |
| 2 | `rt_03, rt_12, rt_14, rt_21, rt_24, rt_25, rt_28, rt_32` | Destination-first, coordinated or deferred destinations misbind or omit parts/seats. In `rt_25`, the shared “use the matching seats throughout” version produces no units; giving each action its own explicit destination on the same scene returns all four goals in order. Its seat-first alternative sends all four pieces to `bore_m30` at 0.87 confidence. | Bind subjects and destinations within their clauses; support a trailing “their matching seats” cue. Reject duplicate use of single-occupancy seats unless explicitly stacked. |
| 3 | `rt_04, rt_13, rt_22, rt_23, rt_25` | Required order is lost or reversed. In `rt_13`, “After that” sets `after_mid` and `parse` moves its second unit before the first. “Then” on the same scene returns the right order. In `rt_23`, “In this order:” returns the right sequence but lacks the ordered flag. | Distinguish backward “A after B” from forward “After that, B”; recognize explicit sequence frames. |
| 4 | `rt_02, rt_03, rt_06, rt_16, rt_29` | “Neither the longest nor the shortest” picks the shortest under an ambiguity fallback, while the explicit median phrasing picks M24. “Flat ring … standing shank” drops the stack goal, while the explicit washer/bolt phrasing passes. | Normalize common indirect part names and bounded comparisons; when resolution is uncertain, defer to goal-view evidence rather than choosing the first part. |

### Controller risks to verify in sim

These are source findings, **not observed rollout failures**. They assume the target grasp is reached and succeeds.

1. **`rt_14, rt_15, rt_26–28`: washer over bore.** `Expert.run` iterates true engine goals from `scene_from_env`. After a grasp, `pick_and_place` dispatches every `hole_vertical` seat to bolt-specific `place_in_hole`, which uses bolt tip/face geometry and releases with `OPEN` (the washer inside-grip's holding command). Verify on a washer-only placement; add a flat, centered place-and-close path.
2. **`rt_27–28`: bolt through washer.** Bolt insertion uses bare-seat height and doesn't read `goal.on`. Verify with a correctly staged washer first; add thickness-aware release and confirm the support stays seated.
3. **`rt_17–18`: head-down bolts in tray.** The tray fallback uses the target XY but computes release height from the floor and uses a down-facing hand independently of `goal.pose`. Verify on lying starts, then add a tray release that explicitly maintains a head-down bolt.
4. **`rt_16, rt_26, rt_31`: on-edge washer.** `needs_relay` covers nuts and bolts only; `grasp_for` uses a top-down inside grip for all washers. Check whether the washer settles flat after reset before testing a relay from a persistent edge pose.

## Per-task results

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
| 16 edge washer tray | 0 | 32 five mixed goals | 1 |

## Reproduce

```sh
# From this repository with NumPy installed:
python tools/red_team_hidden_tasks.py text > red-team-text.jsonl
jq -rs '[length, (map(select(.goals_ok and .order_ok)) | length)]' red-team-text.jsonl

# With the organiser's practice engine and assets available (Linux):
cd "$PRACTICE_KIT/engine"
PYTHONPATH=. MUJOCO_GL=egl .venv/bin/python "$REPO/tools/red_team_hidden_tasks.py" reset > "$HOME/red-team-reset.jsonl"
PYTHONPATH=. MUJOCO_GL=egl .venv/bin/python "$REPO/tools/red_team_hidden_tasks.py" sim > "$HOME/red-team-sim.jsonl"
```

Defaults: seeds 0–3 on both the public profile and the team's wider profile guess (`eval`), for 256 expected rows per command. Sim uses the in-process oracle controller, not the judged HTTP policy, for at most 1,200 steps. It emits simulator success, score, quality, grasp path and per-goal placement. Load/reset/rollout errors are recorded separately and make the command exit nonzero. On a complete run, average the engine's scores, including valid unsuccessful repetitions, weighting each task equally and reporting each profile separately. Do not count infrastructure errors as zero-scoring manipulations.
