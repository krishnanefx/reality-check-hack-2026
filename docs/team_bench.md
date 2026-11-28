# Team bench: teammates' policies on the public tasks and our 33 variants

28 Nov 2026, about 16:10 to 16:45 UK time. `modal_app/team_bench.py` runs a teammate's policy in the
judge's engine, the way `modal_app/practice_eval.py` runs ours:
- the judge image (`ghcr.io/lucasucal/rc-policy@sha256:35798e…`) and the a4979fc pack engine, in-process;
- the exact `/act` observation (`encode_obs`, JPEG q90) plus `episode_id`, one engine step per action;
- the 90 s `/act` budget, timed on `act()`;
- the public profile.

Each run covers 35 tasks (the 2 public tasks plus the 33 variants in `expert/planner/variants.py`)
× seeds 0–7 = 280 episodes per policy. The variants are our guesses at hidden tasks: other sizes,
pockets, washers, two-part fixtures and standing bolts, each with varied instruction phrasing.

How to read the results:
- **Harness check.** Stanley 5ec253a + 9586bf1 scores a public mean of 81.0 here (seeds 0–7). The judged
  `--judged` run of 89e960d + 9586bf1 gave 84.94 (yubo-devin, seeds 0–7). The harness tracks the judge.
- **Hardware.** GPUs were mixed (RTX PRO 6000, A100, L40S, L4; the `gpu` field in each row) because
  RTX PRO 6000 capacity ran short. The scripted policies use under 7 s of the 90 s budget per episode,
  so the GPU type does not change these results.
- **Expert column.** This is the success rate of our own expert (true poses, no perception) on the new
  engine, from `fork_all.jsonl`. It is a reference point, not a ceiling: Stanley's standing-bolt
  planner beats it.

## Policies benched

| name | code | weights | what it is |
|---|---|---|---|
| `stanley-v3` | `stanley/sim-data` @ 8ec1a97 | `Stanleyhoo1/rc-scripted` @ 28fbe25 | Stanley's submission candidate for the 16:37 slot (fast transits, parser patch, reachable-tilt hole grasps, ConvNeXt-v3 perception + real/sim classifier) |
| `stanley` | `stanley/sim-data` @ 5ec253a | `Stanleyhoo1/rc-scripted` @ 9586bf1 | that branch's tip at about 15:50 with the weights of the 67.01 portal run (that run's code was 89e960d) |
| `krishnan` | `v2-candidate` @ a43552d | `Krishnan231/reality-check-policy` @ 7df28a1 | Krishnan's expert-v2-camera policy (camera mode) |

## Totals

| policy | episodes | success | public mean | variant mean | protective stops | over budget |
|---|---|---|---|---|---|---|
| stanley-v3 | 280 | 270 | **93.4** (16/16) | **87.6** | 0 | 0 |
| stanley (5ec253a) | 280 | 254 | 81.0 (14/16) | 78.6 | 0 | 0 |
| krishnan | KRISHNAN_EPS | KRISHNAN_OK | 82.7 (14/16) | KRISHNAN_VAR | KRISHNAN_STOPS | 0 |

## Per task (success/8, mean score, worst step count)

```
TABLE
```

## Failure categories, ranked by points lost

"Points lost" for a failed seed is the mean score of successful episodes of that task (across the three
policies) minus the failed score, summed over seeds. To reproduce a failure, run
`--tasks <task> --seeds <seed>` (see "Reproduce").

### stanley-v3 (8ec1a97 + 28fbe25): 902 pts lost, 10 of 280 failures

1. **Washer grasp missed, gives up** (about −470 pts). The goal is parsed correctly but the washer is never
   placed, and the episode runs to 1200 steps with 2–4 pts.
   - Seeds: `var_washer_over_bore_m24` s0, s6; `var_washer_over_bore_m30` s6; `var_bolt_through_washer`
     s1, s3 (neither goal met).
   - The policy log shows `retry 2: grasp of p*_washer_m33 missed` and then `giving up: grasp of
     p0_washer_m33 missed` (3×). Those lines carry no episode id, but the counts match these 5 episodes.
   - Seed 6 fails at both bore sizes, so it looks like a spawn layout the washer grasp can't handle.
2. **"head-down" is not read as standing** (−290 pts, also in 5ec253a).
   - `Place the bolt head-down in the tray.` parses to a plain tray goal. All three
     `var_bolt_m16/m24/m30_tray_standing` fail at seed 4 (about 3.7 pts each); the other phrasings ("standing
     on its head", "upright on its head", "Stand the bolt on its head") are 7/7.
   - `_STAND` in `policy/planner/instructions.py:158` matches `head down` but not `head-down`.
3. **"Cover the M24 hole with the washer." targets the M30 hole** (about −100 pts).
   - Parsed goal: `('p0_washer_m33', 'bore_m30', '')`. The named hole is dropped and the M33 washer's default
     bore is used instead. Seed: `var_washer_over_bore_m24` s5.
   - The same phrase passes on `var_washer_over_bore_m30` s5 only because the default happens to be right.
4. **"Insert the bolt through the washer into the hole that matches its size." drops the washer goal**
   (about −75 pts).
   - Parsed goal: only `('p1_bolt_m30x100', 'bore_m30', '')`. Seed: `var_bolt_through_washer` s5 (the
     other phrasings parse to washer→bore_m30, then bolt→bore_m30 on the washer).

Smaller costs that are not failures: bolt-into-hole tasks score 77–87 against about 100 for tray tasks
(insertion precision and step count), and the two-part fixture tasks score about 80.

### stanley (5ec253a + 9586bf1): 3105 pts lost, 26 failures (v3 fixes most of them)

- Washer over a bore, 0/16 (−1579 pts). v3 gets 12/16.
- `var_bolt_through_washer` 3/8 (−378) and `var_washer_on_bolt` s1, s2 (`Put the washer on the bolt.`, −193).
- Bolt+nut fixture tasks: the nut is never seated at seed 6 in 5 of the 7 fixture tasks (goals `[True,
  False]`, timeout), plus `bolt_and_nut_to_fixture` s1, s6. v3 gets 8/8 on every fixture task.
- "head-down" at seed 4 (as in v3, item 2) and `var_small_of_m24_m30_hole` s3.

### krishnan (a43552d + 7df28a1): KRISHNAN_LOST pts lost, KRISHNAN_FAILS failures

KRISHNAN_CATS

## Reproduce

```
# 1. Check the teammate's code out at the pinned commit (the image ships manifest.json + the listed dirs)
git fetch origin stanley/sim-data
git worktree add -f ~/rc-work/worktrees/stanley-v3 8ec1a9745f4fc08c635033f0b6315ffc48dd3663 --detach
# 2. Add or point an entry in POLICIES (modal_app/team_bench.py): code dirs, HF repo, HF revision, commit.
#    The container downloads the weights with huggingface_hub.snapshot_download(repo, revision) (public
#    repos, no token) into /tmp/weights/<name> and sets RC_WEIGHTS_DIR, then imports the manifest's
#    entry point with the teammate's own rc_sdk first on sys.path.
# 3. Run (ephemeral app, one container per --per tasks):
modal run modal_app/team_bench.py --policy stanley-v3 --tasks var_bolt_m24_tray_standing,var_washer_over_bore_m24 --seeds 4,5
modal run modal_app/team_bench.py --policy stanley-v3 --tasks all --seeds 0-7 --per 5   # the full bench
# 4. Report (rows: container stdout in the run log, plus ~/rc-work/logs/team_bench_<policy>.jsonl)
python3 scripts/team_bench_report.py stanley-v3 krishnan              # per-task table
python3 scripts/team_bench_report.py --failures stanley-v3 krishnan   # failures with seeds + instructions
```

`RC_TEAM_WORKTREES` changes the worktree root (default `~/rc-work/worktrees/<name>`), and `RC_BENCH_LOGS`
changes the report's log folder. Our variant specs are built first, then our `expert`/`datagen`/`rceval`
modules are dropped from `sys.modules`, so a teammate's packages with the same names import cleanly.
Cost of this bench: about $8 of Modal GPU time for 840 episodes (a full policy takes 5–25 min; most of
that is container start-up and weight loading).
