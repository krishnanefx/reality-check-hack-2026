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
| stanley (5ec253a) | 280 | 245 | 81.0 (14/16) | 77.5 | 0 | 0 |
| krishnan | 280 | 175 | 82.7 (14/16) | 56.8 | 7 | 0 |

## Per task (success/8, mean score, worst step count)

```
task                             expert             stanley-v3                stanley               krishnan
bolt_and_nut_to_fixture             94%       8/8  82.3  967st       6/8  62.4 1200st       6/8  61.9 1200st
bolt_to_tray                       100%       8/8 104.5  164st       8/8  99.6  348st       8/8 103.4  174st
var_bolt_m16_hole                  100%       8/8  85.6  559st       8/8  84.8  709st       6/8  66.0 1200st
var_bolt_m16_nut_m24_fixture        94%       8/8  78.8  949st       7/8  70.4 1200st       1/8  16.4 1200st
var_bolt_m16_nut_m36_fixture        91%       8/8  82.2  945st       6/8  60.3 1200st       5/8  53.6 1200st
var_bolt_m16_tray                   94%       8/8 104.4  171st       8/8 100.6  229st       8/8 102.0  328st
var_bolt_m16_tray_standing           6%       7/8  89.9 1200st       7/8  86.4 1200st       6/8  72.1 1200st
var_bolt_m24_hole                  100%       8/8  86.3  563st       8/8  83.9  726st       6/8  65.2 1200st
var_bolt_m24_nut_m24_fixture       100%       8/8  80.0  998st       7/8  70.3 1200st       1/8  15.3 1200st
var_bolt_m24_nut_m30_fixture       100%       8/8  78.7  991st       7/8  69.7 1200st       4/8  43.7 1200st
var_bolt_m24_nut_m36_fixture       100%       8/8  80.9 1001st       7/8  70.8 1200st       5/8  50.9 1200st
var_bolt_m24_tray                  100%       8/8 104.0  173st       8/8 100.4  246st       8/8 101.3  510st
var_bolt_m24_tray_standing          12%       7/8  90.0 1200st       7/8  86.4 1200st       8/8  94.3  405st
var_bolt_m30_hole                  100%       8/8  78.6  555st       8/8  78.4  705st       6/8  59.1 1200st
var_bolt_m30_nut_m24_fixture        97%       8/8  78.4  933st       8/8  76.9 1179st       0/8   5.9 1200st
var_bolt_m30_nut_m30_fixture        97%       8/8  80.1  928st       8/8  77.9 1176st       1/8  13.3 1200st
var_bolt_m30_nut_m36_fixture        97%       8/8  82.3  929st       8/8  75.9 1175st       2/8  23.5 1200st
var_bolt_m30_tray                  100%       8/8 103.8  178st       8/8 100.2  232st       8/8 103.4  178st
var_bolt_m30_tray_standing          34%       7/8  90.0 1200st       7/8  86.4 1200st       8/8  99.3  287st
var_bolt_through_washer             88%       5/8  49.1 1200st       3/8  31.5 1200st       6/8  58.7 1200st
var_large_of_m16_m24_hole          100%       8/8  87.0  564st       8/8  83.4  727st       8/8  88.7  513st
var_large_of_m16_m30_hole          100%       8/8  77.4  555st       8/8  83.4  704st       5/8  56.9 1200st
var_nut_m24_nut_m30_pockets        100%       8/8  89.3  649st       8/8  85.2  849st       1/8  10.8 1200st
var_nut_m24_nut_m36_pockets        100%       8/8  88.7  646st       8/8  85.9  844st       1/8  11.2 1200st
var_nut_m24_pocket                 100%       8/8  96.6  524st       8/8  93.3  695st       1/8  11.5 1200st
var_nut_m24_tray                   100%       8/8 103.9  180st       8/8  98.3  260st       6/8  76.7 1200st
var_nut_m30_nut_m36_pockets        100%       8/8  89.7  647st       8/8  86.2  892st       5/8  51.8 1200st
var_nut_m30_pocket                 100%       8/8  98.9  522st       8/8  93.0  689st       4/8  43.6 1200st
var_nut_m30_tray                   100%       8/8 103.9  184st       8/8  98.4  261st       6/8  76.5 1200st
var_nut_m36_pocket                 100%       8/8  96.9  719st       8/8  93.5  687st       4/8  46.2 1200st
var_nut_m36_tray                   100%       8/8 103.8  187st       8/8  98.4  270st       7/8  88.0 1200st
var_small_of_m24_m30_hole          100%       8/8  86.5  592st       7/8  73.8 1200st       8/8  85.6  590st
var_washer_on_bolt                  88%       8/8  96.0  134st       6/8  73.0 1200st       6/8  59.9 1200st
var_washer_over_bore_m24           100%       5/8  63.9 1200st       0/8   0.0 1200st       5/8  61.4 1200st
var_washer_over_bore_m30           100%       7/8  85.6 1200st       0/8   0.0 1200st       5/8  60.0 1200st
```

## Failure categories, ranked by points lost

"Points lost" for a failed seed is the mean score of successful episodes of that task (across the three
policies) minus the failed score, summed over seeds. To reproduce a failure, run
`--tasks <task> --seeds <seed>` (see "Reproduce").

### stanley-v3 (8ec1a97 + 28fbe25): 896 pts lost, 10 of 280 failures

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

### stanley (5ec253a + 9586bf1): 3088 pts lost, 35 failures (v3 fixes most of them)

- Washer over a bore, 0/16 (−1579 pts). v3 gets 12/16.
- `var_bolt_through_washer` 3/8 (−378) and `var_washer_on_bolt` s1, s2 (`Put the washer on the bolt.`, −193).
- Bolt+nut fixture tasks: the nut is never seated at seed 6 in 5 of the 8 fixture variants (goals `[True,
  False]`, timeout), plus `var_bolt_m16_nut_m36_fixture` s0 and `bolt_and_nut_to_fixture` s1, s6. v3 gets
  8/8 on every fixture task.
- "head-down" at seed 4 (as in v3, item 2) and `var_small_of_m24_m30_hole` s3.

### krishnan (a43552d + 7df28a1): 8637 pts lost, 105 failures

1. **Nut never seated in a hex pocket** (about −6,300 pts, 73% of the loss). Every one of these runs to
   the 1200-step limit, with 0–10 pts.
   - Single-nut pockets: `var_nut_m24_pocket` fails s0, s2–s7 (1/8); `var_nut_m30_pocket` fails s0–s3;
     `var_nut_m36_pocket` fails s1–s3 and s6 (s6 is a pstop).
   - Two-nut pockets: `var_nut_m24_nut_m36_pockets` and `var_nut_m24_nut_m30_pockets` fail s0–s2 and
     s4–s7; `var_nut_m30_nut_m36_pockets` fails s0, s1, s3.
   - The nut half of every bolt+nut fixture variant: goals `[True, False]` on most seeds.
     `var_bolt_m30_nut_m24_fixture` is 0/8; `var_bolt_m24_nut_m24_fixture` and
     `var_bolt_m16_nut_m24_fixture` fail every seed except s3.
   - Nut-to-tray works on most seeds, so the failure is pocket insertion, not the grasp.
2. **Protective stops, 7.**
   - TCP speed 0.60–0.64 m/s (4): `bolt_and_nut_to_fixture` s6 at step 149; `var_nut_m36_pocket` s6 at step
     204; `var_large_of_m16_m30_hole` s4 at step 264; `var_bolt_m30_nut_m24_fixture` s4 at step 398.
   - Front plane of the safety box, x = 0.95 (2): `var_large_of_m16_m30_hole` s6 at step 313;
     `var_bolt_m30_nut_m30_fixture` s6 at step 309.
   - J3 = −160.0° (1): `var_nut_m24_nut_m30_pockets` s2 at step 248.
3. **"Lay the washer on the M24/M30 hole, centred." burns about 45 s of act time and times out** (−588
   pts).
   - Fails on `var_washer_over_bore_m24` and `_m30`, seeds s3, s4, s6: every seed with that phrase, and only
     those seeds. The other washer phrasings pass in about 1 s of act time.
4. **Seeds 1 and 6 fail across simple tasks with little act time** (about −1,000 pts). The phrasing or the
   spawn layout at these two seeds is the suspect; to test, re-run them with the oracle source.
   - Bolt into hole, all 3 sizes, s1 (`Place the bolt in its matching hole.`) and s6 (`Insert the bolt into
     its hole.`): 0 pts, 1.2–2.8 s of act time.
   - Nut to tray: s1 (`Carry the nut over to the tray.`) fails at all 3 sizes; s6 (`Place the nut in the
     tray.`) fails at M24 and M30.
5. Smaller: `var_bolt_m16_tray_standing` s0, s6; `var_washer_on_bolt` s2, s7; `var_bolt_through_washer`
   s3, s4.

This matches yubo-devin's judged hidden-task check of a43552d (37.59, weakest on nut tasks). Stanley v3
is ahead on every variant category.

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
