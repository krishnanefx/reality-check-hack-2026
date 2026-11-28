# Controller parameter search

Use Python 3.12 and the official [Reality Check contestant pack](https://github.com/lucasucal/reality-check-contestants).
Run from this repository's root, with `RC_KIT_ENGINE` pointing to the pack's `engine` directory:

```sh
export RC_KIT_ENGINE=/absolute/path/to/reality-check-contestants/engine
python -m pip install mujoco==4.0.1 numpy==2.4.6 pillow==13.0.0
OPENBLAS_NUM_THREADS=1 MUJOCO_GL=disable python -m tools.controller_search --seeds 3 --output runs/controller-smoke.json
python -m pip install modal
modal app list
modal run -m tools.controller_search_modal::main --output runs/controller-search.json
```

The smoke test runs only the default controller, in-process, without Modal installed. The Modal app runs the same headless rollout
function on CPU workers, using the kit's dependencies (including MuJoCo 4.0.1) and uploading its engine
source/assets to the authenticated workspace, not to Git. The judged `rc-policy-v13` runtime is not needed:
this benchmark uses the in-process practice engine, not the evaluated policy's HTTP server.

The default search tests 24 configurations (including defaults) on tuning seeds 0–5 per task, then compares
only the tuning winner and defaults on fresh held-out seeds 150–173. The previous default, 30–53,
was already used before the controller-skills merge. Use `--holdout-seed-start` to select an unused range
at or after the tuning seed count and `--holdout-seeds` to change the count. Ties against defaults favor
defaults. With the 13 bundled tasks this is 1,872 tuning episodes and up to 624 held-out episodes.
Run one Modal search or comparison at a time; the rollout function caps each app at 60 one-CPU containers.
The search uses the public tasks and the team's proxy tasks with the
team's wider `eval` variation profile, not the event's hidden tasks. Override task selection with
`--tasks bolt_to_tray,bolt_and_nut_to_fixture` or use the practice profile with
`--variation-profile public` on Modal (`--profile public` locally).

Candidates see the same deterministic pose-noise sequence for each task, seed and part. The modeled observation
error combines a static position/orientation bias (3 mm XY, 2 mm Z and 3° per rotation-vector component, one
standard deviation) and interpolated jitter (2 mm XY, 1 mm Z and 2°, changing anchors every five steps).
These are proxy assumptions, not detector measurements. The benchmark does not model dropouts, wrong
identities, fixture-pose error or image processing. `--noise-scale 0` disables pose noise.

The search ranks candidates by mean official engine score, with finish rate as the tiebreaker. The engine
includes the speed bonus and placement quality on success and partial credit on failure; see
[CHALLENGE.md](../CHALLENGE.md). The JSON reports finish rate, score, quality, steps and timing overall
and per task. Steps and timings include mean, p95 and maximum. The overall results weight these 13
practice/proxy tasks equally, not as a competition leaderboard prediction. The score gain must have a
positive seed-clustered paired 95% interval and the measured finish rate must not drop before the search
recommends an update. Check timing and per-task regressions before applying it.

End-to-end rollout time includes engine setup and stepping. The separately reported controller time
subtracts time spent in the engine's step function. Neither number measures the judged 60 s cumulative
`/act` latency budget: this benchmark omits the image detector, transport, and response serialization.
Step count is also the number of action requests a one-action-per-call policy would make; the simulated
episode limit is 1,200 steps at 20 Hz, separate from the wall-clock `/act` budget.

## Historical sweep (before controller-skills)

[Modal run](https://modal.com/apps/krish-adaik/main/ap-xHOxqpOhKlfAvLdX6GKj8M)
tested the original defaults at commit `9544d82`. On held-out seeds 6–29, the selected
configuration finished **192/312 (61.5%)** versus **181/312 (58.0%)** for the original
defaults: **+3.5 percentage points** (paired 95% CI **+1.3 to +5.8 pp**). It finished
one fewer episode each on the standing-bolt tray and washer-on-bolt proxy tasks, but
improved overall and on both public tasks. Those settings were applied before controller-skills
merged; the old result does not validate them on the merged controller.
To reproduce this comparison, run `modal run -m tools.controller_search::main` from the
original commit `9544d82`, which defaults to holdout seeds 6–29. On the updated branch,
`--holdout-seed-start 6 --holdout-seeds 24` explicitly replays those historical
seeds with today's controller and score-based ranking; it is not a reproduction of the old result
or fresh validation.

## Search after controller-skills merged

The baseline is `origin/perception` after the controller-skills merge (`fae5f53`). The subsequent watchdog,
image dry-run and submission audit merges do not change the controller or simulation code used by these runs.
The [Modal sweep](https://modal.com/apps/krish-adaik/main/ap-MRillxdVvLKurRqcgqokvo)
completed 2,496 episodes in 115.31 s end to end under the previous 100-worker cap:

```sh
modal run -m tools.controller_search_modal::main --holdout-seed-start 78 --output runs/controller-search.json
```

On tuning seeds 0–5, candidate 10 scored 68.94 vs 64.27 for baseline. It used washer grasp height
42 mm, pad floor 41 mm, lift height 190 mm, bolt release clearance 10 mm and held rotation 0.024
rad/step. Its vertical depth, tray shank fraction and translation speed matched the baseline.

On fresh held-out seeds 78–101, candidate 10 gained **1.72 points** (paired 95% CI **−0.88 to +4.30**)
and **2.24 percentage points** in finish rate (paired CI **−0.96 to +5.45 pp**). Neither gain was statistically
clear. The fixture task's mean score fell by 0.79 and mean steps rose by 15.2. Overall, mean steps
changed by −2.90 (paired CI −28.85 to +23.12), total seconds by −0.06 (−0.21 to +0.08), and
controller-only seconds by +0.004 (−0.018 to +0.024). Both configs had p95 and maximum step counts of
1,200. The baseline and this candidate's overall finish rates have Wilson 95% intervals of
74.0–83.0% and 76.4–85.0%, respectively.

Each cell below shows baseline → candidate 10. Quality is averaged over all episodes, including failures.

| Task | Finished | Mean score | Mean quality | Mean steps | Mean s/episode |
|---|---:|---:|---:|---:|---:|
| **Overall (312 per config)** | **246 → 253** | **68.93 → 70.65** | **0.534 → 0.550** | **556.1 → 553.2** | **3.17 → 3.11** |
| `bolt_to_tray` | 23 → 23 | 98.88 → 99.12 | 0.958 → 0.958 | 214.2 → 213.8 | 1.18 → 1.15 |
| `bolt_and_nut_to_fixture` | 17 → 17 | 57.41 → 56.62 | 0.417 → 0.380 | 725.8 → 741.0 | 5.01 → 4.98 |
| `x_bolt_m24_hole` | 23 → 23 | 80.01 → 82.41 | 0.559 → 0.682 | 395.3 → 410.0 | 2.01 → 2.07 |
| `x_bolt_m30_hole` | 22 → 23 | 76.18 → 78.81 | 0.544 → 0.529 | 434.8 → 416.3 | 2.99 → 2.81 |
| `x_bolt_standing_tray` | 23 → 24 | 94.08 → 96.80 | 0.958 → 0.989 | 286.3 → 262.9 | 1.36 → 1.30 |
| `x_bolt_through_washer` | 12 → 15 | 39.51 → 48.77 | 0.194 → 0.253 | 870.0 → 808.6 | 4.87 → 4.68 |
| `x_far_side` | 22 → 23 | 75.39 → 78.46 | 0.525 → 0.567 | 475.9 → 456.1 | 2.12 → 2.09 |
| `x_largest_nut` | 24 → 24 | 92.81 → 94.54 | 0.665 → 0.705 | 157.7 → 153.3 | 0.73 → 0.69 |
| `x_sort_all` | 15 → 17 | 50.02 → 54.96 | 0.356 → 0.357 | 957.4 → 947.2 | 7.00 → 6.94 |
| `x_three_nuts` | 21 → 22 | 66.86 → 70.04 | 0.383 → 0.440 | 727.7 → 745.5 | 4.63 → 4.56 |
| `x_two_to_tray` | 20 → 19 | 75.77 → 73.43 | 0.833 → 0.792 | 569.1 → 577.7 | 2.29 → 2.45 |
| `x_washer_on_bolt` | 12 → 10 | 43.20 → 37.29 | 0.256 → 0.247 | 717.4 → 801.9 | 3.44 → 3.60 |
| `x_washer_on_hole` | 12 → 13 | 45.94 → 47.25 | 0.289 → 0.247 | 697.2 → 656.9 | 3.59 → 3.14 |

Each task has 24 episodes per config. The JSON contains the full paired intervals and p95/max metrics.

### Boundary checks and clean/public checks

On eval-noisy seeds 102–125 we tested the [historically tuned values](https://modal.com/apps/krish-adaik/main/ap-BKQagbXvkX0iCWdrDxFu63)
and [candidate 10's values](https://modal.com/apps/krish-adaik/main/ap-fYr8Rp3acRw5A7lz0LfCMX)
one at a time against the controller-skills baseline. The washer range was expanded around the merged
40 mm default (28–44 mm). The table shows the tested value and its paired score difference (95% CI).

| Parameter | Historical value alone: score Δ [95% CI] | Candidate 10 value alone: score Δ [95% CI] |
|---|---:|---:|
| Vertical depth | 22 mm: +0.03 [−1.17, +1.25] | Unchanged |
| Tray shank fraction | 0.24: −0.49 [−1.68, +0.67] | Unchanged |
| Washer grasp height | 27 mm: +1.61 [−1.15, +4.32] | 42 mm: +0.55 [−1.21, +2.29] |
| Pad floor | 41 mm: +0.55 [−1.72, +2.62] | 41 mm: +0.11 [−2.09, +2.15] |
| Lift height | Unchanged | 190 mm: +0.24 [−2.38, +2.92] |
| Bolt release clearance | 10 mm: +0.50 [−0.90, +1.93] | 10 mm: −0.75 [−2.03, +0.54] |
| Translation per step | 10 mm: +2.77 [−1.42, +7.04] | Unchanged |
| Held rotation per step | 0.018 rad: −0.79 [−2.56, +0.88] | 0.024 rad: −0.65 [−1.87, +0.50] |
| Full configuration | +1.20 [−2.29, +4.74] | +1.67 [−1.79, +5.22] |

No single change showed a clear overall score gain. The previous 0.018 rad/step rotation setting
added 20.9 steps (paired 95% CI +7.0 to +34.2) and 0.027 controller seconds (+0.004 to +0.048)
per episode when tested alone. The historical full config added 25.7 steps on average on eval-noisy,
and 36–53 steps on average in the three clean/public comparisons.

On seeds 126–149, we independently paired [candidate 10](https://modal.com/apps/krish-adaik/main/ap-nZcQIeicUUFr6o4nqcaMHy)
and the [historical configuration](https://modal.com/apps/krish-adaik/main/ap-YyFZTOs8wruAke0umivC7r)
against their own baseline rollouts. Each row covers all 13 tasks (312 episodes per config). Differences
are contender minus its within-app baseline; the repeated baselines differed in 2–3 finish outcomes
out of 312 per condition, so do not subtract across apps.

| Condition | Contender | Baseline → contender finished | Baseline → contender score | Score Δ [paired 95% CI] | Mean steps Δ |
|---|---|---:|---:|---:|---:|
| Eval, clean | Candidate 10 | 286 → 294 | 81.77 → 84.67 | +2.90 [+0.88, +5.16] | −9.5 |
| Public, noisy | Candidate 10 | 251 → 250 | 69.77 → 69.48 | −0.29 [−3.71, +3.38] | +19.5 |
| Public, clean | Candidate 10 | 294 → 294 | 84.51 → 85.08 | +0.57 [−1.39, +2.45] | +16.2 |
| Eval, clean | Historical | 287 → 296 | 82.11 → 82.71 | +0.60 [−1.56, +2.98] | +36.2 |
| Public, noisy | Historical | 251 → 254 | 69.53 → 69.60 | +0.07 [−3.70, +3.80] | +52.5 |
| Public, clean | Historical | 293 → 301 | 84.11 → 84.25 | +0.15 [−2.00, +2.33] | +41.8 |

Under public-clean, candidate 10 improved the fixture task (20/24 → 22/24; 70.17 → 78.93)
but regressed on `bolt_to_tray` (24/24 → 20/24; 103.56 → 86.93, paired score CI −33.72 to −3.79).

To reproduce, start with a JSON file containing a `"baseline": {}` entry and one named entry per
contender, mapping the `ControllerParams` field names to overrides. Use the table values in SI units
(one override per entry for an ablation, all applicable overrides in one entry for the full config).
Use the commands one at a time:

```sh
modal run -m tools.controller_search_modal::compare --configs runs/ablation.json \
  --seed-start 102 --seed-count 24 --output runs/ablation-report.json
modal run -m tools.controller_search_modal::compare --configs runs/full-config.json \
  --seed-start 126 --seed-count 24 --conditions eval-clean,public-noisy,public-clean \
  --output runs/robustness-report.json
```

**Final decision: keep the merged controller-skills defaults, including 12 mm/step translation and
0.030 rad/step held rotation.** The holdout did not establish a reliable gain under detector-like
noise, and the clean/public checks exposed tradeoffs. These runs do not measure the judged HTTP
latency or validate on the real arm.
