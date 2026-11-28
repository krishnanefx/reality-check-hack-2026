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

The smoke test runs only the default controller, in-process. The Modal app runs the same headless rollout
function on CPU workers, using the kit's dependencies (including MuJoCo 4.0.1) and uploading its engine
source/assets to the authenticated workspace, not to Git. The judged `rc-policy-v13` runtime is not needed:
this benchmark uses the in-process practice engine, not the evaluated policy's HTTP server.

The default search tests 24 configurations (including defaults) on tuning seeds 0–5 per task, then compares
only the tuning winner and defaults on fresh held-out seeds 30–53. Use `--holdout-seed-start` to select a
different start, at or after the tuning seed count, and `--holdout-seeds` to change the count. Ties against defaults
favor defaults. With the 13 bundled tasks this is 1,872 tuning episodes and up to 624 held-out episodes,
with at most 100 one-CPU containers. The search uses the public tasks and the team's proxy tasks with the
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

## First sweep

[Modal run](https://modal.com/apps/krish-adaik/main/ap-xHOxqpOhKlfAvLdX6GKj8M)
tested the original defaults at commit `9544d82`. On held-out seeds 6–29, the selected
configuration finished **192/312 (61.5%)** versus **181/312 (58.0%)** for the original
defaults: **+3.5 percentage points** (paired 95% CI **+1.3 to +5.8 pp**). It finished
one fewer episode each on the standing-bolt tray and washer-on-bolt proxy tasks, but
improved overall and on both public tasks, so its parameters became the defaults.
To reproduce this comparison, run `modal run -m tools.controller_search::main` from the
original commit `9544d82`, which defaults to holdout seeds 6–29. On the updated branch,
`--holdout-seed-start 6 --holdout-seeds 24` explicitly replays those historical
seeds against the newly tuned defaults; do not use that replay as fresh validation.
