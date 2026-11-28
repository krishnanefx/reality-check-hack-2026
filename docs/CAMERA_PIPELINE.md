# Camera-only controller check

The fake-detector runs are **synthetic upper-bound estimates**, not judged scores or a real-detector
benchmark. The labels are simulator-derived, and the simulation does not enforce a policy response
budget in synthetic mode. Actual detector errors and latency can lower finish rates and scores.
The fake detector uses the simulator's RGB, instance and depth renders to project visible fixture
and part keypoints. It outputs only image coordinates, class/pose labels, confidences and optional
instance masks. Neither the estimator nor the instruction parser or controller gets the simulator's
part IDs, task goals, poses, depth, or camera calibration. The simulator scores the resulting actions.

## Run

With Python 3.12 and the [public practice kit](https://github.com/lucasucal/reality-check-contestants)
checked out next to this repository:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install mujoco==4.0.1 numpy==2.4.6 pillow==13.0.0 scipy opencv-python-headless pytest
PYTHONPATH=../reality-check-contestants/engine MUJOCO_GL=egl \
  .venv/bin/python -m tools.eval_camera_policy --seeds 0-3 --levels clean,mild,medium,severe
.venv/bin/python -m pytest -q tests
```

Use `MUJOCO_GL=cgl` on macOS. The default is both public tasks, profile `public`, and up to 1,200
steps per repetition. `--tasks all` includes the repo's custom task packs; specify an individual
pack with e.g. `--tasks x_largest_nut,hx/hx_nut_to_tray`. Each JSON row includes the resolved plan,
whether the fixture fit was valid, the engine's finished flag and any protective stop. Synthetic
rows also include live scene refreshes, total detector batches (including the goal image batch),
and scene compute excluding simulator rendering. The table
counts only engine-confirmed finishes; partially placed tasks are not successes.

The presets are synthetic stress tests, not measured detector error rates. They apply Gaussian pixel
jitter, keypoint drops/outliers, instance misses, neighboring-size class swaps, pose-label confusion,
false detections, and log-normal keypoint scale error (which biases inferred size/depth). Clean uses
exact visible keypoints, not x-ray observations. Use `--noise '{"sigma": 2.5, "miss": 0.12, "scale": 0.06}'`
to override preset values. Real scene clutter is also detected when visible; simulated hallucinations
are sampled separately. Geometry in this check uses keypoints, not the optional masks.

## Public practice results

Engine-confirmed finishes, seeds 0–3, with a 1,200-step limit. Each cell compares
`4282e8d` with the pipeline rebased onto `perception` at `c28f6d8`:

| Task | Clean | Mild | Medium | Severe |
| --- | ---: | ---: | ---: | ---: |
| `bolt_to_tray` | 3/4 → 3/4 | 3/4 → 3/4 | 4/4 → 4/4 | 4/4 → 4/4 |
| `bolt_and_nut_to_fixture` | 4/4 → 4/4 | 3/4 → 3/4 | 2/4 → 4/4 | 0/4 → 2/4 |

Tray seed 0 still fails at clean and mild. On the fixture task, seed 1 seats neither part at
mild and only the nut at severe; seed 3 seats neither part at severe. Medium seed 2 now selects
both fixture seats and finishes.

## Detector boundary

Implement `policy.camera_scene.Detector.detect(frame)` to return camera-keyed
`policy.geometry.Detection` lists from RGB images. `CameraScene` uses measured joints for the live
wrist view; goal images have no joint reading, so their geometry uses the side cameras calibrated
from the start observation. The parser sees only the reconstructed parts/seats, goal picture
estimates, and the instruction. The controller receives its existing `SceneState` interface.
Observation updates track part identities, refresh an initially incomplete plan or fixture fit,
and use the hand pose as an association prior, not a synthetic measurement of a grasped part.

## Submission entry point

`manifest.json` points to `policy.expert_policy:ExpertPolicy`, which uses the camera pipeline
without `RC_ORACLE_URL`. The oracle remains available only when explicitly configured for local
practice. The policy loads `arm/arm.mjb` and `perception/{config.json,model.safetensors}` from the
mounted weights directory. The branch includes the detector team's `policy/detector.py`; no
weights are fetched at runtime. Missing weights fail startup rather than falling back to hold
mode. The SDK test exercises the manifest's `/act` path with a test detector implementing the
same RGB API.

## Action timing

The fake-detector runner measures compute between simulated actions, excluding simulation steps
and ground-truth rendering/label capture. This measures synthetic detection, geometry and controller
work, not learned detector inference, JPEG decoding or HTTP.

Across the 32 rows, median and maximum cumulative synthetic compute fell from 10.53 s and
55.83 s to 5.56 s and 12.74 s. Detector batches ranged from 10 to 74 (median 22). These
totals do not establish that the manifest policy can meet its watchdog: 25 synthetic rows
included an action over 1 s and the largest action took 9.55 s in the parallel sweep.
The manifest policy preserves the 55 s cumulative watchdog and its 1 s per-action timeout.

With the trained snapshot available, start the manifest policy and run the HTTP benchmark in a
second shell:

```sh
env -u RC_ORACLE_URL RC_WEIGHTS_DIR=/path/to/snapshot PYTHONPATH=rc_sdk:. \
  .venv/bin/python -m rc_sdk
PYTHONPATH=../reality-check-contestants/engine MUJOCO_GL=egl \
  .venv/bin/python -m tools.eval_camera_policy --policy-url http://127.0.0.1:8080 --step-timing
```

The HTTP mode uses engine JPEG observations, measures complete `/act` round trips (including JPEG
decoding and inference) and cuts off actions when the cumulative budget runs out. Both modes
report the total, p50, p95 and slowest action, and `--step-timing` adds every latency. The default
`--act-budget 60` follows the team's planning target; set it to 90 for the published practice
runner's limit. HTTP results depend on the inference hardware and the loaded snapshot.

## Integration findings

- The start-scene geometry assumes table contact. Reusing that fit after a grasp kept flat parts
  at table height and could leave a lifted part outside the search gate. The live path fits
  height from multiple views. It re-detects after every completed motion phase and at grip
  transitions, so subsequent decisions use the newest observations rather than the start scene.
- With only nearby fixture keypoints, the fixture estimator had no valid RANSAC baseline and
  attempted to refine a nonexistent pose. It now reports an invalid fit and returns the existing
  nominal fallback. A goal image also can no longer give the controller a stack reference to a
  part missing from the start scene.
- The goal-image estimates sometimes disagree with the fixture-task instruction even in clean
  mode (e.g. a bolt in a bore inferred as in the tray). The existing parser retained the
  high-confidence text plan in those cases. The goal-image geometry is not a verified substitute
  for the instruction.
- In the original run, clean `bolt_and_nut_to_fixture` seed 0 spent the remaining steps on a
  post-turn correction, including with the true-state oracle. This branch uses the merged
  controller-skills relay, insertion approach search and bounded move recovery.
- In clean seed 2, the original tracker lost the nut after a relay released it about 25 cm from
  its previous pose. A stale track can now jump outside its local search region when unused
  exact-class detections support the new pose from multiple cameras. Ambiguous same-class
  re-identifications are deferred rather than guessed.
- The camera planner continues sampling after its opening retry window while the plan is empty
  or incomplete. A consistent two-side fit can replace the nominal fixture, and a later valid
  wrist fit can refine its seats. The goal-scene fit is cached and late discovery refits require
  evidence across views.
