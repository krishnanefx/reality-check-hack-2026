# Camera-only controller check

This is an **in-process practice simulation**, not a judged submission or a real-detector benchmark.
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
whether the fixture fit was valid, the engine's finished flag and any protective stop. The table
counts only engine-confirmed finishes; partially placed tasks are not successes.

The presets are synthetic stress tests, not measured detector error rates. They apply Gaussian pixel
jitter, keypoint drops/outliers, instance misses, neighboring-size class swaps, pose-label confusion,
false detections, and log-normal keypoint scale error (which biases inferred size/depth). Clean uses
exact visible keypoints, not x-ray observations. Use `--noise '{"sigma": 2.5, "miss": 0.12, "scale": 0.06}'`
to override preset values. Real scene clutter is also detected when visible; simulated hallucinations
are sampled separately. Geometry in this check uses keypoints, not the optional masks.

## Public practice results

Engine-confirmed finishes, seeds 0–3, with a 1,200-step limit:

| Task | Clean | Mild | Medium | Severe |
| --- | ---: | ---: | ---: | ---: |
| `bolt_to_tray` | 4/4 (100%) | 3/4 (75%) | 4/4 (100%) | 2/4 (50%) |
| `bolt_and_nut_to_fixture` | 1/4 (25%) | 0/4 (0%) | 1/4 (25%) | 0/4 (0%) |

## Detector boundary

Implement `policy.camera_scene.Detector.detect(frame)` to return camera-keyed
`policy.geometry.Detection` lists from RGB images. `CameraScene` uses measured joints for the live
wrist view; goal images have no joint reading, so their geometry uses the side cameras calibrated
from the start observation. The parser sees only the reconstructed parts/seats, goal picture
estimates, and the instruction. The controller receives its existing `SceneState` interface.
Observation updates keep the start-of-episode identities and fixture estimate, and the hand pose
is an association prior, not a synthetic measurement of a grasped part.

## Submission entry point

`manifest.json` points to `policy.expert_policy:ExpertPolicy`, which uses the camera pipeline
without `RC_ORACLE_URL`. The oracle remains available only when explicitly configured for local
practice. The policy needs `arm/arm.mjb` in the mounted weights directory. To act on the RGB images,
it also needs the detector team's `policy/detector.py` and `perception/{config.json,model.safetensors}`
in that weights directory. Without the detector code or weights, it loads but holds position;
the simulator-only detector is not available in the submission. The SDK test exercises the
manifest's `/act` path with a test detector implementing the same RGB API.

## Integration findings

- The start-scene geometry assumes table contact. Reusing that fit after a grasp kept flat parts
  at table height and could leave a lifted part outside the search gate. The live path fits
  height from multiple views and refreshes at grip transitions to seed association before a lift.
- With only nearby fixture keypoints, the fixture estimator had no valid RANSAC baseline and
  attempted to refine a nonexistent pose. It now reports an invalid fit and returns the existing
  nominal fallback. A goal image also can no longer give the controller a stack reference to a
  part missing from the start scene.
- The goal-image estimates sometimes disagree with the fixture-task instruction even in clean
  mode (e.g. a bolt in a bore inferred as in the tray). The existing parser retained the
  high-confidence text plan in those cases. The goal-image geometry is not a verified substitute
  for the instruction.
- Clean `bolt_and_nut_to_fixture` seed 0 ran out of steps in the controller's first post-turn
  orientation correction, including with the true-state oracle. In clean seed 2, the camera
  run seated the bolt but lost the nut after a relay released it about 25 cm from its previous
  pose. Without a consistent multi-view observation the tracker kept the old pose and the
  controller retried there; the oracle completed seed 2. Reacquisition after large unobserved
  motion and the controller's insertion/relay behavior remain limitations.
