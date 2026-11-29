# botanical mews: perception + scripted planner for Reality Check

Team **botanical mews**'s entry for Reality Check, the robotics hackathon run by AI Engine in London, 28-29 November 2026.

A UR12e arm with a Robotiq 2F-140 gripper has to put fasteners (bolts, nuts, washers) where a text instruction says, using three cameras. Our policy pairs a learned **keypoint perception network** with a **scripted planner**:
- the network tells the planner where everything is;
- the planner decides how to pick, carry and place each part, and plans every motion on a model of the robot.

- **Best official simulation score:** 99.21, run #403, commit `32acea7`, 29 Nov.
  - Public tasks: tray 109.95, fixture 90.03.
  - Hidden tasks H1-H4: 92.79 / 106.58 / 104.38 / 92.08.
- **Model weights:** [huggingface.co/Stanleyhoo1/rc-scripted](https://huggingface.co/Stanleyhoo1/rc-scripted), revision `976dad6570f98183ce76411530520d5a1fc3dfcf`.
- **Entry point:** `manifest.json` → `policy.scripted_policy:RCScriptedPolicy` (contract v0, schema 3).

## How it works

```
cameras (wrist, left, right) + instruction + joint state
        |
        v
policy/perception      keypoint net per image (timm backbone + FPN, CenterNet-style heads)
  estimator.py         -> fixture pose and every part: kind, size, 3D pose, state
                          (bolt lying / standing, nut flat / on edge)
                          side-camera jitter is solved jointly with the fixture from 16 fixture keypoints;
                          parts are back-projected from every view and fused by least squares;
                          the wrist camera refines the estimate mid-episode
                       + a real-vs-sim image classifier that switches on real-cell mode
        |
        v
policy/planner         instructions.py: text -> goals ("the smaller bolt", "the matching hex pocket", ...)
                       world.py: a policy-side model of the scene built from the perception estimate,
                          the robot's kinematics and the fixture geometry
        |
        v
datagen/expert.py      the scripted expert: grasp choice per part and pose, topple / regrasp recoveries,
                          inverse kinematics on the robot model, timing;
                          emits 20 Hz joint deltas in chunks of up to 16
        |
        v
policy/safety.py       every delta is checked against the real arm's protective-stop limits
                          (safety box, J1/J3 ranges, flange speed capped at 0.45 m/s against the 0.6 m/s stop)
```

**Why this design:**
- **Finishing is what scores.** A finished repetition scores 70 plus a precision-and-speed bonus. An unfinished one scores far less. A planner with recovery moves finishes much more reliably than an end-to-end learned policy we could train in a day and a half.
- **A narrow learning problem.** The network only has to locate parts and the fixture. It trains on images we render from the simulator, with exact labels.
- **One code path for sim and the real arm.** Perception decides from the images whether it is on the real cell. Every sim-only speed-up switches off there.

We started with learned policies (SmolVLA and pi0.5 on Modal; `policy/smolvla_policy.py`, `policy/pi05_policy.py`, `training/`). On day 1 we moved to perception + planner. That code is still in the repo but is not used by the submission.

## Perception

- **Model** (`policy/perception/model.py`): heatmaps for 13 part classes, bolt head and tip, and 16 fixture keypoints. Regression heads give sub-pixel offsets, world height, bolt direction, nut and part yaw, and part-state logits. Input is 640x384.
- **Training data** (`perception/gen_data.py`): rendered from the engine with privileged labels, across rooms and lighting. It covers step-0 views from all three cameras plus wrist "hover" views above parts and seats.
- **Training** (`perception/train.py`, `perception/modal_train.py`): runs on Modal.
- **Real vs sim** (`perception/modal_domain.py`): a MobileNetV3-small classifier trained on real frames from `w3joe/reality-check-dataset` and on our renders.
  - The cell counts as real unless at least two cameras vote sim with confidence above 0.95.
  - Real-cell mode keeps the fixture at its nominal pose and uses the side cameras only. The real wrist camera sits about 5 cm from its sim pose.

## Sim to real

- **Gripper scale.** The real 2F-140 reports its opening on a different scale from the sim. Our readings from the real dataset:
  - closed on nothing: 0.009 real vs 0.07 sim;
  - M30 shank: 0.203 vs 0.255;
  - M30 nut: 0.308 vs 0.357.

  Sim-tuned "is it held?" thresholds therefore misjudge real grasps. We emulated real readings 0.5 mm low in a forced-real test: the old code finished 0 of 13 fixture runs, and real-cell thresholds plus a command map finished 13 of 13.
- **Real/sim decision.** We tested real start frames under brightness and missing-camera perturbations:
  - our first rule misread real as sim in 646 of 2,250 trials;
  - the shipped rule misread 0 of 2,250;
  - on the sim side, it read 0 of 1,536 sim starts as real.
- **Real-only guards** on the fixture task, each wrapped so that an error cannot crash the episode: only the matching bore is a goal, a bolt already seated counts as done on a re-plan, and an M16 close waits before lifting. In our forced-real test with an M16 misread, the guards took the fixture task from 15 of 16 reps scoring zero to 16 of 16 finished, and seated-bolt force stops went from 3 of 16 to 0.
- **Gate before every submission.** Each candidate ran forced-real on the judge's GPU type: perception forced to real mode, nominal fixture, the `real_cell` room, protective stop enforced. The public tasks had to finish and come out identical to the previous build, with 0 stops.

## Evaluation: what worked and what didn't

How we tested changes:
- **Paired A/B runs.** We ran the judged loader on Modal, in the same container, with camera perception, on the judge's GPU type (RTX PRO 6000).
- **Per-task deltas.** We read each hidden task's score after every official run. Hidden scenes are deterministic per build, so the deltas show which change moved which task.

Official score over the day: 94.15 → 96.11 → 95.83 → 96.62 → 98.03 → 98.03 → 98.31 → 98.72 → 99.12 → 99.21.

**What worked:**
- **Step cuts on tasks that already finish precisely.** These landed close to forecast. For example, tray-pick changes for the standing-bolt hidden task added +1.91 on H2.
- **Turning a whole set of new changes off after a regression.** This restored the hurt task exactly: H3 went back to 98.98.
- **Forced-real identity checks** caught real-mode leaks before submission.

**What didn't work:**
- **Learned VLA policies** (SmolVLA, pi0.5): we couldn't get reliable finishes in the time.
- **Forecasts for perception-heavy hidden tasks.** These often over-stated the gain. A 4 mm thread change on the M30 washer task scored -2.54 officially.
- **4-seed "signature" guesses** at the hidden seeds: some held and some failed the next official run.
- **Small step cuts on the two-bolt task:** about 0 officially.

## How to run it

1. **Get the weights:**
   ```bash
   huggingface-cli download Stanleyhoo1/rc-scripted --revision 976dad6570f98183ce76411530520d5a1fc3dfcf --local-dir ./rc-scripted
   ```
2. **Run the contract self-test.** It checks the manifest, loads the policy and runs `act()` on a real step-0 observation:
   ```bash
   python3 scripts/selftest.py --weights ./rc-scripted
   ```
3. **Run in the simulator** with the organisers' practice tool (participant pack, `contestants/PRACTICE.md`), from the pack folder:
   ```bash
   runner/.venv/bin/python -m practice run --repo /path/to/this/repo --model https://huggingface.co/Stanleyhoo1/rc-scripted --revision 976dad6570f98183ce76411530520d5a1fc3dfcf --seeds 0-3
   ```
   On a Mac or a machine without an NVIDIA GPU, add `--gpus none`.

**Optional environment variables.** The defaults are the submitted behaviour.
- `RC_PERCEPTION_REAL=1` forces real-cell mode; `0` forces sim mode.
- `RC_CHUNK` sets how many actions come back per `/act` call (1-16, default 16).

## Repository layout

| Path | What |
|---|---|
| `policy/scripted_policy.py` | the Policy class: perception at step 0, instruction parsing, planning, chunked actions |
| `policy/perception/` | keypoint network, scene estimator, geometry |
| `policy/planner/` | instruction parser and policy-side world model |
| `policy/safety.py` | real-arm safety limits applied to every delta |
| `datagen/expert.py` | the scripted expert / planner |
| `perception/` | perception data generation, training and evaluation (Modal) |
| `training/`, `policy/smolvla_policy.py`, `policy/pi05_policy.py` | earlier VLA attempts, not used by the submission |
| `scripts/selftest.py` | contract self-test |

## Team and licence

Team botanical mews: Krishnan, Stanley, Yubo and Bowen, with AI coding agents helping run experiments and checks.

Our own code is all rights reserved (see `LICENSE`). Files unchanged from the organisers' starter kit (`rc_sdk/`, `policy/example.py`) stay under the organisers' terms.
