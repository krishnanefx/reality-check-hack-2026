# Scripted expert

A hand-written controller that reads the simulator's **true** part and seat poses. A judged policy never sees these. We use the expert to generate successful demonstrations to train on. It is not a submission.

## Run it

From the practice kit's engine folder, so that `rc_engine` imports:

```bash
cd ~/Downloads/reality-check-practice/engine
PYTHONPATH=. MUJOCO_GL=cgl .venv/bin/python "$HOME/Robotics and AI/reality-check-hack-2026/expert/scripted.py" --task bolt_to_tray --seeds 0-95
```

`--verbose` prints the pinch point and the part pose after each move. `--render` renders the cameras (slower; images are needed only for recording data).

## Code layout

- `policy/scene.py`: `SceneState`, the only thing the controller knows about the table (parts, seats, goals, world metres). `scene_from_env` fills it from the simulator's true state.
- `policy/controller.py`: the planning and IK. It reads a `SceneState` and drives a small "world" interface (`target`, `q`, `scene`, `step()`).
- `expert/scripted.py`: the in-process world, backed by `rc_engine` (this CLI, and `record.py`).
- `policy/expert_policy.py`: the same controller behind `/act`. It runs in a thread per episode, and each `step()` waits for the next observation. Entry point `policy.expert_policy:ExpertPolicy`.

## Run it as a policy (oracle, local only)

The policy needs a scene source. Until perception exists, that's the true scene from a local side channel. Judging has no such channel, so **this can't be submitted**.

```bash
# 1. arm model for the policy's IK (once; mujoco 4.0.1 like the judged image)
cd ~/Downloads/reality-check-practice/engine
PYTHONPATH=. .venv/bin/python "$REPO/tools/export_arm.py" /tmp/rc-oracle-weights
# 2. engine + true-scene side channel on :8091
PYTHONPATH=. MUJOCO_GL=cgl .venv/bin/python "$REPO/tools/oracle_engine.py" --tasks bolt_to_tray,bolt_and_nut_to_fixture
# 3. policy (from the repo; .venv is the main checkout's)
RC_WEIGHTS_DIR=/tmp/rc-oracle-weights RC_ORACLE_URL=http://127.0.0.1:8091 PYTHONPATH=rc_sdk:. .venv/bin/python -m rc_sdk --port 8081 --policy policy.expert_policy:ExpertPolicy
# 4. score
cd ~/Downloads/reality-check-practice/runner && uv run python -m rc_runner.practice --engine http://127.0.0.1:8090 --policy http://127.0.0.1:8081 --tasks bolt_to_tray,bolt_and_nut_to_fixture --seeds 0-3 --judged --scenario-seconds 60
```

Seeds 0–3, Sat 28 Nov: `bolt_to_tray` 4/4 (105.00 mean), `bolt_and_nut_to_fixture` 3/4 (59.73 mean), public mean 82.37. `/act` p50 1.7 ms, at most 3.1 s per repetition.

## How much perception error it survives

`scripted.py --noise-part-mm/--noise-part-deg/--noise-fixture-mm/--noise-fixture-deg` adds a fixed error per part and episode (as a vision model's bias would be), and one rigid shift or turn of the fixture about its seats' centre. Seeds 0–47, one error type at a time, successes out of 48:

| Error | Size | `bolt_to_tray` | `bolt_and_nut_to_fixture` |
|---|---|---|---|
| none | | 48 | 37 |
| part position | 2 / 4 / 6 / 10 mm | 47 / 44 / 37 / 25 | 35 / 34 / 29 / 23 |
| part yaw | 5 / 10 / 20° | 47 / 47 / 44 | 40 / 36 / 15 |
| fixture position | 2 / 4 / 6 / 10 mm | 48 / 48 / 48 / 48 | 38 / 34 / 38 / 32 |
| fixture yaw | 2 / 5 / 10° | 48 / 48 / 48 | 38 / 39 / 0 |

Differences of about ±3 out of 48 are seed noise. **Targets for perception:** part position within about 3 mm, part yaw within 10°, fixture position within 4 mm, fixture yaw within 5°. The tray tolerates any fixture error tested. The fixture task is the sensitive one, because the insertion servos the *estimated* part onto the seat, so a part bias goes straight into the seat error. In judging, the in-hand part pose should come from the wrist camera, whose pose is exact.

## How it works

- **IK:** damped least squares on the pinch point. That's 8.2 cm below the `gripperframe` site, between the pads. Orientation is included. The IK runs on a scratch copy of the MuJoCo data.
- **Motion:** the commanded pinch point moves at most 1.2 cm per step. IK runs every step, and the joint change is clipped to the engine's 0.05 rad.
- **Grasps:**
  - Lying bolt: pinched across the shank, near the head.
  - Bolt standing on its head: from above, 3 cm below the top.
  - Leaning bolt: along its shank. Each retry uses a different depth.
  - Washer: an **inside grip**. The closed fingers go into the hole and open against its rim, because the finger housings hit the table before the pads can pinch a 5 mm part.
- **Retries:** if the part didn't rise after the lift, it lets go and re-plans from the live state, up to 4 attempts.
- **Placing:** a lying-grasped bolt is turned to lie along the tray's long side. The release height comes from how far the part hangs below the pinch point.

## Results (in-process, `public` variation profile)

| Task | Seeds | Success | Mean points |
|---|---|---|---|
| `bolt_to_tray` | 0–95 | 93/96 | 101.31 |
| `bolt_and_nut_to_fixture` | 0–95 | 74/96 | about 65 |

The 3 tray failures (seeds 56, 80, 92) are all bolts leaning against the fixture.

### The fixture task

- **Small bolt into its hole:** grasp it by the **head**, at a pinch height of 3.7 cm. Any lower and the closing fingers dip, catch on the table and jam. Then turn the wrist a slow quarter turn so the bolt is head-up, and correct any slip in the fingers. Line the shank up over the hole and let go just above the seat. Before turning, the wrist spins to whichever of 48 hand directions the IK can reach with the arm clear of the table. The obvious direction folds the arm until the wrist hits the table.
- **Nut into its pocket:** pinched across two flats, turned to the nearest pocket flat (mod 60°), centred on the pocket axis, then dropped from 4 mm above the top face.
- **Set-down first:** a nut standing on a flat, or a small bolt leaning head-down, is picked up as it stands, turned in the air, and set down lying flat. Then the normal grasp runs. Pushing them over didn't work: the nut slid, and the bolt is pinned against the fixture.
- **IK:** a null-space pull toward the home posture keeps the elbow up.
- **Dead ends:** a light "pivot" grip, meant to let the bolt swing tip-down, doesn't work. The 2F-140 model holds the bolt however loosely it is commanded.

Fixture failures still left: some set-downs that land badly, a few bolt-in-hole misses, and occasional nut misses.

## Goal types, sweeps and camera-readiness (branch `controller-skills`)

**Run any task:** `scripted.py --task all|bolt_to_tray|x_sort_all|hx_m24_bolt_hole|<path.json> --profile public,eval --seeds 0-31 --procs 4 --out rows.jsonl`. `x_*` are in `tasks/`, `hx_*` in `tasks/pack/`. Every row and summary also carries the peak TCP force (`force_n`) and the share of episodes over 150 N. `--freeze-inhand` runs the camera-ready mode below.

**Goal types handled:** bolt in hole (head up), nut in pocket, washer lying over a hole, anything in the tray, bolt standing on its head in the tray, bolt through a washer (ordered), washer on a standing bolt. Ordered goals run in order. Clutter is never touched on purpose.

**What was added to the controller** (the numbers are in the final report):
- Joint-limit-aware IK. The old IK asked for an elbow past +-2.79 rad that the engine clips, so the hand stopped short without notice. A move that fails to converge in 250 steps now raises `Stuck`, and the goal is replanned once.
- Travel over the fixture at 0.30 m before every descent (a diagonal descent clipped bolts standing in the fixture).
- Bolt relay (set a standing or leaning bolt down flat): the wrist spin plus quarter turn is searched for reach both at the carry height and at table height.
- Insertion pose from Yubo Wang's planner (devin/flux-submission 412458f): bolt tip down, tool horizontal along the fixture x axis. 26/32 to 29/32 on the fixture task.
- Nut toppling with the closed fingers (same planner), used only for nuts more than 0.25 m from the fixture; nearer, the pick-and-turn relay does better.
- Washer: inside grip at 4 cm, release, centre the closed fingers in the hole before lifting, press a tilted washer flat; drop over the hole or onto a bolt tip.
- Standing bolt in the tray: shank grasp, turn head-down, lower until the head touches the floor. Strongly leaning bolts (more than ~20 deg) are pinched with an upright hand near the tip.
- Nut pinch height at least 3 cm and washer inside grip at 4 cm: the finger housings were hitting the table, and TCP force peaks above 150 N went from nearly every nut and washer episode to a few percent.

**Camera-readiness: where the controller still reads the true pose mid-grasp.** With `--freeze-inhand` the held part's pose comes from the hand (its pose in the fingers when they closed) and "lifted" comes from the gripper opening. In that mode these are all frozen. Without it they read the live pose: lift check (`lifted`), `lowest_below_pinch` (set-down and tray release height), `fix_tilt` and the shank servo in `place_in_hole`, the nut-centre servo in `place_in_pocket`, `place_standing`'s centre and head height, and the washer servo in `drop_washer_over`. Still live even in freeze mode, and they are fine for a camera policy as long as the part is visible and not in the fingers: the start pose of every part, the washer after release (`settle_washer`), the seat poses, the washer a bolt rests on, and the result of a set-down (relay and topple re-read the part). A closed-on-nothing gripper is detected from `world.gripper` only for the lift check; a part that slips out later is not noticed (dropping the check in as a `Stuck` raised false alarms: a head reads 0.14 and an empty gripper 0.07, too close).
