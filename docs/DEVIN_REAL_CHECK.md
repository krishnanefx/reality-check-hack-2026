# Devin task: check our perception against the real cell's cameras

Paste everything below the line into one Devin session.

**Ready to start.** The branch `perception` is on GitHub. The arm model and 300 labelled sim frames are in the public Hugging Face dataset `Krishnan231/reality-check-perception-sample` (see step 0).

---

**Repo:** `krishnanefx/reality-check-hack-2026`, branch `perception`. Work on a new branch `devin/real-check` and open a PR into `perception`. Never push to `main` or `perception`. Never edit anything under `policy/`, `rc_sdk/` or `manifest.json`. Never commit tokens, datasets, weights or video files. Deadline: Sun 29 Nov, 12:00 London. A partial report with real numbers at 22:00 Sat beats a complete one on Sunday.

**The project in one paragraph.** A robotics hackathon: a UR12e arm with a Robotiq 2F-140 gripper picks bolts, nuts and washers and seats them in a cyan fixture (a tray, 3 holes, 3 hex pockets). Our policy sees three 640×360 RGB cameras (`wrist`, on the arm; `left` and `right`, on tripods) plus the joint angles. It locates the fixture and parts with a perception model trained only on MuJoCo renders. A scripted controller then moves the arm. The top 3 teams run their policy on the **real arm**, where the fixture sits at its nominal pose. **This task measures how far the real cameras are from our simulator, so we can fix the gap before the final.** Read `CHALLENGE.md`, `policy/perception.py`, `policy/fixture_geom.py`, `policy/cell_cameras.json` and `tools/gen_dataset.py` first.

**Facts you can rely on:**
- **Real data.** Hugging Face dataset `w3joe/reality-check-dataset`, revision `v3.0`, MIT licence. It holds 93 episodes on the real cell in LeRobot v3 format at 20 Hz. Load it with `LeRobotDataset("w3joe/reality-check-dataset", revision="v3.0")` (lerobot 0.7).
  - Cameras: `observation.images.{wrist,left,right}`.
  - `observation.state`: the 6 joint angles in radians, in the simulator's order, then the gripper opening (0 closed, 1 open).
  - Episodes start at the simulator's home pose, `home_q` in `policy/cell_cameras.json`.
  - The episodes are `bolt_to_tray`, `bolt_to_fixture` and `nut_to_fixture` demos.
- **World frame** is the simulator's: table top at z = 0, robot base at z = 0.187. In the real cell the fixture is at its **nominal pose**: x 0.594, y 0.009, yaw −90°.
- **Wrist camera pose:** `policy/perception.py: WristCameraModel(mujoco.MjModel.from_binary_path("arm.mjb")).at(q)` gives it exactly from the 6 joint angles, given the simulator's calibration. `Camera.project` maps world points to pixels.
- **Side cameras:** nominal poses in `policy/cell_cameras.json` (MuJoCo `xyaxes`: camera x right, y up, looking along −z; vertical FOV 54.9°). The organisers say the robot's place in the scans and the side-camera poses "may move by a few centimetres".
- **Fixture model:** `policy/fixture_geom.py` (`BLOCK`, `TRAY`, `fixture_points`, `seats_for`). The keypoint names are in `tools/gen_dataset.py: fixture_keypoints`.

**Step 0. Setup.**
- Install Python 3.12 with `lerobot==0.7.0 mujoco==4.0.1 opencv-python numpy scipy pillow`.
- Download the inputs: `hf download Krishnan231/reality-check-perception-sample --repo-type dataset --local-dir data/sample`.
  - It contains `arm/arm.mjb`, the arm model with the `wrist` camera, in the simulator's world frame.
  - It also contains `sim_frames/<sample>/`: 300 simulator samples, each with the three JPEGs, instance masks and a `labels.json`. They're spread evenly over the public and a wider variation profile, and over start, goal, close-up and mid-episode frames.
- Read the dataset's README for licences.

**Step 1. Extract real frames.**
- For all 93 episodes, take frame 0 (the arm at home) plus every 20th frame.
- Write `data/real/<episode>_<frame>/{wrist,left,right}.jpg` (JPEG quality 90) plus `meta.json` with the episode index, frame index, task string, joint angles and gripper.
- Count them, and spot-check that the decoded colours are right (RGB, not BGR).

**Step 2. Wrist camera: does the simulator's geometry match the real cell?**
- On every frame-0 wrist image, project the fixture at its nominal pose: the silhouettes of `BLOCK` and `TRAY`, plus the seat centres, using `WristCameraModel`. Draw overlays.
- Run `policy/perception.py: fit_fixture(img, cam)`, the classical cyan-silhouette fit, on the same images.
- Report the fitted pose minus the nominal pose (x, y in mm; yaw in degrees): median, spread and max, over all episodes.
- A constant offset means calibration error: the robot's real place differs from the scan fit. Scatter means the fit or the threshold is failing.
- Also report the IoU between `cyan_mask` on the real image and the projected nominal silhouette. Say whether the HSV thresholds in `cyan_mask` catch the real cyan PLA. If they don't, give the HSV ranges that do, from real pixel statistics.

**Step 3. Side cameras: how far are the nominal poses off?**
- Project the nominal fixture and the gripper into the left and right frame-0 images. For the gripper, use FK on `arm.mjb`: the bodies whose names start with `gripper/`.
- Then estimate each side camera's true pose: optimise a 6-DoF correction to the nominal pose that maximises the IoU between the projected fixture silhouette and the real cyan mask, using the fixture at its nominal pose. Check it against the gripper's projected position.
- Report the correction per camera (mm, degrees), how consistent it is across episodes, and before/after overlays.

**Step 4. Appearance gap: sim versus real, per camera.**
- Compare the real frames with the sim sample on:
  - colour histograms in HSV: overall, on the fixture, and on parts (parts are light-grey PLA)
  - brightness mean and spread
  - contrast
  - white balance
  - sharpness (variance of the Laplacian)
  - noise level
  - JPEG blockiness
- Turn this into concrete augmentation ranges for training our detector: brightness, contrast, saturation, hue shift, gamma, blur sigma, noise sigma, JPEG quality.
- Show 6 side-by-side sim/real pairs.

**Step 5. Report.** Write `docs/REAL_CHECK.md` with:
- every number from steps 2–4
- what could not be measured, and why
- up to 12 small overlay PNGs in `docs/real_check/` (under 2 MB in total)
- the scripts in `tools/real_check/`, runnable with one command each

**Step 6 (optional, only if `policy/detector.py` exists on `perception` by then).** Run it on the real frame-0 images. Report fixture and part detections per class, with overlays. Don't tune anything on the real images. This is a test set.

**Done when:** the PR is open with the report and the scripts, every number in the report comes from a script in the PR, and the extracted frames are not committed.
