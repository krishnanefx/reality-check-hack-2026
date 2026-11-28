# Dry run of the judged policy image, offline

Run on 28 Nov 2026 on an x86_64 Linux VM (8 CPUs, 31 GB RAM, Docker 29.9.2, **no NVIDIA GPU**), so every
render and timing below is CPU (Mesa llvmpipe). Judging runs on RTX PRO 6000s; GPU EGL was not testable here.

Raw outputs, committed: [`image_dryrun/host.txt`](image_dryrun/host.txt) (host, image, release.json;
from `tools/image_dryrun/host.sh KIT_DIR`), [`image_dryrun/checks_cpu.json`](image_dryrun/checks_cpu.json) (sections 1–4),
[`image_dryrun/practice_short.txt`](image_dryrun/practice_short.txt) and
[`image_dryrun/practice_full.txt`](image_dryrun/practice_full.txt) (section 5).

## The image

From the practice kit (`lucasucal/reality-check-contestants`, commit `8eda78f`, published from organiser
commit `d2d6c87`), `runtime/release.json`: release `rc-policy-v13`.

| | digest |
|---|---|
| manifest (multi-arch) | `sha256:2f1c2229eb45fd94bba7bdaf0bee623246d96f2664f24396ff41adc872842f99` |
| linux/amd64 (what judging runs) | `sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4` |

```sh
docker pull --platform linux/amd64 ghcr.io/lucasucal/rc-policy@sha256:2f1c2229eb45fd94bba7bdaf0bee623246d96f2664f24396ff41adc872842f99
```

The image is public (no `docker login`) and is 18.4 GB on disk (`docker image inspect`, `host.txt`). It runs as uid
10001, its entrypoint is `python -I -m rc_runtime` (so a script needs `--entrypoint python3`), and it sets
`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `MUJOCO_GL=egl`.

## How the checks were run

```sh
hf download Krishnan231/reality-check-perception-sample --repo-type dataset --local-dir ~/data/sample
sync && sudo sh -c 'echo 3 > /proc/sys/vm/drop_caches'   # empty the host file cache before the import timings
tools/image_dryrun/run.sh ~/data/sample > docs/image_dryrun/checks_cpu.json
```

[`tools/image_dryrun/run.sh`](../tools/image_dryrun/run.sh) runs
[`tools/image_dryrun/checks.py`](../tools/image_dryrun/checks.py) in the image with `--network none`, the repo
and the sample mounted read-only. Inside, `huggingface.co` did not resolve (`gaierror`), so the run was offline.
The whole run took 26.4 s wall. Extra args go to `docker run` (e.g. `--gpus all` on a GPU machine).
`checks.py` writes the JSON, then exits 1 (naming the failed checks on stderr) if any check below fails or
fewer than 10 fits ran.

## 1. `mujoco` loads `arm/arm.mjb`: yes

`mujoco 4.0.1`, `MjModel.from_binary_path("arm/arm.mjb")` in 0.080 s: 23 bodies, 14 joints, 1 camera
(`wrist`).

## 2. Offscreen rendering: EGL and OSMesa both work

`mujoco.Renderer(m, 360, 640)`, the `wrist` camera at `home_q` (`policy/cell_cameras.json`), 3 warm-up
renders then 50 timed (`update_scene` + `render`). Each backend in its own process, `MUJOCO_GL` and
`PYOPENGL_PLATFORM` set to it.

| backend | GL renderer | context | render median | min | max |
|---|---|---|---|---|---|
| EGL | Mesa / llvmpipe (LLVM 20.1.2) | 0.25 s | 12.5 ms | 12.3 ms | 13.1 ms |
| OSMesa | Mesa / llvmpipe (LLVM 20.1.2) | 0.23 s | 12.6 ms | 12.1 ms | 36.6 ms |

- Without a GPU, EGL falls back to Mesa's software llvmpipe, so the two backends are the same speed here.
- The frames are 360×640×3 but nearly black: `arm.mjb` is only the arm, with no lights or table
  (wrist-camera mean pixel 1.7; free camera mean 2.5, std 13.3, so the arm itself is drawn).
  The timing is for this arm-only scene, not a full cell render.

## 3. `import torchvision, cv2, scipy, timm`: all work

Each import timed in its own fresh interpreter, first thing in the run, after dropping the host's file cache
(command above). The cache was dropped once, so only the first import (`torchvision`) read every file from disk;
later ones may reuse files it cached. `timm` includes loading `torch` again in its own process.

| module | version | import time (fresh process) |
|---|---|---|
| torchvision | 0.29.1+cu130 | 8.7 s |
| cv2 | 4.13.0 | 0.33 s |
| scipy | 1.18.1 | 0.38 s |
| timm | 1.0.31 | 8.8 s |

## 4. `policy/perception.py: fit_fixture` on 10 sample `wrist.jpg`s

The first 10 sample folders in sorted order; each image read with `cv2` and converted to RGB, the camera from
`WristCameraModel(arm.mjb).at(labels["joint_pos"])`. Errors are against `labels.json`'s `fixture_pose`.

**10 fits in 0.177 s total: median 17.2 ms, min 12.8 ms, max 25.3 ms per image.**

Bore error is the distance between each bore centre from `policy/fixture_geom.py: seats_for` at the fitted pose
and at the labelled pose; the column is the worst of the 3 bores (per-bore values in the JSON).

| sample | fit ms | IoU | xy error mm | yaw error ° | worst bore error mm |
|---|---|---|---|---|---|
| `bolt_and_nut_to_fixture__eval__s0__roll117` | 18.8 | 0.458 | 42.8 | -60.1 | 97.6 |
| `bolt_and_nut_to_fixture__eval__s0__roll232` | 16.0 | 0.570 | 14.5 | 2.9 | 18.7 |
| `bolt_and_nut_to_fixture__eval__s1__roll134` | 17.1 | 0.522 | 51.6 | -34.9 | 77.5 |
| `bolt_and_nut_to_fixture__eval__s1__roll456` | 20.5 | 0.497 | 43.1 | -57.0 | 115.9 |
| `bolt_and_nut_to_fixture__eval__s2__goal` | 12.8 | 0.875 | 3.7 | 0.5 | 4.4 |
| `bolt_and_nut_to_fixture__eval__s2__look2` | 17.3 | 0.989 | 1.6 | -0.1 | 1.7 |
| `bolt_and_nut_to_fixture__eval__s2__roll28` | 15.8 | 0.995 | 1.4 | -0.1 | 1.4 |
| `bolt_and_nut_to_fixture__eval__s2__roll35` | 25.3 | 0.996 | 1.2 | 0.5 | 1.6 |
| `bolt_and_nut_to_fixture__eval__s3__goal` | 14.5 | 0.829 | 2.7 | -0.5 | 3.3 |
| `bolt_and_nut_to_fixture__eval__s3__roll104` | 18.9 | 0.997 | 2.1 | 0.2 | 2.3 |

**IoU rejects bad fits but is not enough to trust an insertion.** The 4 fits with IoU < 0.6 are 14–116 mm off
at the bores. But 2 fits with IoU ≥ 0.8 are still too far off for an insertion: `s2__goal` (IoU 0.875;
`bore_m16` 3.71 mm, `bore_m24` 4.39 mm off) and `s3__goal` (IoU 0.829; `bore_m30` 3.31 mm off). The engine's
bolt-in-hole axis tolerance is at least 3.0 mm (`BOLT_AXIS_MIN_TOL = 0.003`, and
`max(3 mm, (bore − bolt)/2 + 0.5 mm)` in the kit's `engine/rc_engine/tasks/tabletop.py`), which is 3.0 mm for
all three bores here. Only the 4 fits with IoU ≥ 0.989 were under 3 mm on every bore. Treat IoU as a rejection
signal only; any acceptance gate has to be checked against per-seat tolerances on held-out views.

## 5. Running the kit's practice tool on the starter example

Verified on this VM (CPU, public engine in Docker). `python -m practice` only resolves from the kit's root,
so running it with `--repo .` from inside `starter/` needs `PYTHONPATH=..`:

```sh
git clone https://github.com/lucasucal/reality-check-contestants.git && cd reality-check-contestants
git checkout 8eda78fe605407ff01de3f8d2ab461b2601a3c72    # the kit commit used here (rc-policy-v13)
(cd runner && uv sync --group practice)
docker build -t rc-engine:dev engine/
docker run -d --rm --name rc-engine -p 127.0.0.1:8090:8090 rc-engine:dev       # CPU (OSMesa)
# on an NVIDIA machine instead: add  --gpus all -e MUJOCO_GL=egl -e NVIDIA_DRIVER_CAPABILITIES=all
python3 starter/scripts/make_example_weights.py /tmp/example-weights
cd starter
# the logged full run: 1 repetition (bolt_to_tray, seed 0, up to 1,200 steps)
PYTHONPATH=.. ../runner/.venv/bin/python -m practice run --repo . --weights-dir /tmp/example-weights --judged --gpus none \
  --tasks bolt_to_tray --seeds 0
# the logged short run: the same plus --max-steps 40
```

- The kit's clone is already a git repo, so no `git init` is needed; practice runs its HEAD commit.
- Without `PYTHONPATH=..`, from `starter/` it fails with `No module named practice`.
- Drop `--gpus none` on a GPU machine (default is all GPUs).
- Without `--tasks`/`--seeds`, practice plays every public task on seeds 0–3: 8 repetitions, not 1.
- For our repo: `--repo /path/to/reality-check-hack-2026 --model https://huggingface.co/<org>/<model>` (or `--weights-dir`).

Results on this VM ([`practice_short.txt`](image_dryrun/practice_short.txt), [`practice_full.txt`](image_dryrun/practice_full.txt)):

The `/act` columns come from two places in each log, which disagree slightly. The scorer JSON (last line,
`episodes[].act`) is what the engine charges against the budget; the resource summary is the client's own
timing, which also gives the max.

| run | steps | result | scorer `/act` total | scorer p50 / p95 | client total | client p50 / p95 / max | policy ready | peak mem | wall |
|---|---|---|---|---|---|---|---|---|---|
| short | 40 | no success, 0.00 pts | 0.099 s | 2.5 / 2.7 ms | 0.1 s | 2.5 / 2.8 / 2.9 ms | 4.0 s | 303 MiB | 19.8 s |
| full | 1200 | no success, 0.00 pts | 3.025 s | 2.4 / 2.8 ms | 3.1 s | 2.5 / 2.9 / 19.6 ms | 3.9 s | 303 MiB | 6 m 57 s |

**Budget conflict:** the pinned kit charges against **90 s** of `/act` time per repetition (`--scenario-seconds`
default 90, `contestants/PRACTICE.md`), but [`CHALLENGE.md`](../CHALLENGE.md) (lines 11 and 57) records a
**60 s** limit from the platform page. Practice will not flag a policy that uses 60–90 s. Plan for 60 s, or
run practice with `--scenario-seconds 60`.

Both runs report the manifest and amd64 platform digests above as what they ran. The starter example
is a placeholder linear map of `joint_pos` (`starter/policy/example.py`), so 0 points is expected: this checks
the pipeline (build, mounts, warmup, `/act` contract, scoring), not a score. Wall time is the shell's `time`,
mostly the CPU engine stepping the sim.

## Not measured

- GPU EGL render speed and anything on the judged RTX PRO 6000: this VM has no NVIDIA GPU.
- A full-cell render (table, fixture, parts, lights): only `arm.mjb` was in the brief; the engine image renders the cell.
