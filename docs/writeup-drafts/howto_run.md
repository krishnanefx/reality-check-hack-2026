## How to run

Verified on Linux at `521040b`. Start in the repo root. Set `VENV` to a new virtual environment path under an existing scratch directory `SCRATCH`. Export `RC_WEIGHTS_DIR` pointing to the downloaded model snapshot (`policy/scripted_policy.py:weights_dir`), plus `OMP_NUM_THREADS=1` and `OPENBLAS_NUM_THREADS=1`.

**Install.** The SDK is packaged in `rc_sdk/pyproject.toml`; install the policy's runtime dependencies alongside it.

```sh
python3.12 -m venv "$VENV" && "$VENV/bin/python" --version
"$VENV/bin/python" -m pip install ./rc_sdk torch==2.7.1+cpu torchvision==0.22.1+cpu \
  --extra-index-url https://download.pytorch.org/whl/cpu mujoco==4.0.1 numpy scipy Pillow timm opencv-python-headless
```

Expected, respectively: `Python 3.12.16` and `Successfully built rc_sdk`.

**Serve locally** (`rc_sdk/rc_sdk/server.py:main`):

```sh
"$VENV/bin/python" -m rc_sdk --port 8080
```

Expected: `[rc_sdk] serving HTTP contract v0, schema 3, on port 8080`, then `[rc_sdk] ready`.

**Self-test** (`scripts/selftest.py:run`):

```sh
"$VENV/bin/python" scripts/selftest.py --weights "$RC_WEIGHTS_DIR"
```

Expected: `ALL PASS`.

**Evaluate** (`scripts/watch_policy.py:main`). Export `PYTHONPATH` with the organiser-provided engine and repo root, plus `MUJOCO_GL=egl` and `LP_NUM_THREADS=1`. Each command runs one camera-policy episode and saves a video:

```sh
"$VENV/bin/python" scripts/watch_policy.py --task bolt_to_tray --seed 0 --every 20 --out "$SCRATCH/video"
"$VENV/bin/python" scripts/watch_policy.py --task bolt_and_nut_to_fixture --seed 0 --every 20 --out "$SCRATCH/video"
```

Observed, respectively: `SUCCESS after 104 steps, score 110.3` and `SUCCESS after 318 steps, score 94.2`.
