# Submission Audit for the Judged Image (`rc-policy-v13`)

Audited `perception` (`137e5ea`) against the pinned judged image
`ghcr.io/lucasucal/rc-policy@sha256:2f1c2229eb45fd94bba7bdaf0bee623246d96f2664f24396ff41adc872842f99`
(`rc-policy-v13`, Python 3.12.3, `--network none`, `/submission:ro`, `/weights:ro`).

Reproduce with:

```bash
python3 tools/audit_submission.py --docker
```

For MuJoCo offscreen rendering, `fit_fixture` timing, and practice-runner checks on the same image, see the sibling dry-run PR (`devin/image-dryrun`, `docs/IMAGE_DRYRUN.md`).

---

## Verdict & Blockers Before Submitting

The repository, manifest contract, and all 9 `policy/*` modules pass offline in `rc-policy-v13` (**16 PASS, 3 WARN, 0 FAIL**), with **two blockers before a real scored submission**:

1. **`manifest.json` still points to the dummy starter.** `entry_point` is `"policy.example:ExamplePolicy"` (linear dummy model, scores 0). Switch it to the perception-backed policy entry point once wired and tested.
2. **`policy/expert_policy.py` cannot load in judging yet.** `ExpertPolicy.load()` loads `/weights/arm/arm.mjb` cleanly (41.5 ms), then raises `RuntimeError: no scene source: set RC_ORACLE_URL (local oracle); perception is not built yet`, leaving `/readyz` permanently not-ready. Do not point `manifest.json` at `ExpertPolicy` until perception replaces `OracleSource`.

---

## 1. Manifest (`manifest.json`)

| Check | Result | Detail |
|---|---|---|
| Contract & schema | PASS | `contract: "v0"`, `schema_version: 3`, `port` omitted (defaults to `8080`) |
| `entry_point` syntax | PASS | `"policy.example:ExamplePolicy"` (valid `class` form) |
| `rc_runtime --selfcheck` | PASS | `{"ok": true, "entry_point": "policy.example:ExamplePolicy"}` (also `{"ok": true}` with `--entry-point policy.expert_policy:ExpertPolicy`) |
| `scripts/selftest.py` (in image, `--network none`) | PASS | `16 passed · 0 skipped · 0 notes · ALL PASS` (`load()` 2.3 s, `act()` 1 ms on `/weights:ro`) |
| Reserved-module shadowing | PASS | `/opt/rc/release.json` reserves 603 names. Raw repo logs an expected warning on `rc_sdk/` (stripped by judging staging); `policy` is unreserved. `tests/` and `examples/` are in the reserved list — never add `__init__.py` to `tests/` or create top-level modules matching image/stdlib names. |
| Production entry point | WARN | Still `policy.example:ExamplePolicy` (`--strict-entry` fails until updated). |

---

## 2. Imports & Runtime Environment (`rc-policy-v13`)

All 9 modules under `policy/` import cleanly under `python3 -I` (isolated mode) with `/submission:ro` and `--network none`:

- `policy`, `policy.example`, `policy.expert_policy`, `policy.controller`, `policy.geometry`, `policy.instruction`, `policy.perception`, `policy.scene`, `policy.fixture_geom`.
- **0 forbidden imports** (`rc_engine`, `rc_runner`, `tools`, `expert`, `scripts`, `tests`, `examples`).
- **Bundled data files**: `policy/fixture_v3.json` (read by `policy/fixture_geom.py`) and `policy/cell_cameras.json` (read by `policy/geometry.py`) both load via `Path(__file__).with_name(...)` under read-only `/submission:ro`.
- **Verified image packages** (all present in `rc-policy-v13`): `torch 2.14.1+cu130`, `torchvision 0.29.1+cu130`, `timm 1.0.31`, `cv2 4.13.0`, `scipy 1.18.1`, `mujoco 4.0.1`, `safetensors 0.8.0`, `PIL 13.0.0`, `numpy 2.2.6`, `transformers 5.22.2`, `lerobot 0.7.0`, `ultralytics 8.4.216`, `onnxruntime 1.32.0`, `albumentations 2.0.8`, `fastapi 0.165.0`, `uvicorn 0.54.0`, `rc_sdk 0.1.0`, `rc_runtime 0.1.0`.
- **Sandbox constraints observed**:
  - Container runs as non-root `uid=10001(rc)`. Local Docker dry-runs must `chmod -R a+rX` mounted `/weights` dirs or `load()` hits `PermissionError`.
  - `/submission` and `/weights` are read-only; writable scratch is `/scratch` (`RC_SCRATCH=/scratch`, `HOME=/scratch/home`, `HF_HOME=/scratch/hf`, `XDG_CACHE_HOME=/scratch/xdg`, `PYTHONDONTWRITEBYTECODE=1`).
  - `HF_HUB_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `MUJOCO_GL=egl`.
  - `TORCH_HOME=/opt/rc/torch` is read-only (`root:root`) and only bakes `resnet18`, `resnet34`, and `resnet50` (`baked-weights.json`). Any `torchvision`/`timm` call with `pretrained=True` or `weights="DEFAULT"` for another model will fail offline.

---

## 3. Offline Weight Loading

| Component | Path under `/weights` | Offline check in `rc-policy-v13` (`--network none`, `:ro`) |
|---|---|---|
| `ExamplePolicy` (`policy/example.py`) | `/weights/model.safetensors` | PASS — loads via `safetensors.torch.load_file`, validates shapes `[7, 6]` / `[7]`. |
| Arm IK & wrist FK (`policy/expert_policy.py`, `policy/perception.py`) | `/weights/arm/arm.mjb` (33 MB) | PASS — `MjModel.from_binary_path` loads in 41.5 ms (`nq=14`, `nbody=23`); IK warmup 2.55 ms; `WristCameraModel.at(HOME_Q)` 0.51 ms. |
| `ExpertPolicy.load()` without `RC_ORACLE_URL` | `/weights/arm/arm.mjb` | WARN/BLOCKER — raises `RuntimeError` because `OracleSource` (`urllib.request`) is still required. |
| Upcoming `Detector` (`origin/detector:policy/detector.py`) | `/weights/perception/model.safetensors` + `config.json` | PASS — `PerceptionNet(coco_init=False)` uses `weights=None, weights_backbone=None` (0 downloads); exported 281.9 MB safetensors loads offline in 0.62 s and runs forward pass cleanly. |

**Required HF model repo layout (mapped to `/weights`, no archives):**

```text
/weights/
  arm/
    arm.mjb
    licenses/...
  perception/
    model.safetensors
    config.json
```

---

## 4. Repository Limits & Hygiene

| Limit (`CHALLENGE.md`) | Measured (`HEAD`) | Status |
|---|---|---|
| Max 2,000 files | 97 files | PASS |
| Max 200 MB total (committed tree) | 2.68 MB | PASS |
| Max 20 MB per file | 0.26 MB (`docs/real_check/pair_wrist_2.png`) | PASS |
| Max 107.4 GB weights repo | Enforced via `--weights` | PASS |
| No committed weights, tokens, or videos | 0 found | PASS |

`.gitignore` was hardened to also exclude `*.mjb`, `*.pth`, `*.onnx`, and `*.mp4` (since `arm.mjb` is 33 MB and would violate the 20 MB single-file limit if accidentally committed).

---

## 5. Pre-Submit Command Checklist

Before pressing submit (every failed run can burn a 60-minute cooldown):

1. Run `python3 tools/audit_submission.py --weights /path/to/hf-snapshot --docker --strict-entry` and require **0 FAIL**.
2. Verify the GitHub repo and HF model repo are both **public and ungated**, and submit a **commit hash or tag** (not a moving branch).
3. Confirm all team members are approved and checked in on the platform.
