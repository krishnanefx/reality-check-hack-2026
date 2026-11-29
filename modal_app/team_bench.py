"""Benchmark a teammate's policy on the public tasks plus our variant tasks, in the judge's engine.

Same harness as modal_app/practice_eval.py (judge image, new pack engine, the exact /act observation,
the 90 s /act budget timed on act()), but the policy is a teammate's: their code from a git worktree
(their own rc_sdk first on sys.path) and their weights from Hugging Face at a pinned revision.

Our variant specs (expert/planner/variants.py) are built first, then our packages are dropped from
sys.modules so the teammate's `policy`, `datagen`, `expert` and `rc_sdk` packages import cleanly.

    modal run modal_app/team_bench.py --policy stanley --tasks bolt_to_tray --seeds 0
    modal run modal_app/team_bench.py --policy krishnan --tasks all --seeds 0-3 --per 2
    modal run modal_app/team_bench.py --policy stanley --tasks all --seeds 0-15 --gpu any   # unpinned GPU

Worktrees: RC_TEAM_WORKTREES (default ~/rc-work/worktrees/<name>, checked out at the pinned commit).
Rows are printed as JSON lines and written to ~/rc-work/logs/team_bench_<policy>.jsonl locally.
"""

import json
import os
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
PACK_ENGINE = Path(os.environ.get("RC_PACK_ENGINE", REPO / "reality-check-contestant-pack/reality-check-practice/engine"))
WORKTREES = Path(os.environ.get("RC_TEAM_WORKTREES", Path.home() / "rc-work/worktrees"))
JUDGE_IMAGE = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"
IGNORE = ["**/__pycache__", "**/*.pyc"]
EGL_VENDOR = '{"file_format_version": "1.0.0", "ICD": {"library_path": "libEGL_nvidia.so.0"}}'

# name -> code dirs to ship, HF weights repo, pinned revision, git commit of the code
POLICIES = {
    "stanley": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                "rev": "9586bf197d12a1f96055123c3bc928ad94a89c6e", "commit": "5ec253a"},
    "stanley-v3": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                   "rev": "28fbe259bb589330e05ca352ca8bdc75017e2c46", "commit": "8ec1a97"},
    "krishnan": {"dirs":["policy", "expert", "rc_sdk"], "repo": "Krishnan231/reality-check-policy",
                 "rev": "7df28a1c4e9908a571ec9d0e83f2c7ed610623a1", "commit": "a43552d"},
    "rt-base": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                "rev": "28fbe259bb589330e05ca352ca8bdc75017e2c46", "commit": "7f1ee61"},
    "rt-speed": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                 "rev": "28fbe259bb589330e05ca352ca8bdc75017e2c46", "commit": "97b9456"},
    # stanley/bundle2 = 6f8cf31's behaviour on the two public (real-arm) tasks, with v6 weights
    "bundle2": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "66e51e5"},
    "bundle4": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "b96004b"},
    "bundle4-nut": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                    "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "47d4efd"},
    "bundle5-btw": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                    "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "e38ee3b"},
    "bundle6n-h4": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                    "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "111ef85"},
    "bundle7": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "596e627"},  # same tree as stanley/bundle7 24c75cb
    "bundle7-rel": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                    "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "7a6fc40"},
    "bundle9": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "6c5ad78"},
    "bundle8-btw": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                    "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "b2eff71"},
    "bundle8-pubsim": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                       "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "a9ca6b8"},
    "bundle10c": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                  "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "f8ee47b"},
    "bundle11": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                 "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "abb4c44"},
    "bundle11b": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                  "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "f1f882b"},
    "bundle11c": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                  "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "e56f3ff"},
    "bundle11-fix": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                     "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "a3dbe0c"},
    "bundle12-rr": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                    "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "f06ae4f"},
    "bundle12-h4": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                    "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "aee5931"},
    "bundle12-h4rr": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                      "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "f97ef22"},
    "h4-bigger": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                  "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "dc3ce98"},
    "fixpath": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "c720641"},
    "bundle16": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                 "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "ba199fc"},
    "h4-safe": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "9b5ea17"},
    "h4safe-0721": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                    "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "503e9ff"},
    "h1z": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
            "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "aff62e9"},
    "hcarry": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
               "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "853ae04"},
    "fixpush": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "bed7f90"},
    "b0721c": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
               "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "ed9f5fa"},
    "h4multi": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "7ae6031"},
    "b0721f": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
               "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "03cdfee"},
    "h4multi2": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                 "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "c17b54e"},
    "m16last": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "de1fef5"},
    "wob": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
            "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "3881e6c"},
    "m16single": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                  "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "ef226fc"},
    "wob2": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
             "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "181db6a"},
    "m16sim": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
               "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "8c146fc"},
    "m16thread": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                  "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "397ebb8"},
    "tcap": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
             "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "5735dac"},
    "realgrip": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                 "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "c576114"},
    "realgrip2": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                  "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "0daa350"},
    "traypick": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                 "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "7be4f68"},
    "realgrip3": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                  "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "ee3ce98"},
    "steplim": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "42748a4"},
    "nutbias": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                 "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "7c08219"},
    "h4settle": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                 "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "71a9a4a"},
    "b0921cand": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                  "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "038c410"},
    "traystep": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                 "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "367eace"},
    "wobstep": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "149a6a0"},
    "b1022cand": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                  "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "50dd14b"},
    "b1122cand": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                  "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "84b54a2"},
    "b1122cand2": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                   "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "9253472"},
    "h3shift": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "a1f16da"},
    "realguard": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                  "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "5e4a9e1"},
    "wobcenter": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                  "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "9c86fc5"},
    "realguard2": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                   "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "c744e20"},
    "pickrot": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "ef585a4"},
    "nutx": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
             "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "7015773"},
    "j19": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
            "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "65f1d7a"},
    "fe8tree": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "54fed84"},
    "h2tp": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
             "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "8ee0e19"},
    "h2sp": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
             "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "4c34dc1"},
    "h2j6": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
             "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "9fae0ec"},
    "b1206sp": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "003d1de"},
    "b1206j6": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "a19c9b5"},
    "sm12": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
             "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "e7bb601"},
    "b1208f": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
               "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "2c97cd2"},
    "b1238": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
              "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "f19784f"},
    "b1238h4": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "55b8e99"},
    "b1238max": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                 "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "a08eeee"},
    "b1238max2": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
                  "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "d4278e9"},
    "bfinal": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
               "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "9a3e83e"},
    "b1226x": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
               "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "aa787593bd5967d41de8193383363acd9fdf193e"},
    "h4last": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
               "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "1de2430"},
}
PUBLIC = ["bolt_to_tray", "bolt_and_nut_to_fixture"]
# Extra task specs as engine JSON (e.g. rt_*/hx_* hidden-style tasks), loaded with TableTask.from_json.
JSON_TASKS = Path(os.environ.get("RC_BENCH_TASKS", Path.home() / "rc-work/harness/bench_tasks"))
OURS = ["expert", "datagen", "rceval"]

image = (
    modal.Image.from_registry(JUDGE_IMAGE)
    .entrypoint([])
    .run_commands(
        "apt-get update && apt-get install -y --no-install-recommends libegl1 libgl1 libglx-mesa0 libgl1-mesa-dri "
        "libosmesa6 && rm -rf /var/lib/apt/lists/*",
        "mkdir -p /usr/share/glvnd/egl_vendor.d && echo '" + EGL_VENDOR + "' > /usr/share/glvnd/egl_vendor.d/10_nvidia.json",
        "python -m pip install --no-cache-dir mujoco==4.0.1 huggingface_hub",
    )
    .env({"PYTHONPATH": "/opt/engine", "NVIDIA_DRIVER_CAPABILITIES": "all", "HF_HUB_OFFLINE": "0"})  # offline after download
    .add_local_dir(PACK_ENGINE / "rc_engine", "/opt/engine/rc_engine", ignore=IGNORE)
)
for _d in OURS:
    image = image.add_local_dir(REPO / _d, f"/opt/ours/{_d}", ignore=IGNORE)
if JSON_TASKS.is_dir():
    image = image.add_local_dir(JSON_TASKS, "/opt/json_tasks")
for _name, _p in POLICIES.items():
    _root = WORKTREES / _name
    if _root.is_dir():
        image = image.add_local_file(_root / "manifest.json", f"/opt/teams/{_name}/manifest.json")
        for _d in _p["dirs"]:
            image = image.add_local_dir(_root / _d, f"/opt/teams/{_name}/{_d}", ignore=IGNORE)

app = modal.App("rc-team-bench")
ACT_BUDGET_S = 90.0


def _pick_gl() -> str:
    import subprocess

    probe = "import mujoco; c = mujoco.GLContext(64, 48); c.make_current(); c.free()"
    ok = subprocess.run(["python", "-c", probe], env={**os.environ, "MUJOCO_GL": "egl"}, capture_output=True)
    os.environ["MUJOCO_GL"] = "egl" if ok.returncode == 0 else "osmesa"
    return os.environ["MUJOCO_GL"]


def _specs(tasks: list) -> dict:
    """Our task specs (public or variant) as rc_engine TableTasks, then forget our packages."""
    import sys

    sys.path.insert(0, "/opt/ours")
    from expert.planner.variants import VARIANTS, task

    from rc_engine.tasks.tabletop import TableTask

    names = [*PUBLIC, *VARIANTS] if tasks == ["all"] else tasks
    specs = {}
    for t in names:
        spec_file = Path("/opt/json_tasks") / f"{t}.json"
        specs[t] = (TableTask.from_json(json.loads(spec_file.read_text()), default_visibility="hidden")
                    if spec_file.exists() else task(t))
    sys.path.remove("/opt/ours")
    for mod in [m for m in sys.modules if m.split(".")[0] in OURS]:
        del sys.modules[mod]
    return specs


def _load_policy(name: str):
    import importlib
    import sys

    from huggingface_hub import snapshot_download

    p = POLICIES[name]
    weights = snapshot_download(p["repo"], revision=p["rev"], local_dir=f"/tmp/weights/{name}")
    os.environ["RC_WEIGHTS_DIR"] = weights
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    root = f"/opt/teams/{name}"
    # A warm container may already hold another policy's packages (same names: policy, datagen, rc_sdk...):
    # drop every other team root from sys.path and forget any module this root also defines.
    sys.path[:] = [p for p in sys.path if not p.startswith("/opt/teams/")]
    tops = {p.stem for d in (Path(root), Path(root, "rc_sdk")) if d.is_dir() for p in d.iterdir()
            if p.is_dir() or p.suffix == ".py"}
    for m in [m for m in sys.modules if m.split(".")[0] in tops]:
        del sys.modules[m]
    sys.path[:0] = [root, f"{root}/rc_sdk"]
    entry = json.loads(Path(root, "manifest.json").read_text())["entry_point"]
    mod, _, cls = entry.partition(":")
    module = importlib.import_module(mod)
    src = str(Path(module.__file__).resolve())
    if not src.startswith(root + "/"):
        raise RuntimeError(f"{name}: {mod} loaded from {src}, not from {root}")
    policy = getattr(module, cls)()
    policy.load()
    return policy


def _safe(fn):
    try:
        return fn()
    except Exception:
        return None


_PEAK = {"flange": 0.0}


def _episode(policy, env, task_id: str, seed: int, profile: str, room: str = "", tag: str = "") -> dict:
    import time
    import traceback

    from rc_engine.schema import JointDelta, encode_obs
    from rc_engine import arm_limits

    # peak flange (tool0) speed over every physics substep: SafetyBox.check calls speed() each substep
    if not getattr(arm_limits.SafetyBox.speed, "_peak_wrapped", False):
        _orig_speed = arm_limits.SafetyBox.speed

        def _speed(self, data):
            v = _orig_speed(self, data)
            if v > _PEAK["flange"]:
                _PEAK["flange"] = v
            return v
        _speed._peak_wrapped = True
        arm_limits.SafetyBox.speed = _speed
    _PEAK["flange"] = 0.0

    env.render = True
    env.profile = profile
    raw = env.reset(seed, {"profile": profile, "room": room}) if room else env.reset(seed)
    episode_id = f"bench-{task_id}-{seed}-{profile}" + (f"-{tag}" if tag else "")  # a new id resets the policy
    step, act_s, calls, worst, result, error = 0, 0.0, 0, 0.0, None, None
    t_ep = time.time()
    try:
        while True:
            obs = encode_obs(env.spec, step, raw, 90)
            obs["episode_id"] = episode_id
            t0 = time.perf_counter()
            reply = policy.act(obs)
            dt = time.perf_counter() - t0
            act_s, calls, worst = act_s + dt, calls + 1, max(worst, dt)
            actions = reply["actions"] if reply.get("type") == "action_chunk" else [reply]
            for a in actions:
                result = env.step(JointDelta(tuple(float(v) for v in a["values"]), float(a["gripper"])))
                raw, step = result.obs, step + 1
                if result.done:
                    break
            if result.done or act_s > ACT_BUDGET_S:
                break
    except Exception:
        error = traceback.format_exc()[-600:]
    ev = env.evaluate()
    stop = getattr(env, "protective_stop", None)
    real_mode = getattr(getattr(policy, "estimator", None), "real_mode", None)
    return {"task": task_id, "seed": seed, "profile": profile, "room": room or None,
            "real_mode": None if real_mode is None else bool(real_mode),
            "fixture": [round(float(v), 4) for v in (env.fixture_pose.x, env.fixture_pose.y, env.fixture_pose.yaw)],
            "quality": _safe(lambda: round(float(env.hold_quality), 4)),
            "quality_limit": _safe(lambda: env.hold_quality_limit),
            "success": bool(result is not None and result.success and error is None),
            "score": round(float(result.score), 2) if result is not None and error is None else 0.0,
            "steps": env.step_count, "goals_met": [bool(g.met) for g in ev.goals],
            "violations": list(ev.violations), "protective_stop": stop,
            "flange_peak": round(float(_PEAK["flange"]), 4),
            "safety_peaks": _safe(lambda: {k: round(float(v), 2) for k, v in env.safety_peaks.items()}),
            "act_s": round(act_s, 1), "calls": calls, "act_max_s": round(worst, 3),
            "over_budget": act_s > ACT_BUDGET_S, "wall_s": round(time.time() - t_ep, 1),
            "instruction": env.spec.sentence(), "error": error}


@app.function(image=image, gpu=["RTX-PRO-6000", "L40S", "A100-40GB", "L4"], cpu=8.0, memory=32768, timeout=3 * 3600)
def bench(name: str, tasks: list, seeds: list, profile: str = "public", room: str = "", nominal: bool = False,
          env_kv: dict | None = None, arms: dict | None = None) -> list:
    import subprocess
    import time

    os.environ.update(env_kv or {})  # policy env flags (e.g. RC_PERCEPTION_REAL=1), set before the policy loads
    if nominal:  # the fixture at its nominal pose, as on the real arm (parts still vary)
        from rc_engine.tasks import variation

        variation.draw_fixture = lambda *a, **k: None
    gl = _pick_gl()
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                         text=True).stdout.strip()
    specs = _specs(tasks)
    t0 = time.time()
    policy = _load_policy(name)
    load_s = round(time.time() - t0, 1)
    print(f"[bench] {name}: load {load_s}s, MUJOCO_GL={gl}", flush=True)
    from rc_engine.tasks import tabletop as tt

    rows = []
    # judge emulation (--fresh / --warmup N): the judge restarts the policy before each task, then sends N untimed
    # /act calls on the task's seed-0 reset observation (episode id 'warmup-...'), then runs reps 1-4 in one process
    fresh, warm = os.environ.get("RCB_FRESH") == "1", int(os.environ.get("RCB_WARMUP", "0") or 0)
    for ti, (task_id, spec) in enumerate(specs.items()):
        if fresh and ti > 0:
            policy = _load_policy(name)
        env = tt.TabletopEnv(spec)
        if warm:
            from rc_engine.schema import encode_obs
            env.render, env.profile = True, profile
            wobs = encode_obs(env.spec, 0, env.reset(0), 90)
            wobs["episode_id"] = f"warmup-{task_id}"
            for _ in range(warm):
                _safe(lambda: policy.act(dict(wobs)))
        for seed in seeds:
            # paired arms: same container (same GPU), env flags swapped per episode (the policy reads them at call time)
            for arm, kv in (arms or {"": {}}).items():
                keys = {k for a in (arms or {}).values() for k in a}
                for k in keys:
                    os.environ.pop(k, None)
                os.environ.update(kv)
                row = _episode(policy, env, task_id, seed, profile, room, tag=arm)
                row.update(policy=name, commit=POLICIES[name]["commit"], hf_rev=POLICIES[name]["rev"][:7], load_s=load_s,
                           gpu=gpu, nominal=nominal, env=env_kv or {}, arm=arm, arm_env=kv)
                print(json.dumps(row), flush=True)
                rows.append(row)
    return rows


def _seeds(text: str) -> list:
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b) + 1) if b else [int(a)])
    return out


# The 2 public tasks and the 33 variants of expert/planner/variants.py (variants are built in code, so
# the list is kept here for the local entrypoint; the container checks each name against VARIANTS).
ALL_TASKS = (
    "bolt_to_tray,bolt_and_nut_to_fixture,var_bolt_m24_tray,var_bolt_m30_tray,var_bolt_m16_tray,var_nut_m36_pocket,"
    "var_nut_m24_tray,var_nut_m24_pocket,var_nut_m30_pocket,var_nut_m36_tray,var_washer_over_bore_m30,var_nut_m30_tray,"
    "var_washer_over_bore_m24,var_bolt_m24_hole,var_bolt_m16_hole,var_nut_m24_nut_m36_pockets,var_large_of_m16_m30_hole,"
    "var_bolt_m30_hole,var_large_of_m16_m24_hole,var_small_of_m24_m30_hole,var_nut_m30_nut_m36_pockets,"
    "var_nut_m24_nut_m30_pockets,var_washer_on_bolt,var_bolt_m24_nut_m36_fixture,var_bolt_m30_tray_standing,"
    "var_bolt_m30_nut_m36_fixture,var_bolt_m24_nut_m30_fixture,var_bolt_m16_nut_m24_fixture,var_bolt_m30_nut_m30_fixture,"
    "var_bolt_through_washer,var_bolt_m24_nut_m24_fixture,var_bolt_m30_nut_m24_fixture,var_bolt_m24_tray_standing,"
    "var_bolt_m16_nut_m36_fixture,var_bolt_m16_tray_standing"
).split(",")


@app.local_entrypoint()
def main(policy: str = "stanley", tasks: str = "all", seeds: str = "0-3", profile: str = "public", per: int = 2,
         gpu: str = "RTX-PRO-6000", room: str = "", nominal: bool = False, env: str = "", split: int = 1,
         tag: str = "", arms: str = "", fresh: bool = False, warmup: int = 0):
    """`--gpu` pins one GPU type (default: the judge's), because the same seed can score differently on
    different GPU types; `--gpu any` allows the old fallback list (faster to schedule, noisier A/Bs).
    Real-arm proxy: `--room real_cell --nominal --env RC_PERCEPTION_REAL=1` (forced real-mode perception,
    fixture at its nominal pose). `--split N` spreads each task group's seeds over N containers."""
    names = ALL_TASKS if tasks == "all" else tasks.split(",")
    groups = [names[i:i + per] for i in range(0, len(names), per)]
    env_kv = dict(kv.split("=", 1) for kv in env.split(",") if kv)
    if fresh:
        env_kv["RCB_FRESH"] = "1"
    if warmup:
        env_kv["RCB_WARMUP"] = str(warmup)
    # --arms "A:;B:RC_BOLT_HEAD=0;C:RC_X=0|0.68|0" -> paired arms run in the same container ("|" stands for ",")
    arm_map = {}
    for spec in [a for a in arms.split(";") if a]:
        an, _, kvs = spec.partition(":")
        arm_map[an] = dict(kv.split("=", 1) for kv in kvs.split("&") if kv)
        arm_map[an] = {k: v.replace("|", ",") for k, v in arm_map[an].items()}
    all_seeds = _seeds(seeds)
    chunks = [all_seeds[i::split] for i in range(split)] if split > 1 else [all_seeds]
    fn = bench if gpu == "any" else bench.with_options(gpu=gpu)
    print(f"[bench] {policy}: {len(names)} tasks x {len(chunks)} seed chunks in {len(groups) * len(chunks)} containers, "
          f"seeds {seeds}, gpu {gpu}, room {room or '-'}, nominal {nominal}, env {env_kv}", flush=True)
    out = Path.home() / "rc-work/logs" / f"team_bench_{policy}{'_' + tag if tag else ''}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    jobs = [(g, c) for g in groups for c in chunks]
    args = [(policy, g, c, profile, room, nominal, env_kv, arm_map or None) for g, c in jobs]
    with out.open("a") as f:
        for (g, _), res in zip(jobs, fn.starmap(args, return_exceptions=True)):
            got = res if isinstance(res, list) else [{"policy": policy, "task": t, "error": repr(res)[:400]} for t in g]
            f.writelines(json.dumps(r) + "\n" for r in got)
            f.flush()
            rows += got
    ok = [r for r in rows if "score" in r]
    print(json.dumps({"policy": policy, "episodes": len(rows), "success": sum(r["success"] for r in ok),
                      "mean_score": round(sum(r["score"] for r in ok) / max(1, len(ok)), 2),
                      "stops": sum(bool(r.get("protective_stop")) for r in ok),
                      "errors": sum(bool(r.get("error")) for r in rows)}))
