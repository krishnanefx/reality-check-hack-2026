"""Benchmark a teammate's policy on the public tasks plus our variant tasks, in the judge's engine.

Same harness as modal_app/practice_eval.py (judge image, new pack engine, the exact /act observation,
the 90 s /act budget timed on act()), but the policy is a teammate's: their code from a git worktree
(their own rc_sdk first on sys.path) and their weights from Hugging Face at a pinned revision.

Our variant specs (expert/planner/variants.py) are built first, then our packages are dropped from
sys.modules so the teammate's `policy`, `datagen`, `expert` and `rc_sdk` packages import cleanly.

    modal run modal_app/team_bench.py --policy stanley --tasks bolt_to_tray --seeds 0
    modal run modal_app/team_bench.py --policy krishnan --tasks all --seeds 0-3 --per 2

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
    "run54": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
              "rev": "9586bf197d12a1f96055123c3bc928ad94a89c6e", "commit": "89e960d"},
    "c79": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
            "rev": "28fbe259bb589330e05ca352ca8bdc75017e2c46", "commit": "c79d872"},
    "f37": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
            "rev": "28fbe259bb589330e05ca352ca8bdc75017e2c46", "commit": "f37aca4"},
    "f37_a100": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
            "rev": "28fbe259bb589330e05ca352ca8bdc75017e2c46", "commit": "f37aca4 (A100 pinned)"},
    "lean_base": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
            "rev": "28fbe259bb589330e05ca352ca8bdc75017e2c46", "commit": "f37aca4+lean", "env": {}},
    "lean_d20": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
            "rev": "28fbe259bb589330e05ca352ca8bdc75017e2c46", "commit": "f37aca4+lean", "env": {'RC_TIP_DEPTH': '0.020'}},
    "lean_d30": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
            "rev": "28fbe259bb589330e05ca352ca8bdc75017e2c46", "commit": "f37aca4+lean", "env": {'RC_TIP_DEPTH': '0.030'}},
    "lean_g2": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
            "rev": "28fbe259bb589330e05ca352ca8bdc75017e2c46", "commit": "f37aca4+lean", "env": {'RC_BOLT_GAP': '0.002'}},
    "lean_g4": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
            "rev": "28fbe259bb589330e05ca352ca8bdc75017e2c46", "commit": "f37aca4+lean", "env": {'RC_BOLT_GAP': '0.004'}},
    "lean_d20g4": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
            "rev": "28fbe259bb589330e05ca352ca8bdc75017e2c46", "commit": "f37aca4+lean", "env": {'RC_TIP_DEPTH': '0.020', 'RC_BOLT_GAP': '0.004'}},
    "684b5bb": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
            "rev": "28fbe259bb589330e05ca352ca8bdc75017e2c46", "commit": "684b5bb"},
    "ec48e3c": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
            "rev": "28fbe259bb589330e05ca352ca8bdc75017e2c46", "commit": "ec48e3c"},
    "5ababfa": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
            "rev": "28fbe259bb589330e05ca352ca8bdc75017e2c46", "commit": "5ababfa"},
    "c25fbd4": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
            "rev": "28fbe259bb589330e05ca352ca8bdc75017e2c46", "commit": "c25fbd4"},
    "23ff6f2": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
            "rev": "28fbe259bb589330e05ca352ca8bdc75017e2c46", "commit": "23ff6f2"},
    "99bb23b": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
            "rev": "28fbe259bb589330e05ca352ca8bdc75017e2c46", "commit": "99bb23b"},
    "99bb_a100": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
            "rev": "28fbe259bb589330e05ca352ca8bdc75017e2c46", "commit": "99bb23b (A100 pinned)"},
    "0788616": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
            "rev": "28fbe259bb589330e05ca352ca8bdc75017e2c46", "commit": "0788616"},
    "2a929b9": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
            "rev": "28fbe259bb589330e05ca352ca8bdc75017e2c46", "commit": "2a929b9 (A100)"},
    "2a929b9_v6": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
            "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "2a929b9 @v6 976dad6 (A100)"},
    "02a406f": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
            "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "02a406f @v6 (A100)"},
    "16fdbf0": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
            "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "16fdbf0 @v6 (A100)"},
    "5d5d199": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
            "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "5d5d199 (e800b5a parser) @v6 (A100)"},
    "16fd_enf": {"env": {"RC_SAFETY_STOP": "enforce"}, "dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
            "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "16fdbf0 enforce real_cell (A100)"},
    "6f8cf31": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
            "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "6f8cf31 @v6 (A100)"},
    "6f8_enf": {"env": {"RC_SAFETY_STOP": "enforce"}, "dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
            "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "6f8cf31 enforce real_cell (A100)"},
    "02a4_h16": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
            "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "02a406f+head-m16-unstacked (A100)", "env": {"RC_BOLT_HEAD": "m16"}},
    "0788_wg": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
            "rev": "28fbe259bb589330e05ca352ca8bdc75017e2c46", "commit": "0788616+washer-guard (A100)"},
    "0788_a100": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
            "rev": "28fbe259bb589330e05ca352ca8bdc75017e2c46", "commit": "0788616 (A100)"},
    "stc_gate": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
            "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "standtray-clearance on a45eb1a @v6 (A100)"},
    "a45_base": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
            "rev": "976dad6570f98183ce76411530520d5a1fc3dfcf", "commit": "a45eb1a @v6 (A100)"},
    "0788_h16": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
            "rev": "28fbe259bb589330e05ca352ca8bdc75017e2c46", "commit": "0788616+head-m16 (A100)", "env": {"RC_BOLT_HEAD": "m16"}},
    "0788_bel": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
            "rev": "28fbe259bb589330e05ca352ca8bdc75017e2c46", "commit": "0788616 (belief log)"},
    "0788_p16": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
            "rev": "28fbe259bb589330e05ca352ca8bdc75017e2c46", "commit": "0788616+press-m16-only", "env": {"RC_PRESS_ONLY": "bolt_m16"}},
    "0788_p0": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
            "rev": "28fbe259bb589330e05ca352ca8bdc75017e2c46", "commit": "0788616+press-off", "env": {"RC_BOLT_PRESS": "0"}},
    "0788_p0a": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
            "rev": "28fbe259bb589330e05ca352ca8bdc75017e2c46", "commit": "0788616+press-off (A100)", "env": {"RC_BOLT_PRESS": "0"}},
    "05cdeec": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
            "rev": "28fbe259bb589330e05ca352ca8bdc75017e2c46", "commit": "05cdeec"},
    "99bb_h16": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
            "rev": "28fbe259bb589330e05ca352ca8bdc75017e2c46", "commit": "99bb23b+head-m16", "env": {"RC_BOLT_HEAD": "m16"}},
    "f7b0e60": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
            "rev": "28fbe259bb589330e05ca352ca8bdc75017e2c46", "commit": "f7b0e60"},
    "4138b2f": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
            "rev": "28fbe259bb589330e05ca352ca8bdc75017e2c46", "commit": "4138b2f"},
    "23ff_head": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
            "rev": "28fbe259bb589330e05ca352ca8bdc75017e2c46", "commit": "23ff6f2+RC_BOLT_HEAD", "env": {"RC_BOLT_HEAD": "1"}},
    "5ab_w1": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
            "rev": "28fbe259bb589330e05ca352ca8bdc75017e2c46", "commit": "5ababfa+washer-0.001"},
    "s31": {"dirs": ["policy", "datagen", "perception", "rc_sdk"], "repo": "Stanleyhoo1/rc-scripted",
            "rev": "28fbe259bb589330e05ca352ca8bdc75017e2c46", "commit": "31bccb6"},
    "krishnan": {"dirs":["policy", "expert", "rc_sdk"], "repo": "Krishnan231/reality-check-policy",
                 "rev": "7df28a1c4e9908a571ec9d0e83f2c7ed610623a1", "commit": "a43552d"},
}
PUBLIC = ["bolt_to_tray", "bolt_and_nut_to_fixture"]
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
SUITES = Path(os.environ.get("RC_SUITES", "/nonexistent"))
if SUITES.is_dir():
    image = image.add_local_dir(SUITES, "/opt/suites")
for _d in OURS:
    image = image.add_local_dir(REPO / _d, f"/opt/ours/{_d}", ignore=IGNORE)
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

    names = [*PUBLIC, *VARIANTS] if tasks == ["all"] else tasks
    specs = {}
    for t in names:
        if t.endswith(".json"):  # a task-pack JSON from the mounted suites (hx_*, rt_*, x_*)
            from rc_engine.tasks.tabletop import TableTask
            path = Path("/opt/suites") / t
            specs[t] = TableTask.from_pack(json.loads(path.read_text()), path.parent)
        else:
            specs[t] = task(t)
    sys.path.remove("/opt/ours")
    for mod in [m for m in sys.modules if m.split(".")[0] in OURS]:
        del sys.modules[mod]
    return specs


def _load_policy(name: str):
    import importlib
    import sys

    from huggingface_hub import snapshot_download

    p = POLICIES[name]
    os.environ.update(p.get("env", {}))  # per-policy overrides (sweeps)
    weights = snapshot_download(p["repo"], revision=p["rev"], local_dir=f"/tmp/weights/{name}")
    os.environ["RC_WEIGHTS_DIR"] = weights
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    root = f"/opt/teams/{name}"
    sys.path[:0] = [root, f"{root}/rc_sdk"]
    entry = json.loads(Path(root, "manifest.json").read_text())["entry_point"]
    mod, _, cls = entry.partition(":")
    policy = getattr(importlib.import_module(mod), cls)()
    policy.load()
    return policy


def _episode(policy, env, task_id: str, seed: int, profile: str, room: str = "") -> dict:
    import time
    import traceback

    from rc_engine.schema import JointDelta, encode_obs

    env.render = True
    env.profile = profile
    raw = env.reset(seed, {"profile": profile, "room": room}) if room else env.reset(seed)
    episode_id = f"bench-{task_id}-{seed}-{profile}{'-' + room if room else ''}"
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
    try:
        quality = [[round(float(q), 3), lim] for q, lim in (env.goal_quality(g) for g in env.task.goals)]
    except Exception as exc:  # engine without goal_quality
        quality = repr(exc)[:80]
    belief = None
    try:  # the policy's final fixture / seat estimates vs the truth (scripted policies with a PolicyWorld)
        import math as _m
        wf, ef = policy.world.fixture_pose, env.fixture_pose
        belief = {"fixture_mm_deg": [round((wf.x - ef.x) * 1e3, 2), round((wf.y - ef.y) * 1e3, 2),
                                     round(_m.degrees((wf.yaw - ef.yaw + _m.pi) % (2 * _m.pi) - _m.pi), 2)]}
        for g in env.task.goals:
            if g.seat and g.seat in env.seats and g.seat in policy.world.seats:
                bs, ts = policy.world.seats[g.seat].xy, env.seats[g.seat].xy
                belief[g.seat] = round(1e3 * _m.hypot(bs[0] - ts[0], bs[1] - ts[1]), 2)
    except Exception as exc:
        belief = repr(exc)[:80]
    stop = getattr(env, "protective_stop", None)
    return {"task": task_id, "seed": seed, "profile": profile, "room": room,
            "success": bool(result is not None and result.success and error is None),
            "score": round(float(result.score), 2) if result is not None and error is None else 0.0,
            "steps": env.step_count, "goals_met": [bool(g.met) for g in ev.goals],
            "violations": list(ev.violations), "protective_stop": stop,
            "act_s": round(act_s, 1), "calls": calls, "act_max_s": round(worst, 3),
            "over_budget": act_s > ACT_BUDGET_S, "wall_s": round(time.time() - t_ep, 1),
            "instruction": env.spec.sentence(), "error": error, "quality": quality, "belief": belief}


_GPU = [os.environ["RC_BENCH_GPU"]] if os.environ.get("RC_BENCH_GPU") else ["RTX-PRO-6000", "L40S", "A100-40GB", "L4"]


@app.function(image=image, gpu=_GPU, cpu=8.0, memory=32768, timeout=3 * 3600)
def bench(name: str, tasks: list, seeds: list, profile: str = "public", room: str = "") -> list:
    import subprocess
    import time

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
    for task_id, spec in specs.items():
        env = tt.TabletopEnv(spec)
        for seed in seeds:
            row = _episode(policy, env, task_id, seed, profile, room)
            row.update(policy=name, commit=POLICIES[name]["commit"], hf_rev=POLICIES[name]["rev"][:7], load_s=load_s, gpu=gpu)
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
         room: str = ""):
    names = ALL_TASKS if tasks == "all" else tasks.split(",")
    groups = [names[i:i + per] for i in range(0, len(names), per)]
    print(f"[bench] {policy}: {len(names)} tasks in {len(groups)} containers, seeds {seeds}", flush=True)
    out = Path.home() / "rc-work/logs" / f"team_bench_{policy}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    args = [(policy, g, _seeds(seeds), profile, room) for g in groups]
    with out.open("a") as f:
        for g, res in zip(groups, bench.starmap(args, return_exceptions=True)):
            got = res if isinstance(res, list) else [{"policy": policy, "task": t, "error": repr(res)[:400]} for t in g]
            f.writelines(json.dumps(r) + "\n" for r in got)
            f.flush()
            rows += got
    ok = [r for r in rows if "score" in r]
    print(json.dumps({"policy": policy, "episodes": len(rows), "success": sum(r["success"] for r in ok),
                      "mean_score": round(sum(r["score"] for r in ok) / max(1, len(ok)), 2),
                      "stops": sum(bool(r.get("protective_stop")) for r in ok),
                      "errors": sum(bool(r.get("error")) for r in rows)}))
