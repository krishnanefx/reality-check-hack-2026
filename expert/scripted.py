"""Scripted expert for the Reality Check tasks, run in-process against the practice simulator.

The planning lives in `policy/controller.py` and reads only a `SceneState`. Here that state is the
simulator's *true* state (`policy/scene.py: scene_from_env`), which a judged policy never sees. Uses:
measuring the controller, and generating demonstrations (`record.py`).

Run from the kit's engine folder so `rc_engine` imports:
    cd ~/Downloads/reality-check-practice/engine
    PYTHONPATH=. MUJOCO_GL=cgl .venv/bin/python "<repo>/expert/scripted.py" --task bolt_to_tray --seeds 0-7
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rc_engine import cell  # noqa: E402
from rc_engine.embodiment import GRIPPERFRAME, robot_spec  # noqa: E402
from rc_engine.schema import JointDelta  # noqa: E402
from rc_engine.tasks.tabletop import TableTask, TabletopEnv  # noqa: E402
from rc_engine.tasks.variation import load_eval_profile  # noqa: E402

from policy import controller  # noqa: E402
from policy.scene import SceneState, scene_from_env  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
PACK_DIR = REPO / "tasks"
PUBLIC_TASKS = ("bolt_to_tray", "bolt_and_nut_to_fixture")
_ARM = None


def make_env(task: str, profile: str = "public") -> TabletopEnv:
    """A public task by name, or one of our guesses (tasks/<name>.json). `profile` is "public" or "eval"."""
    if profile == "eval":
        load_eval_profile(PACK_DIR)
    if task in PUBLIC_TASKS:
        env = TabletopEnv(task)
    else:
        env = TabletopEnv(TableTask.from_pack(json.loads((PACK_DIR / f"{task}.json").read_text()), PACK_DIR))
    env.profile_name = profile
    return env


def arm_model():
    """The arm + gripper alone, compiled from the engine's own spec (same world frame as the full scene)."""
    global _ARM
    if _ARM is None:
        spec = robot_spec()
        spec.body("base_link").pos = [0.0, 0.0, cell.BASE_Z]  # as the scene build does (table top = world z 0)
        _ARM = spec.compile()
    return _ARM


def parse_seeds(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


class SimWorld:
    """`controller.Expert`'s world backed by a live TabletopEnv and its true state."""

    def __init__(self, env: TabletopEnv) -> None:
        self.env = env
        self.model = arm_model()
        self.tip = self.model.site(GRIPPERFRAME).id

    def reset(self, seed: int, max_steps: int, recorder=None) -> None:
        prof = getattr(self.env, "profile_name", "public")
        self.obs = self.env.reset(seed, {"profile": prof} if prof != "public" else None)
        self.last = None
        self.steps, self.max_steps, self.recorder = 0, max_steps, recorder
        self._scene: SceneState | None = None

    @property
    def target(self) -> np.ndarray:
        return np.array(self.env.target)

    @property
    def q(self) -> np.ndarray:
        return np.array(self.env.data.qpos[:controller.NJ])

    @property
    def gripper(self) -> float:
        return float(self.obs.gripper)

    @property
    def scene(self) -> SceneState:
        if self._scene is None or self._scene.step != self.env.step_count:
            self._scene = scene_from_env(self.env)
        return self._scene

    def step(self, dq: np.ndarray, grip: float) -> bool:
        before = self.obs
        self.last = self.env.step(JointDelta(tuple(float(v) for v in dq), grip))
        self.obs = self.last.obs
        self.steps += 1
        if self.recorder is not None:  # (observation the action was chosen from, joint step sent, gripper)
            self.recorder(before, np.asarray(dq, dtype=float), grip)
        return not (self.last.done or self.steps >= self.max_steps)


class Expert:
    """Runs the controller on one seed at a time and summarises the result."""

    def __init__(self, env: TabletopEnv) -> None:
        self.env = env
        self.world = SimWorld(env)

    def run(self, seed: int, max_steps: int = 1200, verbose: bool = False, recorder=None) -> dict:
        self.world.reset(seed, max_steps, recorder)
        kinds = controller.Expert(self.world).run(verbose=verbose)
        r, env = self.world.last, self.env
        return {"seed": seed, "start": "+".join(kinds), "steps": self.world.steps, "success": bool(r.success),
                "score": round(float(r.score), 2), "quality": round(float(r.quality), 2),
                "limit": r.quality_limit,
                "placed": "".join("Y" if env._goal_ok(g) else "n" for g in env.task.goals)}


def _work(job: tuple) -> dict:
    task, profile, seed, render = job
    global _ENVS
    try:
        _ENVS
    except NameError:
        _ENVS = {}
    key = (task, profile)
    if key not in _ENVS:
        env = make_env(task, profile)
        env.render = render
        _ENVS[key] = Expert(env)
    t = time.time()
    try:
        r = _ENVS[key].run(seed)
    except Exception as e:  # keep the sweep going; count as a failure
        r = {"seed": seed, "success": False, "score": 0.0, "placed": "", "error": repr(e)[:200]}
        _ENVS.pop(key, None)
    r.update(task=task, profile=profile, wall_s=round(time.time() - t, 1))
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="bolt_to_tray", help="comma list; a public task or tasks/<name>.json, or 'all'")
    ap.add_argument("--profile", default="public", help="comma list of public,eval")
    ap.add_argument("--seeds", default="0-7")
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--render", action="store_true", help="render camera images (slower)")
    ap.add_argument("--out", default="", help="write every episode row here as JSON lines")
    args = ap.parse_args()
    tasks = list(PUBLIC_TASKS) + sorted(p.stem for p in PACK_DIR.glob("x_*.json")) if args.task == "all" \
        else args.task.split(",")
    jobs = [(t, pr, sd, args.render) for t in tasks for pr in args.profile.split(",") for sd in parse_seeds(args.seeds)]
    if args.procs > 1 and not args.verbose:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(args.procs) as pool:
            it = pool.imap_unordered(_work, jobs, chunksize=1)
            rows = list(it)
    else:
        rows = []
        for j in jobs:
            if args.verbose:
                env = make_env(j[0], j[1])
                env.render = args.render
                r = Expert(env).run(j[2], verbose=True)
                r.update(task=j[0], profile=j[1])
            else:
                r = _work(j)
            print(r, flush=True)
            rows.append(r)
    if args.out:
        with open(args.out, "w") as f:
            for r in sorted(rows, key=lambda r: (r["task"], r["profile"], r["seed"])):
                f.write(json.dumps(r) + "\n")
    for t in tasks:
        for pr in args.profile.split(","):
            rs = [r for r in rows if r["task"] == t and r["profile"] == pr]
            if rs:
                fails = sorted(r["seed"] for r in rs if not r["success"])
                print(f"SUMMARY {t} [{pr}]: {sum(r['success'] for r in rs)}/{len(rs)} success, mean score "
                      f"{np.mean([r['score'] for r in rs]):.2f}  fails {fails}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
