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
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rc_engine import cell  # noqa: E402
from rc_engine.embodiment import GRIPPERFRAME, robot_spec  # noqa: E402
from rc_engine.schema import JointDelta  # noqa: E402
from rc_engine.tasks.tabletop import TabletopEnv  # noqa: E402

from policy import controller  # noqa: E402
from policy.scene import SceneState, scene_from_env  # noqa: E402

_ARM = None


def arm_model():
    """The arm + gripper alone, compiled from the engine's own spec (same world frame as the full scene)."""
    global _ARM
    if _ARM is None:
        spec = robot_spec()
        spec.body("base_link").pos = [0.0, 0.0, cell.BASE_Z]  # as the scene build does (table top = world z 0)
        _ARM = spec.compile()
    return _ARM


REPO = Path(__file__).resolve().parents[1]
PUBLIC_TASKS = ("bolt_to_tray", "bolt_and_nut_to_fixture")


def load_task(task: str):
    """A public task id, a path to a task-pack JSON, or a pack name: x_* (tasks/) or hx_* (tasks/pack/)."""
    from rc_engine.tasks.tabletop import TableTask
    path = Path(task)
    if not task.endswith(".json"):
        if task in PUBLIC_TASKS:
            return task
        path = REPO / "tasks" / ("pack" if task.startswith("hx_") else "") / f"{task}.json"
    return TableTask.from_pack(json.loads(path.read_text()), path.parent)


def make_env(task: str, profile: str = "public") -> TabletopEnv:
    if profile == "eval":
        from rc_engine.tasks.variation import load_eval_profile
        load_eval_profile(REPO / "tasks")
    env = TabletopEnv(load_task(task))
    env.profile_name = profile
    return env


def all_tasks() -> list[str]:
    return [*PUBLIC_TASKS, *sorted(p.stem for p in (REPO / "tasks").glob("x_*.json")),
            *sorted(p.stem for p in (REPO / "tasks" / "pack").glob("hx_*.json"))]


def parse_seeds(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


@dataclass
class Noise:
    """Perception-like error added to the true scene: a fixed error per part and per episode (a bias, as a
    vision model's would be), and one rigid shift and turn of the whole fixture."""

    part_mm: float = 0.0      # part position error, horizontal magnitude (z gets a third of it)
    part_deg: float = 0.0     # part yaw error (about world z)
    fixture_mm: float = 0.0   # fixture position error, horizontal magnitude
    fixture_deg: float = 0.0  # fixture yaw error

    def any(self) -> bool:
        return any((self.part_mm, self.part_deg, self.fixture_mm, self.fixture_deg))

    def draw(self, seed: int, names) -> dict:
        rng = np.random.default_rng(10_000 + seed)
        def vec(mm):
            a = rng.uniform(0, 2 * math.pi)
            return np.array([math.cos(a), math.sin(a), rng.choice([-1, 1]) / 3]) * mm / 1000
        return {"parts": {n: (vec(self.part_mm), math.radians(self.part_deg) * rng.choice([-1, 1]))
                          for n in sorted(names)},
                "fixture": (vec(self.fixture_mm)[:2], math.radians(self.fixture_deg) * rng.choice([-1, 1]))}

    @staticmethod
    def apply(scene: SceneState, draw: dict) -> SceneState:
        for n, p in scene.parts.items():
            dp, dyaw = draw["parts"].get(n, (np.zeros(3), 0.0))
            p.pos = p.pos + dp
            p.R = controller.axis_rot(np.array([0.0, 0.0, 1.0]), dyaw) @ p.R
        shift, dyaw = draw["fixture"]
        centre = np.mean([s.xy for s in scene.seats.values()], axis=0)
        c, s_ = math.cos(dyaw), math.sin(dyaw)
        for seat in scene.seats.values():
            d = np.array(seat.xy) - centre
            xy = centre + np.array([c * d[0] - s_ * d[1], s_ * d[0] + c * d[1]]) + shift
            seat.xy = (float(xy[0]), float(xy[1]))
            seat.yaw += dyaw
            seat.flat_normal_yaw += dyaw
        return scene


class SimWorld:
    """`controller.Expert`'s world backed by a live TabletopEnv and its true state (plus optional noise)."""

    def __init__(self, env: TabletopEnv, noise: Noise | None = None) -> None:
        self.env = env
        self.model = arm_model()
        self.tip = self.model.site(GRIPPERFRAME).id
        self.noise = noise or Noise()

    def reset(self, seed: int, max_steps: int, recorder=None, *, profile: str | None = None) -> None:
        prof = profile if profile is not None else getattr(self.env, "profile_name", "public")
        self.obs = self.env.reset(seed, {"profile": prof} if prof != "public" else None)
        self.last = None
        self.steps, self.max_steps, self.recorder = 0, max_steps, recorder
        self._scene: SceneState | None = None
        self._draw = self.noise.draw(seed, self.env._parts) if self.noise.any() else None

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
            if self._draw is not None:
                self._scene = Noise.apply(self._scene, self._draw)
        return self._scene

    def wrist_rgb(self) -> np.ndarray:
        img = self.obs.images.get("wrist")
        return img if img is not None else self.env._grab(self.env.data, "wrist", (640, 360))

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

    def __init__(self, env: TabletopEnv, noise: Noise | None = None, freeze: bool = False) -> None:
        self.env = env
        self.freeze = freeze
        self.world = SimWorld(env, noise)

    def run(self, seed: int, max_steps: int = 1200, verbose: bool = False, recorder=None) -> dict:
        self.world.reset(seed, max_steps, recorder)
        kinds = controller.Expert(self.world, self.freeze).run(verbose=verbose)
        r, env = self.world.last, self.env
        return {"seed": seed, "start": "+".join(kinds), "steps": self.world.steps, "success": bool(r.success),
                "score": round(float(r.score), 2), "quality": round(float(r.quality), 2),
                "limit": r.quality_limit,
                "force_n": round(float(env.safety_peaks.get("tcp_force_n", 0.0)), 1),
                "power_w": round(float(env.safety_peaks.get("power_w", 0.0)), 1),
                "placed": "".join("Y" if env._goal_ok(g) else "n" for g in env.task.goals),
                "stop": getattr(env, "protective_stop", None)}


_EX: dict = {}


def _work(job: tuple) -> dict:
    task, profile, seed, render, nz, freeze = job
    key = (task, profile)
    if key not in _EX:
        env = make_env(task, profile)
        env.render = render
        _EX[key] = Expert(env, Noise(*nz), freeze)
    t = time.time()
    try:
        r = _EX[key].run(seed)
    except Exception as e:  # keep the sweep going; counts as a failure
        r = {"seed": seed, "success": False, "score": 0.0, "placed": "", "error": repr(e)[:200]}
        _EX.pop(key, None)
    r.update(task=task, profile=profile, wall_s=round(time.time() - t, 1))
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="bolt_to_tray", help="comma list: public id, x_*/hx_* name, .json path, or 'all'")
    ap.add_argument("--profile", default="public", help="comma list of public,eval")
    ap.add_argument("--seeds", default="0-7")
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--out", default="", help="write every episode as JSON lines")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--render", action="store_true", help="render camera images (slower)")
    ap.add_argument("--noise-part-mm", type=float, default=0.0, help="per-part position error (bias)")
    ap.add_argument("--noise-part-deg", type=float, default=0.0, help="per-part yaw error (bias)")
    ap.add_argument("--noise-fixture-mm", type=float, default=0.0, help="fixture position error")
    ap.add_argument("--noise-fixture-deg", type=float, default=0.0, help="fixture yaw error")
    ap.add_argument("--freeze-inhand", action="store_true",
                    help="after a grasp, take the held part's pose from the hand, not the live scene (camera-policy mode)")
    ap.add_argument("--quiet", action="store_true", help="only the summary lines")
    args = ap.parse_args()
    tasks = all_tasks() if args.task == "all" else args.task.split(",")
    profiles = args.profile.split(",")
    nz = (args.noise_part_mm, args.noise_part_deg, args.noise_fixture_mm, args.noise_fixture_deg)
    jobs = [(t, pr, sd, args.render, nz, args.freeze_inhand) for t in tasks for pr in profiles for sd in parse_seeds(args.seeds)]
    rows = []
    if args.procs > 1 and not args.verbose:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(args.procs) as pool:
            for r in pool.imap_unordered(_work, jobs, chunksize=1):
                rows.append(r)
                if not args.quiet:
                    print(r, flush=True)
    else:
        for j in jobs:
            if args.verbose:
                env = make_env(j[0], j[1])
                env.render = args.render
                r = Expert(env, Noise(*nz), args.freeze_inhand).run(j[2], verbose=True)
                r.update(task=j[0], profile=j[1])
            else:
                r = _work(j)
            rows.append(r)
            if not args.quiet:
                print(r, flush=True)
    if args.out:
        with open(args.out, "w") as f:
            for r in sorted(rows, key=lambda r: (r["task"], r["profile"], r["seed"])):
                f.write(json.dumps(r) + "\n")
    for t in tasks:
        for pr in profiles:
            rs = [r for r in rows if r["task"] == t and r["profile"] == pr]
            fails = sorted(r["seed"] for r in rs if not r["success"])
            over = sum(r.get("force_n", 0) > 150 for r in rs)
            stops = [(r["seed"], (r.get("stop") or {}).get("limit")) for r in rs if r.get("stop")]
            print(f"SUMMARY {t} [{pr}]: {sum(r['success'] for r in rs)}/{len(rs)} success, mean score "
                  f"{np.mean([r['score'] for r in rs]):.2f}  force>150N {over}/{len(rs)}  fails {fails}  STOPS {len(stops)} {stops}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
