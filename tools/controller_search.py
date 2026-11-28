"""Tune the scripted controller against noisy part poses; see docs/CONTROLLER_SEARCH.md."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path

import modal
import numpy as np

from policy.controller import DEFAULT_PARAMS, Expert, axis_rot

REPO = Path(__file__).resolve().parents[1]
KIT_ENGINE = Path(os.environ.get("RC_KIT_ENGINE", Path.home() / "Downloads/reality-check-practice/engine")).expanduser().resolve()
PUBLIC_TASKS = ("bolt_to_tray", "bolt_and_nut_to_fixture")
PACK_DIR = REPO / "tasks"
WORKERS = 100
MAX_STEPS = 1200
HOLDOUT_SEED_START = 30
NOISE_SIGMA = {
    "position_bias_m": (0.003, 0.003, 0.002),
    "position_jitter_m": (0.002, 0.002, 0.001),
    "rotation_bias_rad": math.radians(3),
    "rotation_jitter_rad": math.radians(2),
    "jitter_interval_steps": 5,
}
SEARCH_SPACE = {
    "vertical_depth": (0.022, 0.026, 0.030, 0.034, 0.038),
    "tray_shank_fraction": (0.24, 0.30, 0.35, 0.40, 0.46),
    "washer_grasp_z": (0.025, 0.027, 0.028, 0.030, 0.032),
    "pad_floor": (0.035, 0.037, 0.039, 0.041),
    "lift_z": (0.19, 0.22, 0.25, 0.28),
    "bolt_release_above": (0.004, 0.006, 0.008, 0.010),
    "translation_per_step": (0.008, 0.010, 0.012, 0.014, 0.016),
    "held_rotation_per_step": (0.018, 0.024, 0.030, 0.036),
}


def require_kit() -> None:
    if not (KIT_ENGINE / "rc_engine").is_dir():
        raise SystemExit(f"Practice engine missing at {KIT_ENGINE}; set RC_KIT_ENGINE to the kit's engine directory.")


class PoseNoise:
    """Per-part bias and temporally correlated pose jitter; shared across candidates for an episode."""

    def __init__(self, task: str, seed: int, scale: float) -> None:
        self.task, self.seed, self.scale = task, seed, scale
        self.offsets: dict = {}

    def offsets_for(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        if name not in self.offsets:
            key = f"{self.task}/{self.seed}/{name}".encode()
            rng = np.random.default_rng(int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little"))
            sigma = NOISE_SIGMA
            interval = sigma["jitter_interval_steps"]
            frames = MAX_STEPS // interval + 2
            pos = (rng.normal(size=3) * sigma["position_bias_m"]
                   + rng.normal(size=(frames, 3)) * sigma["position_jitter_m"])
            rot = (rng.normal(size=3) * sigma["rotation_bias_rad"]
                   + rng.normal(size=(frames, 3)) * sigma["rotation_jitter_rad"])
            self.offsets[name] = pos * self.scale, rot * self.scale
        return self.offsets[name]

    def apply(self, scene):
        if not self.scale:
            return scene
        index, remainder = divmod(scene.step, NOISE_SIGMA["jitter_interval_steps"])
        fraction = remainder / NOISE_SIGMA["jitter_interval_steps"]
        parts = {}
        for name, part in scene.parts.items():
            pos, rot = self.offsets_for(name)
            delta = (1 - fraction) * rot[index] + fraction * rot[index + 1]
            angle = float(np.linalg.norm(delta))
            R = axis_rot(delta / angle, angle) @ part.R if angle else part.R
            parts[name] = replace(part, pos=part.pos + (1 - fraction) * pos[index] + fraction * pos[index + 1], R=R)
        return replace(scene, parts=parts)


def evaluate_episode(task: str, seed: int, candidate: str, overrides: dict, profile: str, noise_scale: float) -> dict:
    require_kit()
    if str(KIT_ENGINE) not in sys.path:
        sys.path.insert(0, str(KIT_ENGINE))
    from expert.scripted import SimWorld
    from tools.gen_dataset import load_eval_profile, make_env

    class NoisyWorld(SimWorld):
        perceived = None

        @property
        def scene(self):
            scene = super().scene
            if self.perceived is None or self.perceived.step != scene.step:
                self.perceived = noise.apply(scene)
            return self.perceived

    start = time.perf_counter()
    gc.collect()
    if profile == "eval":
        load_eval_profile(PACK_DIR)
    env = make_env(task)
    env.render = False
    noise = PoseNoise(task, seed, noise_scale)
    world = NoisyWorld(env)
    world.reset(seed, MAX_STEPS, profile=profile)
    Expert(world, params=replace(DEFAULT_PARAMS, **overrides)).run()
    return {"task": task, "seed": seed, "candidate": candidate, "finished": bool(world.last.success),
            "steps": world.steps, "wall_s": time.perf_counter() - start}


def candidates(count: int) -> dict[str, dict]:
    rng = np.random.default_rng(0)
    result: dict[str, dict] = {"default": {}}
    seen = {tuple(getattr(DEFAULT_PARAMS, k) for k in SEARCH_SPACE)}
    while len(result) < count:
        values = tuple(float(rng.choice(choices)) for choices in SEARCH_SPACE.values())
        if values not in seen:
            result[f"candidate_{len(result):02}"] = dict(zip(SEARCH_SPACE, values))
            seen.add(values)
    return result


def rate(rows: list[dict]) -> dict:
    n, wins = len(rows), sum(row["finished"] for row in rows)
    p = wins / n
    z = 1.96
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return {"finished": wins, "episodes": n, "rate": p, "wilson_95": [max(0., centre - radius),
            min(1., centre + radius)], "mean_wall_s": float(np.mean([row["wall_s"] for row in rows]))}


def paired_report(baseline: list[dict], contender: list[dict]) -> dict:
    scores = {(row["task"], row["seed"]): int(row["finished"]) for row in baseline}
    by_seed = defaultdict(list)
    for row in contender:
        by_seed[row["seed"]].append(int(row["finished"]) - scores[row["task"], row["seed"]])
    seed_deltas = np.array([np.mean(by_seed[seed]) for seed in sorted(by_seed)])
    rng = np.random.default_rng(1)
    bootstrap = rng.choice(seed_deltas, (10_000, len(seed_deltas))).mean(axis=1)
    return {"default": rate(baseline), "winner": rate(contender), "delta": float(seed_deltas.mean()),
            "paired_bootstrap_95": np.quantile(bootstrap, [0.025, 0.975]).tolist()}


def run_search(evaluate, tasks: str, profile: str, noise_scale: float, count: int, tune_seeds: int,
               holdout_seeds: int, output: str, *, holdout_seed_start: int = HOLDOUT_SEED_START) -> dict:
    require_kit()
    all_tasks = (*PUBLIC_TASKS, *(p.stem for p in sorted(PACK_DIR.glob("x_*.json"))))
    selected = all_tasks if tasks == "all" else tuple(dict.fromkeys(tasks.split(",")))
    if not set(selected) <= set(all_tasks):
        raise SystemExit(f"Unknown tasks: {', '.join(sorted(set(selected) - set(all_tasks)))}")
    if (not 1 <= count <= 1000 or tune_seeds < 1 or holdout_seeds < 2
            or not math.isfinite(noise_scale) or noise_scale < 0 or profile not in {"public", "eval"}):
        raise SystemExit("Require 1–1000 candidates, >=1 tuning seed, >=2 holdout seeds, nonnegative noise, public/eval.")
    if count > 1 and holdout_seed_start < tune_seeds:
        raise SystemExit("Holdout seed start must be at least the number of tuning seeds.")
    output_path = Path(output) if output else None
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
    configs = candidates(count)

    def collect(names, seeds):
        jobs = ((task, seed, name, configs[name], profile, noise_scale)
                for name in names for task in selected for seed in seeds)
        rows = defaultdict(list)
        for row in evaluate(jobs):
            rows[row["candidate"]].append(row)
        return rows

    tuning = collect(configs, range(tune_seeds))
    leaderboard = {name: rate(tuning[name]) for name in configs}
    winner = max(leaderboard, key=lambda name: leaderboard[name]["rate"])
    report = {"tasks": selected, "profile": profile, "noise_scale": noise_scale, "noise_sigma": NOISE_SIGMA,
              "default_params": asdict(DEFAULT_PARAMS),
              "max_steps": MAX_STEPS, "tuning_seeds": [0, tune_seeds - 1], "tuning": leaderboard,
              "tuning_default_per_task": {task: rate([row for row in tuning["default"] if row["task"] == task])
                                          for task in selected},
              "winner": winner, "winner_overrides": configs[winner], "recommend_update": False}
    rows = {"tuning": tuning}
    if winner != "default":
        seeds = range(holdout_seed_start, holdout_seed_start + holdout_seeds)
        holdout = collect(("default", winner), seeds)
        report["holdout_seeds"] = [seeds.start, seeds.stop - 1]
        report["holdout"] = paired_report(holdout["default"], holdout[winner])
        report["holdout_per_task"] = {
            task: paired_report([row for row in holdout["default"] if row["task"] == task],
                                [row for row in holdout[winner] if row["task"] == task])
            for task in selected
        }
        report["recommend_update"] = report["holdout"]["paired_bootstrap_95"][0] > 0
        rows["holdout"] = holdout
    if output_path is not None:
        output_path.write_text(json.dumps({"summary": report, "configs": configs, **rows}, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return report


app = modal.App("rc-controller-search")
image = (modal.Image.debian_slim(python_version="3.12").apt_install("libgl1")
         .pip_install("mujoco==4.0.1", "numpy", "pillow")
         .env({"RC_KIT_ENGINE": "/opt/practice", "PYTHONPATH": "/root", "OPENBLAS_NUM_THREADS": "1",
               "OMP_NUM_THREADS": "1", "MUJOCO_GL": "disable"}))
if (KIT_ENGINE / "rc_engine").is_dir():
    if (KIT_ENGINE / "pyproject.toml").is_file():
        image = image.pip_install_from_pyproject(str(KIT_ENGINE / "pyproject.toml"))
    image = image.add_local_dir(KIT_ENGINE / "rc_engine", "/opt/practice/rc_engine",
                                ignore=["**/__pycache__/**", "**/*.pyc"])
for directory in ("policy", "expert", "tools", "tasks"):
    image = image.add_local_dir(REPO / directory, f"/root/{directory}", ignore=["**/__pycache__/**", "**/*.pyc"])


@app.function(image=image, cpu=1.0, memory=4096, max_containers=WORKERS, timeout=300, include_source=False)
def remote_episode(task: str, seed: int, candidate: str, overrides: dict, profile: str, noise_scale: float) -> dict:
    return evaluate_episode(task, seed, candidate, overrides, profile, noise_scale)


@app.local_entrypoint()
def main(tasks: str = "all", variation_profile: str = "eval", noise_scale: float = 1.0, count: int = 24,
         tune_seeds: int = 6, holdout_seeds: int = 24, output: str = "",
         holdout_seed_start: int = HOLDOUT_SEED_START) -> None:
    run_search(remote_episode.starmap, tasks, variation_profile, noise_scale, count, tune_seeds, holdout_seeds, output,
               holdout_seed_start=holdout_seed_start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the baseline smoke test in-process, without Modal.")
    parser.add_argument("--tasks", default="all")
    parser.add_argument("--profile", default="eval")
    parser.add_argument("--noise-scale", type=float, default=1.0)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--output", default="")
    args = parser.parse_args()
    run_search(lambda jobs: (evaluate_episode(*job) for job in jobs), args.tasks, args.profile, args.noise_scale,
               1, args.seeds, 2, args.output)
