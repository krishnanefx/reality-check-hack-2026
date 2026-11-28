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

import numpy as np

from policy.controller import DEFAULT_PARAMS, Expert, axis_rot

REPO = Path(__file__).resolve().parents[1]
KIT_ENGINE = Path(os.environ.get("RC_KIT_ENGINE", Path.home() / "Downloads/reality-check-practice/engine")).expanduser().resolve()
PUBLIC_TASKS = ("bolt_to_tray", "bolt_and_nut_to_fixture")
PACK_DIR = REPO / "tasks"
MAX_STEPS = 1200
HOLDOUT_SEED_START = 150
CONDITIONS = {"eval-noisy": ("eval", 1.0), "eval-clean": ("eval", 0.0),
              "public-noisy": ("public", 1.0), "public-clean": ("public", 0.0)}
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
    "washer_grasp_z": (0.028, 0.032, 0.036, 0.038, 0.040, 0.042, 0.044),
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
        engine_s = 0.0

        @property
        def scene(self):
            scene = super().scene
            if self.perceived is None or self.perceived.step != scene.step:
                self.perceived = noise.apply(scene)
            return self.perceived

        def step(self, dq, grip):
            start = time.perf_counter()
            result = super().step(dq, grip)
            self.engine_s += time.perf_counter() - start
            return result

    start = time.perf_counter()
    gc.collect()
    if profile == "eval":
        load_eval_profile(PACK_DIR)
    env = make_env(task)
    env.render = False
    noise = PoseNoise(task, seed, noise_scale)
    world = NoisyWorld(env)
    world.reset(seed, MAX_STEPS, profile=profile)
    controller = Expert(world, params=replace(DEFAULT_PARAMS, **overrides))
    control_start = time.perf_counter()
    controller.run()
    stop = time.perf_counter()
    return {"task": task, "seed": seed, "candidate": candidate, "profile": profile, "noise_scale": noise_scale,
            "finished": bool(world.last.success), "score": float(world.last.score), "quality": float(world.last.quality),
            "steps": world.steps, "wall_s": stop - start, "controller_s": stop - control_start - world.engine_s}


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


def metrics(rows: list[dict]) -> dict:
    n, wins = len(rows), sum(row["finished"] for row in rows)
    p = wins / n
    z = 1.96
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    result = {"finished": wins, "episodes": n, "rate": p,
              "wilson_95": [max(0., centre - radius), min(1., centre + radius)]}
    for key in ("score", "quality", "steps", "wall_s", "controller_s"):
        values = [row[key] for row in rows]
        result[f"mean_{key}"] = float(np.mean(values))
        if key in {"steps", "wall_s", "controller_s"}:
            result[f"p95_{key}"] = float(np.quantile(values, 0.95))
            result[f"max_{key}"] = max(values)
    return result


def paired_report(baseline: list[dict], contender: list[dict]) -> dict:
    fields = ("finished", "score", "quality", "steps", "wall_s", "controller_s")
    scores = {(row["task"], row["seed"]): row for row in baseline}
    by_seed = defaultdict(list)
    for row in contender:
        ref = scores[row["task"], row["seed"]]
        by_seed[row["seed"]].append([float(row[field]) - float(ref[field]) for field in fields])
    seed_deltas = np.array([np.mean(by_seed[seed], axis=0) for seed in sorted(by_seed)])
    rng = np.random.default_rng(1)
    bootstrap = seed_deltas[rng.integers(len(seed_deltas), size=(10_000, len(seed_deltas)))].mean(axis=1)
    paired = {field: {"delta": float(seed_deltas[:, i].mean()),
                      "ci95": np.quantile(bootstrap[:, i], [0.025, 0.975]).tolist()}
              for i, field in enumerate(fields)}
    return {"default": metrics(baseline), "winner": metrics(contender), "delta": paired["finished"]["delta"],
            "paired_bootstrap_95": paired["finished"]["ci95"], "paired_metrics": paired}


def task_names(tasks: str) -> tuple[str, ...]:
    all_tasks = (*PUBLIC_TASKS, *(p.stem for p in sorted(PACK_DIR.glob("x_*.json"))))
    selected = all_tasks if tasks == "all" else tuple(dict.fromkeys(tasks.split(",")))
    if not set(selected) <= set(all_tasks):
        raise SystemExit(f"Unknown tasks: {', '.join(sorted(set(selected) - set(all_tasks)))}")
    return selected


def compare_configs(evaluate, configs: dict, tasks: str, seed_start: int, seed_count: int,
                    conditions: str, output: str) -> dict:
    require_kit()
    selected = task_names(tasks)
    wanted = tuple(dict.fromkeys(conditions.split(",")))
    if set(wanted) - set(CONDITIONS) or seed_start < 0 or seed_count < 2 or "baseline" not in configs:
        raise SystemExit("Provide known conditions, nonnegative seed start, >=2 seeds, and a baseline config.")
    output_path = Path(output) if output else None
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
    seeds = range(seed_start, seed_start + seed_count)
    jobs = ((task, seed, name, overrides, *CONDITIONS[condition])
            for condition in wanted for name, overrides in configs.items() for task in selected for seed in seeds)
    groups = defaultdict(lambda: defaultdict(list))
    for row in evaluate(jobs):
        groups[row["profile"], row["noise_scale"]][row["candidate"]].append(row)
    result = {}
    for condition in wanted:
        rows = groups[CONDITIONS[condition]]
        default = rows["baseline"]
        result[condition] = {
            name: {"overall": paired_report(default, rows[name]),
                   "per_task": {task: paired_report([r for r in default if r["task"] == task],
                                                    [r for r in rows[name] if r["task"] == task])
                                for task in selected}}
            for name in configs if name != "baseline"
        }
    report = {"seeds": [seeds.start, seeds.stop - 1], "tasks": selected,
              "default_params": asdict(DEFAULT_PARAMS), "conditions": result}
    if output_path is not None:
        output_path.write_text(json.dumps({"summary": report, "configs": configs,
                                           "rows": {c: groups[CONDITIONS[c]] for c in wanted}}, indent=2) + "\n")
    print(json.dumps({c: {name: row["overall"]["paired_metrics"] for name, row in comparisons.items()}
                      for c, comparisons in result.items()}, indent=2))
    return report


def run_search(evaluate, tasks: str, profile: str, noise_scale: float, count: int, tune_seeds: int,
               holdout_seeds: int, output: str, *, holdout_seed_start: int = HOLDOUT_SEED_START) -> dict:
    require_kit()
    selected = task_names(tasks)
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
    leaderboard = {name: metrics(tuning[name]) for name in configs}
    winner = max(leaderboard, key=lambda name: (leaderboard[name]["mean_score"], leaderboard[name]["rate"]))
    report = {"tasks": selected, "profile": profile, "noise_scale": noise_scale, "noise_sigma": NOISE_SIGMA,
              "default_params": asdict(DEFAULT_PARAMS),
              "max_steps": MAX_STEPS, "tuning_seeds": [0, tune_seeds - 1], "tuning": leaderboard,
              "tuning_default_per_task": {task: metrics([row for row in tuning["default"] if row["task"] == task])
                                          for task in selected},
              "winner": winner, "winner_overrides": configs[winner], "recommend_update": False}
    rows = {"tuning": tuning}
    if winner != "default":
        seeds = range(holdout_seed_start, holdout_seed_start + holdout_seeds)
        holdout = collect(("default", winner), seeds)
        report["holdout_seeds"] = [seeds.start, seeds.stop - 1]
        comparison = paired_report(holdout["default"], holdout[winner])
        report["holdout"] = comparison
        report["holdout_per_task"] = {
            task: paired_report([row for row in holdout["default"] if row["task"] == task],
                                [row for row in holdout[winner] if row["task"] == task])
            for task in selected
        }
        score_ci = comparison["paired_metrics"]["score"]["ci95"]
        report["recommend_update"] = (score_ci[0] > 0
                                      and comparison["winner"]["finished"] >= comparison["default"]["finished"])
        rows["holdout"] = holdout
    if output_path is not None:
        output_path.write_text(json.dumps({"summary": report, "configs": configs, **rows}, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return report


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
