"""Paired nut-yaw stress test.

    python -m tools.eval_nut_yaw --compare-to fae5f53 --seeds 0-23

Run from the repository with the practice kit's engine on PYTHONPATH. The
controller gets an oracle scene except for a fixed, seeded bias to each
flat nut grasp yaw. Score with the practice engine; this is not a judged
camera-only policy evaluation.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import zipfile

import numpy as np

from expert.scripted import SimWorld, TabletopEnv, parse_seeds
from policy import controller


def flat_error(yaw, expected):
    return abs(math.degrees(controller.wrap(6 * (yaw - expected)) / 6))


def yaw_of(R, axis=0):
    return math.atan2(R[1, axis], R[0, axis])


class MeasuredExpert(controller.Expert):
    def __init__(self, world, bias):
        super().__init__(world)
        self.bias = bias
        self.grasp_errors = []
        self.release_errors = []
        self.looks = 0
        self.fixed = 0
        self.pocket = None

    def grasp_for(self, name, ref_yaw, attempt):
        pos, R, kind = super().grasp_for(name, ref_yaw, attempt)
        if kind == "flat":
            R = controller.rot_down(yaw_of(R, 1) + self.bias)
        return pos, R, kind

    def look_at_nut(self, *args, **kwargs):
        self.looks += 1
        yaw = super().look_at_nut(*args, **kwargs)
        self.fixed += yaw is not None
        return yaw

    def place_in_pocket(self, goal, seat, hold_g):
        self.pocket = seat
        try:
            return super().place_in_pocket(goal, seat, hold_g)
        finally:
            self.pocket = None

    def move(self, target, R_goal, grip, **kw):
        if self.pocket is not None and grip == self.free_g and not self.release_errors:
            self.release_errors.append(flat_error(yaw_of(self.sc.part_pose(self.name)[1]),
                                                  self.pocket.flat_normal_yaw))
        return super().move(target, R_goal, grip, **kw)

    def _go(self, target, R, grip, **kw):
        if grip == controller.CLOSED and kw.get("hold") == 15 and self.sc.spec(self.name).shape == "nut":
            _, actual = self.sc.part_pose(self.name)
            if abs(actual[2, 2]) > 0.9:
                self.grasp_errors.append(flat_error(yaw_of(R, 1), yaw_of(actual)))
        super()._go(target, R, grip, **kw)


def stats(values):
    if not values:
        return "n=0"
    med, p90 = np.percentile(values, (50, 90))
    return f"n={len(values)} median={med:.2f} p90={p90:.2f}"


def rollout(seeds, noise_median, verbose):
    env = TabletopEnv("bolt_and_nut_to_fixture")
    env.render = False
    world = SimWorld(env)
    grasps, releases, steps, finish_steps = [], [], [], []
    seated = finished = looks = fixed = 0
    for seed in seeds:
        world.reset(seed, 1200)
        bias = np.random.default_rng([seed, 9]).uniform(-2, 2) * noise_median
        ex = MeasuredExpert(world, math.radians(bias))
        t0 = time.perf_counter()
        ex.run()
        dt = time.perf_counter() - t0
        nut_goal = next(g for g in env.task.goals if env.task.part(g.part).part.shape == "nut")
        ok, success = env._goal_ok(nut_goal), bool(world.last.success)
        seated += ok
        finished += success
        looks += ex.looks
        fixed += ex.fixed
        grasps.extend(ex.grasp_errors[:1])
        releases.extend(ex.release_errors)
        steps.append(world.steps)
        if success:
            finish_steps.append(world.steps)
        if verbose:
            print(f"seed={seed:2d} seated={ok!s:5} finished={success!s:5} steps={world.steps:4d} "
                  f"bias={bias:+5.1f}° looks={ex.fixed}/{ex.looks} grasp={stats(ex.grasp_errors[:1])} "
                  f"release={stats(ex.release_errors)} wall={dt:.2f}s", flush=True)
    return {
        "Nut seated": f"{seated}/{len(steps)}",
        "Task finished": f"{finished}/{len(steps)}",
        "Wrist fits accepted": f"{fixed}/{looks}",
        "First-grasp yaw error (deg)": stats(grasps),
        "Pre-release pocket yaw error (deg)": stats(releases),
        "Episode time, including timeouts (s)": stats([s / 20 for s in steps]),
        "Finished episodes only (s)": stats([s / 20 for s in finish_steps]),
    }


def compare(ref, seed_arg, noise):
    repo = Path(__file__).resolve().parents[1]
    before_sha = subprocess.check_output(["git", "rev-parse", "--verify", f"{ref}^{{commit}}"],
                                         cwd=repo, text=True).strip()
    archive = subprocess.check_output(["git", "archive", "--format=zip", before_sha, "policy", "expert"], cwd=repo)
    with tempfile.TemporaryDirectory(prefix="nut-yaw-baseline-") as old:
        with zipfile.ZipFile(io.BytesIO(archive)) as files:
            files.extractall(old)
        env = os.environ.copy()
        # The child resolves policy and expert from the archive and this benchmark from the current tree.
        paths = env["PYTHONPATH"].split(os.pathsep) if "PYTHONPATH" in env else []
        env["PYTHONPATH"] = os.pathsep.join([old, str(repo), *(os.path.abspath(path) for path in paths)])
        cmd = [sys.executable, "-m", "tools.eval_nut_yaw", "--seeds", seed_arg, "--noise-median", str(noise),
               "--metrics-json"]
        before = json.loads(subprocess.check_output(cmd, cwd=old, env=env, text=True))
    after = rollout(parse_seeds(seed_arg), noise, verbose=False)
    print(f"Seeds: {seed_arg}; injected noise distribution median: {noise:g}°; baseline: `{before_sha}`.")
    print("| Metric | Before | After |\n| --- | --- | --- |")
    for name, result in after.items():
        print(f"| {name} | {before[name]} | {result} |")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", default="0-23")
    ap.add_argument("--noise-median", type=float, default=7.8, help="median unsigned bias in the sampled distribution")
    modes = ap.add_mutually_exclusive_group()
    modes.add_argument("--compare-to", metavar="GIT_REF", help="score that revision and this tree on the same seeds")
    modes.add_argument("--metrics-json", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.compare_to:
        compare(args.compare_to, args.seeds, args.noise_median)
        return
    results = rollout(parse_seeds(args.seeds), args.noise_median, verbose=not args.metrics_json)
    if args.metrics_json:
        print(json.dumps(results))
    else:
        for name, result in results.items():
            print(f"{name}: {result}")


if __name__ == "__main__":
    main()
