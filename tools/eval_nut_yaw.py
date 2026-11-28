"""Paired nut-yaw stress test: python -m tools.eval_nut_yaw --seeds 0-23.

Run from the repository with the practice kit's engine on PYTHONPATH. The
controller gets an oracle scene except for a fixed, seeded bias to each
flat nut grasp yaw. Score with the practice engine; this is not a judged
camera-only policy evaluation.
"""
from __future__ import annotations

import argparse
import math
import time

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

    def look_at_nut(self, pos, R, hold_g):
        self.looks += 1
        yaw = super().look_at_nut(pos, R, hold_g)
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


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", default="0-23")
    ap.add_argument("--noise-median", type=float, default=7.8, help="median unsigned bias in the sampled distribution")
    args = ap.parse_args()
    env = TabletopEnv("bolt_and_nut_to_fixture")
    env.render = False
    world = SimWorld(env)
    grasps, releases, steps, finish_steps, wall = [], [], [], [], []
    seated = finished = looks = fixed = 0
    for seed in parse_seeds(args.seeds):
        world.reset(seed, 1200)
        bias = np.random.default_rng([seed, 9]).uniform(-2, 2) * args.noise_median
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
        wall.append(dt)
        if success:
            finish_steps.append(world.steps)
        print(f"seed={seed:2d} seated={ok!s:5} finished={success!s:5} steps={world.steps:4d} "
              f"bias={bias:+5.1f}° looks={ex.fixed}/{ex.looks} grasp={stats(ex.grasp_errors[:1])} "
              f"release={stats(ex.release_errors)} wall={dt:.2f}s", flush=True)
    print(f"Nut seated {seated}/{len(steps)}; task finished {finished}/{len(steps)}; wrist accepted {fixed}/{looks}")
    print(f"First grasp yaw error (deg): {stats(grasps)}")
    print(f"Pre-release pocket yaw error (deg): {stats(releases)}")
    print(f"Episode duration (s, including timeouts): {stats([s / 20 for s in steps])}")
    print(f"Finished episodes only (s): {stats([s / 20 for s in finish_steps])}")
    print(f"Local rollout wall time (s): {stats(wall)}")


if __name__ == "__main__":
    main()
