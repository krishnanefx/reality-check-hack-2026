"""Run the scripted controller on camera geometry from simulator-rendered fake detections."""
from __future__ import annotations

import argparse
import json
import time
import zlib
from collections.abc import Callable

import numpy as np

from expert.scripted import SimWorld
from policy import controller
from policy.camera_scene import CAMERAS, CameraFrame, CameraScene, Detector
from tools.eval_geometry import LEVELS, corrupt_dets
from tools.gen_dataset import PACK_DIR, PUBLIC_TASKS, Labeler, capture_frame, load_eval_profile, make_env, parse_seeds

NOISE = {
    "clean": {**LEVELS["clean"], "sigma": 0., "perfect": True},
    **{name: {**LEVELS[name], "scale": scale} for name, scale in (("mild", .02), ("medium", .05), ("severe", .10))},
}


class SimDetector:
    """Local evaluation only: the sim provides visible keypoint annotations and instance masks."""

    def __init__(self, env, noise: dict, rng: np.random.Generator) -> None:
        self.env, self.noise, self.rng = env, noise, rng
        self.labeler = Labeler(env)
        self.pending = {}

    def frame(self, data, joints: np.ndarray | None) -> CameraFrame:
        labels, cameras = capture_frame(self.env, data, self.labeler)
        frame = CameraFrame({name: cameras[name][0] for name in CAMERAS}, joints)
        self.pending[id(frame)] = (frame, labels, cameras)
        return frame

    def detect(self, frame: CameraFrame):
        _, labels, cams = self.pending.pop(id(frame))
        return {name: corrupt_dets(labels, name, self.noise, self.rng, segmentation=cams[name][1])
                for name in CAMERAS}

    def close(self) -> None:
        for renderer in getattr(self.labeler, "_rs", ()):
            renderer.close()


class CameraWorld(SimWorld):
    def __init__(self, env, detector: Detector, capture: Callable[..., CameraFrame], sigma: float) -> None:
        super().__init__(env)
        self.capture = capture
        self.source = CameraScene(self.model, detector, sigma=sigma)
        self.kin = controller.Kinematics(self.model, self.tip)

    def reset(self, seed: int, max_steps: int, profile: str) -> None:
        self.obs = self.env.reset(seed, {"profile": profile})
        self.last, self.steps, self.max_steps, self.recorder = None, 0, max_steps, None
        self.grip_command = controller.OPEN
        start = self.capture(self.env.data, self.obs.joint_pos)
        goal = self.capture(self.env._goal_data, None)
        self._scene = self.source.start(start, self.env.spec.sentence(), goal)

    @property
    def q(self) -> np.ndarray:
        return self.obs.joint_pos

    @property
    def scene(self):
        if self._scene.step != self.steps:
            frame = self.capture(self.env.data, self.q)
            self._scene = self.source.update(frame, self.steps, self.kin.fk(self.q))
        return self._scene

    def step(self, dq: np.ndarray, grip: float) -> bool:
        if grip != self.grip_command:
            # Refresh at the grasp/release pose before the arm can move out of the old search gate.
            _ = self.scene
            self.grip_command = grip
        return super().step(dq, grip)


def run_episode(env, task: str, seed: int, level: str, noise: dict, profile: str, max_steps: int) -> dict:
    detector = SimDetector(env, noise, np.random.default_rng([seed, zlib.crc32(task.encode())]))
    world = CameraWorld(env, detector, detector.frame, sigma=max(1., noise["sigma"]))
    try:
        world.reset(seed, max_steps, profile)
        plan = world.source.plan
        fixture_ok = world.scene.extra["fixture_ok"]
        kinds = controller.Expert(world).run()
        result = world.last
        return dict(task=task, seed=seed, level=level, success=bool(result.success), steps=world.steps,
                    score=round(float(result.score), 2), plan=plan.as_dict(), fixture_ok=fixture_ok, grasps=kinds,
                    placed="".join("Y" if env._goal_ok(g) else "n" for g in env.task.goals),
                    protective_stop=(result.limits or {}).get("protective_stop"))
    finally:
        detector.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", default=",".join(PUBLIC_TASKS), help="comma-separated task names, or all")
    parser.add_argument("--seeds", default="0-3")
    parser.add_argument("--levels", default="clean,mild,medium,severe")
    parser.add_argument("--noise", type=json.loads, default={}, help="JSON overrides for all chosen noise levels")
    parser.add_argument("--profile", default="public")
    parser.add_argument("--max-steps", type=int, default=1200)
    args = parser.parse_args()
    levels = args.levels.split(",")
    if any(l not in NOISE for l in levels) or args.max_steps < 1:
        parser.error("invalid noise level or --max-steps")
    if not isinstance(args.noise, dict) or args.noise.keys() - {"sigma", "drop", "miss", "swap", "label", "outlier", "fp", "scale"}:
        parser.error("--noise must be an object with noise parameter overrides")
    for k, v in args.noise.items():
        if type(v) not in (int, float) or not np.isfinite(v) or v < 0 or (k not in {"sigma", "fp", "scale"} and v > 1):
            parser.error(f"invalid value for {k}")
    tasks = ([*PUBLIC_TASKS, *sorted(p.relative_to(PACK_DIR).with_suffix("").as_posix()
                                   for pattern in ("x_*.json", "hx/hx_*.json") for p in PACK_DIR.glob(pattern))]
             if args.tasks == "all" else args.tasks.split(","))
    if args.profile == "eval":
        load_eval_profile(PACK_DIR)
    print("task | noise | finished | finish rate", flush=True)
    for task in tasks:
        env = make_env(task)
        env.render = False  # the detector renders lazily, when the controller queries the scene
        try:
            for level in levels:
                rows = []
                for seed in parse_seeds(args.seeds):
                    t0 = time.monotonic()
                    row = run_episode(env, task, seed, level, {**NOISE[level], **args.noise},
                                      args.profile, args.max_steps)
                    row["wall_s"] = round(time.monotonic() - t0, 2)
                    rows.append(row)
                    print(json.dumps(row), flush=True)
                n = sum(row["success"] for row in rows)
                print(f"{task} | {level} | {n}/{len(rows)} | {n / len(rows):.0%}", flush=True)
        finally:
            env.close()


if __name__ == "__main__":
    main()
