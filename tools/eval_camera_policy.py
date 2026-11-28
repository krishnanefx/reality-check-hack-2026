"""Run camera control on practice tasks with fake detections or a real /act server."""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
import uuid
import zlib
from collections.abc import Callable

import numpy as np

from rc_engine.schema import encode_obs, parse_action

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
        self.capture_frame = capture
        self.source = CameraScene(self.model, detector, sigma=sigma)
        self.kin = controller.Kinematics(self.model, self.tip)
        self.action_seconds = []
        self.scene_seconds = []

    def capture(self, *args) -> CameraFrame:
        t0 = time.perf_counter()
        frame = self.capture_frame(*args)
        self.render_seconds += time.perf_counter() - t0
        return frame

    def reset(self, seed: int, max_steps: int, profile: str) -> None:
        self.obs = self.env.reset(seed, {"profile": profile})
        self.last, self.steps, self.max_steps, self.recorder = None, 0, max_steps, None
        self.grip_command = controller.OPEN
        self.render_seconds = 0.
        self.action_start = time.perf_counter()
        start = self.capture(self.env.data, self.obs.joint_pos)
        goal = self.capture(self.env._goal_data, None)
        t0 = time.perf_counter()
        self._scene = self.source.start(start, self.env.spec.sentence(), goal)
        self.scene_seconds.append(time.perf_counter() - t0)

    @property
    def q(self) -> np.ndarray:
        return self.obs.joint_pos

    @property
    def scene(self):
        if self._scene.step != self.steps:
            frame = self.capture(self.env.data, self.q)
            t0 = time.perf_counter()
            self._scene = self.source.update(frame, self.steps, self.kin.fk(self.q))
            self.scene_seconds.append(time.perf_counter() - t0)
        return self._scene

    def look(self) -> None:
        _ = self.scene

    def commit_plan(self, part: str) -> None:
        self.source.commit_plan(part)

    def finish_goal(self) -> None:
        self.source.finish_goal()

    def step(self, dq: np.ndarray, grip: float) -> bool:
        if grip != self.grip_command:
            # Refresh at the grasp/release pose before the arm can move out of the old search gate.
            self.look()
            self.grip_command = grip
        self.action_seconds.append(max(0., time.perf_counter() - self.action_start - self.render_seconds))
        more = super().step(dq, grip)
        self.render_seconds = 0.
        self.action_start = time.perf_counter()
        return more


def timing(seconds: list[float], budget: float, mode: str, step_timing: bool = False) -> dict:
    total = sum(seconds)
    p50, p95, slowest = np.percentile(seconds, (50, 95, 100)) if seconds else (0., 0., 0.)
    result = dict(mode=mode, total_s=round(total, 4), budget_s=budget, within_budget=total <= budget,
                  p50_ms=round(float(p50) * 1000, 3), p95_ms=round(float(p95) * 1000, 3),
                  max_ms=round(float(slowest) * 1000, 3))
    if step_timing:
        result["step_ms"] = [round(s * 1000, 3) for s in seconds]
    return result


def run_episode(env, task: str, seed: int, level: str, noise: dict, profile: str, max_steps: int,
                budget: float = 60., step_timing: bool = False) -> dict:
    detector = SimDetector(env, noise, np.random.default_rng([seed, zlib.crc32(task.encode())]))
    world = CameraWorld(env, detector, detector.frame, sigma=max(1., noise["sigma"]))
    try:
        world.reset(seed, max_steps, profile)
        kinds = controller.Expert(world).run()
        result = world.last
        return dict(task=task, seed=seed, level=level, success=bool(result.success), steps=world.steps,
                    score=round(float(result.score), 2), plan=world.source.plan.as_dict(),
                    fixture_ok=world.source.current.extra["fixture_ok"], grasps=kinds,
                    placed="".join("Y" if env._goal_ok(g) else "n" for g in env.task.goals),
                    protective_stop=(result.limits or {}).get("protective_stop"),
                    live_refreshes=len(world.scene_seconds), detector_batches=len(world.scene_seconds) + 1,
                    scene_compute_s=round(sum(world.scene_seconds), 4),
                    timing=timing(world.action_seconds, budget, "synthetic_policy_compute", step_timing))
    finally:
        detector.close()


def run_http_episode(env, task: str, seed: int, profile: str, max_steps: int, policy_url: str,
                     budget: float, step_timing: bool) -> dict:
    episode = uuid.uuid4().hex
    raw = env.reset(seed, {"profile": profile})
    times: list[float] = []
    total = 0.
    budget_exhausted = False
    applied = 0
    result = None
    for step in range(max_steps):
        obs = encode_obs(env.spec, step, raw, 90)
        obs["episode_id"] = episode
        request = urllib.request.Request(policy_url.rstrip("/") + "/act", data=json.dumps(obs).encode(),
                                         headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=budget - total) as response:
                reply = json.load(response)
        except TimeoutError:
            times.append(time.perf_counter() - t0)
            budget_exhausted = True
            break
        times.append(time.perf_counter() - t0)
        total += times[-1]
        if total >= budget:
            budget_exhausted = True
            break
        if reply.get("episode_id") != episode or reply.get("step") != step:
            raise ValueError("policy response did not echo episode_id and step")
        actions = parse_action(reply["action"])
        if len(actions) != 1:
            raise ValueError("this benchmark expects the manifest policy's single-step action")
        result = env.step(actions[0])
        applied += 1
        raw = result.obs
        if result.done:
            break
    return dict(task=task, seed=seed, level="http_policy", success=bool(result and result.success), steps=applied,
                score=round(float(result.score), 2) if result else 0.,
                placed="".join("Y" if env._goal_ok(g) else "n" for g in env.task.goals),
                protective_stop=((result.limits or {}).get("protective_stop") if result else None),
                budget_exhausted=budget_exhausted,
                timing=timing(times, budget, "http_act", step_timing))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", default=",".join(PUBLIC_TASKS), help="comma-separated task names, or all")
    parser.add_argument("--seeds", default="0-3")
    parser.add_argument("--levels", default="clean,mild,medium,severe")
    parser.add_argument("--noise", type=json.loads, default={}, help="JSON overrides for all chosen noise levels")
    parser.add_argument("--profile", default="public")
    parser.add_argument("--max-steps", type=int, default=1200)
    parser.add_argument("--policy-url", help="benchmark a running manifest policy over HTTP instead of fake detections")
    parser.add_argument("--act-budget", type=float, default=60., help="cumulative action time target in seconds")
    parser.add_argument("--step-timing", action="store_true", help="include every action latency in the JSON row")
    args = parser.parse_args()
    levels = args.levels.split(",")
    if any(l not in NOISE for l in levels) or args.max_steps < 1:
        parser.error("invalid noise level or --max-steps")
    if not np.isfinite(args.act_budget) or args.act_budget <= 0:
        parser.error("--act-budget must be positive and finite")
    if args.policy_url and args.noise:
        parser.error("--noise only applies to fake detections")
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
        env.render = bool(args.policy_url)  # the fake detector renders lazily
        try:
            for level in (["http_policy"] if args.policy_url else levels):
                rows = []
                for seed in parse_seeds(args.seeds):
                    t0 = time.monotonic()
                    if args.policy_url:
                        row = run_http_episode(env, task, seed, args.profile, args.max_steps, args.policy_url,
                                               args.act_budget, args.step_timing)
                    else:
                        row = run_episode(env, task, seed, level, {**NOISE[level], **args.noise},
                                          args.profile, args.max_steps, args.act_budget, args.step_timing)
                    row["wall_s"] = round(time.monotonic() - t0, 2)
                    rows.append(row)
                    print(json.dumps(row), flush=True)
                n = sum(row["success"] for row in rows)
                print(f"{task} | {level} | {n}/{len(rows)} | {n / len(rows):.0%}", flush=True)
        finally:
            env.close()


if __name__ == "__main__":
    main()
