"""Policy that runs the scripted controller (`policy/controller.py`) behind the /act API.

The controller is a blocking loop ("move here, then check, then move there"). It runs in its own thread
per episode, against `_PolicyWorld`: each `world.step()` hands one action to the waiting /act call and then
blocks until the next observation arrives. So the planning code needs no changes to run as a policy.
Each request queues wall-time and budget telemetry without waiting on the log sink. A slow camera
action holds its targets until the controller produces a result or exhausts the episode budget.

Where the scene comes from (`SceneSource`):
  - oracle (local practice only): RC_ORACLE_URL=http://127.0.0.1:8091 reads the true scene from
    tools/oracle_engine.py. Judging has no such channel.
  - perception: detect parts from the observation and goal images, then fit and track the scene.

Weights: RC_WEIGHTS_DIR (judged: /weights) must hold arm/arm.mjb and the camera detector snapshot.
manifest.json entry point: "policy.expert_policy:ExpertPolicy".
"""
from __future__ import annotations

import base64
import json
import os
import queue
import threading
import time
import traceback
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from rc_sdk.policy import Policy

from . import controller
from .camera_scene import CameraObservationSource, ImageDetectorAdapter
from .scene import SceneState

# Leave room in the judge's 60 s cumulative /act budget for work outside Policy.act.
ACT_BUDGET_S = 55.0
ACTION_TIMEOUT_S = 1.0
CAMERA_ACTION_WAIT_S = 0.9
WORKER_EXIT_GRACE_S = 0.01
ACT_LOG_QUEUE_SIZE = 128
_STOP = object()


def weights_dir() -> Path:
    return Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights")


class _ActLog:
    def __init__(self) -> None:
        self.pending: queue.Queue[str | Exception] = queue.Queue(maxsize=ACT_LOG_QUEUE_SIZE)
        threading.Thread(target=self._drain, daemon=True, name="expert-act-log").start()

    def emit(self, record: str | Exception) -> None:
        try:
            self.pending.put_nowait(record)
        except queue.Full:
            pass  # Dropping telemetry is safer than blocking an action reply.

    @staticmethod
    def _write(record: str | Exception) -> None:
        if isinstance(record, Exception):
            record = "".join(traceback.format_exception(record)).rstrip()
        # A blocked daemon must not hold Python's buffered stderr lock during shutdown.
        os.write(2, (record + "\n").encode("utf-8", errors="backslashreplace"))

    def _drain(self) -> None:
        while True:
            record = self.pending.get()
            try:
                self._write(record)
            except (OSError, ValueError):
                pass


def load_image_detector(path: Path):
    required = ("model.safetensors", "config.json")
    missing = [str(path / name) for name in required if not (path / name).is_file()]
    if missing:
        raise RuntimeError(f"missing camera detector weights: {', '.join(missing)}")
    from .detector import Detector

    return ImageDetectorAdapter(Detector(path))


class OracleSource:
    """True scene from the local side channel. Retries until its step matches the observation's."""

    def __init__(self, url: str) -> None:
        self.url = url.rstrip("/") + "/state"

    def __call__(self, obs: dict, *, stopped: threading.Event, deadline: float) -> SceneState:
        last = None
        for _ in range(50):
            remaining = deadline - time.monotonic()
            if stopped.is_set() or remaining <= 0:
                raise controller.EpisodeOver
            try:
                with urllib.request.urlopen(self.url, timeout=remaining) as r:
                    d = json.load(r)
            except OSError:
                if stopped.is_set() or time.monotonic() >= deadline:
                    raise controller.EpisodeOver from None
                raise
            if stopped.is_set() or time.monotonic() >= deadline:
                raise controller.EpisodeOver
            last = d
            if d["step"] == obs["step"]:
                return SceneState.from_dict(d["scene"])
        raise RuntimeError(f"oracle at step {last and last['step']}, observation at step {obs['step']}")


class _InvalidAction(ValueError):
    pass


class _PolicyWorld:
    """`controller.Expert`'s world inside the policy: joint state from the observation, commanded target
    tracked from the deltas we send (the engine integrates them the same way), scene from `source`."""

    def __init__(self, model, tip: int, source, first: tuple[dict, float], obs_q, act_q, stopped, log: _ActLog) -> None:
        self.model, self.tip, self.source = model, tip, source
        self.lo, self.hi = model.actuator_ctrlrange[:controller.NJ].T.copy()
        self.obs, self.deadline = first
        q = np.array(self.obs["proprio"]["joint_pos"], float)
        # The engine starts its target at the home pose; mid-episode, the measured joints are the best guess.
        self.target = (controller.HOME_Q.copy() if np.abs(q - controller.HOME_Q).max() < 0.02 else q)
        self.obs_q, self.act_q, self.stopped = obs_q, act_q, stopped
        self._scene: SceneState | None = None
        self.log = log
        self._last_good_scene: SceneState | None = None
        self._scene_step = -1
        self.grip_command = controller.OPEN

    @property
    def q(self) -> np.ndarray:
        return np.array(self.obs["proprio"]["joint_pos"], float)

    @property
    def gripper(self) -> float:
        return float(self.obs["proprio"]["gripper"])

    @property
    def scene(self) -> SceneState:
        while True:
            if self.stopped.is_set():
                raise controller.EpisodeOver
            step = int(self.obs["step"])
            if self._scene_step == step:
                return self._scene
            if isinstance(self.source, OracleSource):
                scene = self.source(self.obs, stopped=self.stopped, deadline=self.deadline)
            elif isinstance(self.source, CameraObservationSource):
                try:
                    scene = self.source(self.obs)
                except controller.EpisodeOver:
                    raise
                except Exception as exc:
                    self.log.emit(f"[expert_policy] camera perception failed at step {step}; will retry")
                    self.log.emit(exc)
                    good = self._last_good_scene
                    if good is None:
                        self.step(np.zeros(controller.NJ), self.grip_command)
                        continue
                    scene = SceneState(good.parts, good.seats, good.goals, step, {**good.extra, "observed": []})
                else:
                    self._last_good_scene = scene
            else:
                scene = self.source(self.obs)
            if self.stopped.is_set():
                raise controller.EpisodeOver
            scene.step = step
            self._scene, self._scene_step = scene, step
            return scene

    def look(self) -> None:
        if isinstance(self.source, CameraObservationSource):
            _ = self.scene

    def commit_plan(self, part: str) -> None:
        if isinstance(self.source, CameraObservationSource):
            self.source.commit_plan(part)

    def finish_goal(self) -> None:
        if isinstance(self.source, CameraObservationSource):
            self.source.finish_goal()

    def wrist_rgb(self) -> np.ndarray | None:
        import cv2

        images = self.obs.get("images")
        encoded = images.get("wrist") if isinstance(images, dict) else None
        if not isinstance(encoded, str) or not encoded:
            return None
        try:
            data = base64.b64decode(encoded, validate=True)
            bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        except (ValueError, cv2.error):
            return None
        if bgr is None or bgr.shape != (360, 640, 3):
            return None
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def step(self, dq: np.ndarray, grip: float) -> bool:
        if self.stopped.is_set():
            raise controller.EpisodeOver
        dq, grip = np.asarray(dq, float), float(grip)
        if dq.shape != (controller.NJ,) or not np.isfinite(dq).all() or not 0.0 <= grip <= 1.0:
            raise _InvalidAction("expected six finite joint deltas and a gripper target in [0, 1]")
        if grip != self.grip_command:
            self.look()
            self.grip_command = grip
        dq = np.clip(dq, -controller.STEP_CLAMP, controller.STEP_CLAMP)
        self.target = np.clip(self.target + dq, self.lo, self.hi)
        self.act_q.put((dq, grip))
        nxt = self.obs_q.get()
        if nxt is _STOP or self.stopped.is_set():
            raise controller.EpisodeOver
        self.obs, self.deadline = nxt
        return True


class _ControllerWorker:
    def __init__(self, model, tip, source, obs: dict, deadline: float, log: _ActLog) -> None:
        self.obs_q: queue.Queue = queue.Queue()
        self.act_q: queue.Queue = queue.Queue()
        self.log = log
        self.stopped = threading.Event()
        self.failure = "controller_stopped"
        self.action_pending = True
        self.thread = threading.Thread(target=self._run, args=(model, tip, source, (obs, deadline)),
                                       daemon=True, name=f"expert-{obs['episode_id']}")
        self.thread.start()

    def _run(self, model, tip, source, first: tuple[dict, float]) -> None:
        try:
            world = _PolicyWorld(model, tip, source, first, self.obs_q, self.act_q, self.stopped, self.log)
            controller.Expert(world).run()
        except controller.EpisodeOver:
            pass
        except _InvalidAction:
            self.failure = "invalid_action"
        except Exception as exc:
            self.failure = "controller_error"
            self.log.emit(exc)
        finally:
            self.act_q.put(None)

    def next_action(self, obs: dict, deadline: float) -> tuple[np.ndarray, float] | None:
        if not self.action_pending:
            self.obs_q.put((obs, deadline))
            self.action_pending = True
        result = self.act_q.get(timeout=max(0.0, deadline - time.monotonic()))
        self.action_pending = False
        return result

    def stop(self) -> None:
        if not self.stopped.is_set():
            self.stopped.set()
            self.obs_q.put(_STOP)


@dataclass
class _Episode:
    cache: dict[int, dict] = field(default_factory=dict)
    spent_s: float = 0.0
    grip: float | None = None
    stopped: str | None = None
    last_step: int = -1

    def hold(self, obs: dict) -> dict:
        # Keep the previous command (including an inside grasp), not the controller's release setting.
        if self.grip is None:
            self.grip = float(obs["proprio"]["gripper"])
        return {"type": "joint_delta", "values": [0.0] * controller.NJ, "gripper": self.grip}


class ExpertPolicy(Policy):
    def load(self) -> None:
        import mujoco

        path = weights_dir() / "arm" / "arm.mjb"
        if not path.is_file():
            raise RuntimeError(f"{path} is missing: run tools/export_arm.py into the weights folder")
        self.model = mujoco.MjModel.from_binary_path(str(path))
        self.tip = self.model.site("gripperframe").id
        url = os.environ.get("RC_ORACLE_URL")
        self.source = OracleSource(url) if url else None
        self.detector = None if self.source else load_image_detector(weights_dir() / "perception")
        self.episodes: dict[str, _Episode] = {}
        self.active_id: str | None = None
        self.worker: _ControllerWorker | None = None
        self.lock = threading.Lock()
        # Warm up the IK once so the first /act is not slow.
        controller.Kinematics(self.model, self.tip).ik(controller.HOME_Q, np.array([0.6, 0.0, 0.2]),
                                                       controller.rot_down(0.0))
        self.log = _ActLog()
        print(f"[expert_policy] loaded {path}; mode: {'oracle' if self.source else 'camera'}", flush=True)

    def _new_action(self, ep: _Episode, obs: dict, start: float) -> tuple[dict, str]:
        if ep.stopped is not None:
            return ep.hold(obs), ep.stopped
        step = obs["step"]
        if step <= ep.last_step:
            return ep.hold(obs), "out_of_order"
        ep.last_step = step

        remaining = ACT_BUDGET_S - ep.spent_s
        detector = getattr(self, "detector", None)
        camera_mode = self.source is None and detector is not None
        action_wait = min(ACTION_TIMEOUT_S, CAMERA_ACTION_WAIT_S) if camera_mode else ACTION_TIMEOUT_S
        budget_deadline = start + remaining
        deadline = min(budget_deadline, start + action_wait)
        expired = "act_budget" if remaining <= action_wait else "step_timeout"
        reason = expired
        if time.monotonic() < deadline:
            worker = self.worker
            if worker is not None and worker.stopped.is_set():
                # Threads cannot interrupt native inference. Do not stack workers or reuse its scene source.
                if worker.thread.is_alive():
                    return ep.hold(obs), "worker_busy"
                worker = self.worker = None
            try:
                if worker is None:
                    source = self.source
                    if camera_mode:
                        source = CameraObservationSource(self.model, self.tip, detector)
                    worker = self.worker = _ControllerWorker(self.model, self.tip, source, obs, deadline, self.log)
                result = worker.next_action(obs, deadline)
                if time.monotonic() < (budget_deadline if camera_mode else deadline):
                    if result is not None:
                        dq, ep.grip = result
                        return {"type": "joint_delta", "values": dq.tolist(), "gripper": ep.grip}, "ok"
                    reason = worker.failure
                elif camera_mode:
                    reason = "act_budget"
            except queue.Empty:
                if camera_mode and time.monotonic() >= budget_deadline:
                    reason = "act_budget"
            except Exception as exc:
                self.log.emit(exc)
                reason = "controller_error"
        if camera_mode and reason == "step_timeout":
            return ep.hold(obs), reason
        ep.stopped = reason
        if self.worker is not None:
            self.worker.stop()
        return ep.hold(obs), reason

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        start = time.monotonic()
        episode_id, step = obs["episode_id"], obs["step"]
        with self.lock:  # the engine normally sends the next step only after receiving the previous action
            ep = self.episodes.get(episode_id)
            if ep is None:
                if self.active_id is not None:
                    previous = self.episodes[self.active_id]
                    previous.stopped = previous.stopped or "episode_retired"
                    if self.worker is not None:
                        self.worker.stop()
                        wait = max(0.0, start + min(ACT_BUDGET_S, ACTION_TIMEOUT_S) - time.monotonic())
                        self.worker.thread.join(min(WORKER_EXIT_GRACE_S, wait))
                self.active_id = episode_id
                ep = self.episodes[episode_id] = _Episode()
            if step in ep.cache:
                action, status = ep.cache[step], "cached"
            else:
                action, status = self._new_action(ep, obs, start)
                ep.cache[step] = action
            elapsed = time.monotonic() - start
            ep.spent_s += elapsed
            total = ep.spent_s
            self.log.emit(f"[expert_policy] episode={episode_id} step={step} status={status} "
                          f"act_ms={elapsed * 1000:.3f} total_act_ms={total * 1000:.3f} "
                          f"remaining_act_ms={max(0.0, ACT_BUDGET_S - total) * 1000:.3f}")
        return action
