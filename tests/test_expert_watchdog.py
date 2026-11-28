"""Exercise the expert's real request/worker handoff without weights or a simulator."""
import io
import json
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from urllib.request import Request, urlopen

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "rc_sdk")]

from rc_sdk import PolicyServer  # noqa: E402

from policy import expert_policy as policy  # noqa: E402


@pytest.fixture
def expert():
    p = policy.ExpertPolicy()
    p.model = SimpleNamespace(actuator_ctrlrange=np.tile([-4.0, 4.0], (6, 1)))
    p.tip, p.source = 0, None
    p.episodes, p.active_id, p.worker = {}, None, None
    p.lock = threading.Lock()
    p.log = SimpleNamespace(emit=lambda record: print(record) if isinstance(record, str) else None)
    yield p
    if p.worker is not None:
        p.worker.stop()
        p.worker.thread.join(1)


def observation(step, episode="a", grip=0.37):
    views = dict.fromkeys(("wrist", "left", "right"), "/9j/")
    return {"episode_id": episode, "step": step, "schema_version": 3,
            "task_id": "test", "instruction": "Pick the bolt", "images": views, "goal": views,
            "proprio": {"joint_pos": [0.0] * 6, "joint_vel": [0.0] * 6, "gripper": grip,
                        "ee_pos": [0.0] * 3, "ee_quat": [1.0, 0.0, 0.0, 0.0]}}


def joint_action(dq, grip):
    return {"type": "joint_delta", "values": [dq] * 6, "gripper": grip}


def test_crash_holds_last_gripper_and_retry_does_not_advance(monkeypatch, expert, capsys):
    class CrashAfterAction:
        def __init__(self, world):
            self.world = world

        def run(self):
            self.world.step(np.full(6, 0.03), 0.0)
            raise ValueError("perception failed")

    monkeypatch.setattr(policy.controller, "Expert", CrashAfterAction)
    initial = expert.act(observation(0))
    assert initial == joint_action(0.03, 0.0)
    assert expert.act(observation(0)) == initial
    assert expert.act(observation(1)) == joint_action(0.0, 0.0)
    assert expert.act(observation(2)) == joint_action(0.0, 0.0)
    assert expert.act(observation(0, "b")) == initial
    assert expert.act(observation(1, "a")) == joint_action(0.0, 0.0)
    assert expert.active_id == "b"
    logs = capsys.readouterr().out
    assert "episode=a step=1 status=controller_error" in logs
    assert "episode=a step=0 status=cached" in logs


@pytest.mark.parametrize(("values", "grip"), [
    ([0.01] * 5, 0.0), ([np.nan] * 6, 0.0), ([np.inf] * 6, 0.0),
    ([0.01] * 6, np.nan), ([0.01] * 6, 1.01),
])
def test_invalid_controller_actions_hold(monkeypatch, expert, capsys, values, grip):
    class BadAction:
        def __init__(self, world):
            self.world = world

        def run(self):
            self.world.step(values, grip)

    monkeypatch.setattr(policy.controller, "Expert", BadAction)
    assert expert.act(observation(0)) == joint_action(0.0, 0.37)
    assert "status=invalid_action" in capsys.readouterr().out


def test_worker_init_failure_is_caught(monkeypatch, expert, capsys):
    def fail(_world):
        raise RuntimeError("controller failed to initialize")

    monkeypatch.setattr(policy.controller, "Expert", fail)
    assert expert.act(observation(0)) == joint_action(0.0, 0.37)
    assert "status=controller_error" in capsys.readouterr().out


def test_switch_cancels_parked_worker_without_restarting_retired_episode(monkeypatch, expert):
    class Move:
        def __init__(self, world):
            self.world = world

        def run(self):
            while self.world.step(np.full(6, 0.09), 0.25):
                pass

    monkeypatch.setattr(policy.controller, "Expert", Move)
    monkeypatch.setattr(policy, "WORKER_EXIT_GRACE_S", 0.2)
    moving = joint_action(0.05, 0.25)
    assert expert.act(observation(0)) == moving
    previous = expert.worker
    assert expert.act(observation(0, "b")) == moving
    assert not previous.thread.is_alive()
    assert expert.act(observation(0, "a")) == moving
    assert expert.act(observation(1, "a")) == joint_action(0.0, 0.25)
    assert expert.act(observation(1, "b")) == moving


def test_http_watchdog_ignores_late_worker_and_resumes_next_episode(monkeypatch, expert, capsys):
    release = threading.Event()

    class StallOnce:
        def __init__(self, world):
            self.world = world

        def run(self):
            if self.world.obs["episode_id"] == "a":
                release.wait(5)
            self.world.step(np.full(6, 0.04), 1.0)

    monkeypatch.setattr(policy.controller, "Expert", StallOnce)
    monkeypatch.setattr(policy, "ACTION_TIMEOUT_S", 0.075)
    with PolicyServer(0, expert) as server:
        server.ready.set()
        server_thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        server_thread.start()

        def request(step, episode):
            envelope = observation(step, episode)
            url = f"http://127.0.0.1:{server.server_port}/act"
            with urlopen(Request(url, data=json.dumps(envelope).encode()), timeout=2) as response:
                assert response.status == 200
                body = json.load(response)
            assert (body["episode_id"], body["step"]) == (episode, step)
            return body["action"]

        try:
            assert request(0, "a") == joint_action(0.0, 0.37)
            stalled = expert.worker
            assert stalled.thread.is_alive()
            assert request(0, "a") == joint_action(0.0, 0.37)
            assert request(0, "b") == joint_action(0.0, 0.37)
            assert expert.worker is stalled
            release.set()
            stalled.thread.join(1)
            assert not stalled.thread.is_alive()
            assert request(1, "b") == joint_action(0.04, 1.0)
            assert request(1, "a") == joint_action(0.0, 0.37)
        finally:
            release.set()
            server.shutdown()
            server_thread.join(1)
    logs = capsys.readouterr().out
    assert "episode=a step=0 status=step_timeout" in logs
    assert "episode=b step=0 status=worker_busy" in logs
    assert "episode=b step=1 status=ok" in logs


def test_oracle_caps_each_fetch_by_time_left(monkeypatch):
    clock = SimpleNamespace(now=0.0)
    timeouts = []

    def stale_response(_url, timeout):
        timeouts.append(timeout)
        clock.now += 0.04
        return io.StringIO('{"step": 0}')

    monkeypatch.setattr(policy, "time", SimpleNamespace(monotonic=lambda: clock.now))
    monkeypatch.setattr(policy.urllib.request, "urlopen", stale_response)
    oracle = policy.OracleSource("http://127.0.0.1:8091")
    with pytest.raises(policy.controller.EpisodeOver):
        oracle(observation(1), stopped=threading.Event(), deadline=0.1)
    assert timeouts == pytest.approx([0.1, 0.06, 0.02])


def test_timed_out_oracle_stops_retrying_and_next_episode_can_move(monkeypatch, expert):
    release = threading.Event()
    timeouts = []

    def read_oracle(_url, timeout):
        timeouts.append(timeout)
        if len(timeouts) == 1:
            release.wait(3)
            return io.StringIO('{"step": 0, "scene": {}}')
        return io.StringIO('{"step": 1, "scene": {}}')

    class ReadScene:
        def __init__(self, world):
            self.world = world

        def run(self):
            # The first step doesn't need vision; use the deadline for the second step's scene read.
            if self.world.obs["step"] == 0:
                self.world.step(np.full(6, 0.02), 0.5)
            self.world.scene
            self.world.step(np.full(6, 0.04), 0.5)

    monkeypatch.setattr(policy, "ACTION_TIMEOUT_S", 0.25)
    monkeypatch.setattr(policy.controller, "Expert", ReadScene)
    monkeypatch.setattr(policy.urllib.request, "urlopen", read_oracle)
    monkeypatch.setattr(policy, "SceneState", SimpleNamespace(from_dict=lambda _scene: SimpleNamespace()))
    expert.source = policy.OracleSource("http://127.0.0.1:8091")
    try:
        assert expert.act(observation(0)) == joint_action(0.02, 0.5)
        assert expert.act(observation(1)) == joint_action(0.0, 0.5)
        stalled = expert.worker
        assert len(timeouts) == 1 and 0 < timeouts[0] <= 0.25
        release.set()
        stalled.thread.join(1)
        assert not stalled.thread.is_alive() and len(timeouts) == 1
        assert expert.act(observation(1, "b")) == joint_action(0.04, 0.5)
        assert len(timeouts) == 2 and 0 < timeouts[1] <= 0.25
    finally:
        release.set()


def test_act_budget_counts_retries_not_idle_and_resets(monkeypatch, expert, capsys):
    clock = SimpleNamespace(now=0.0)

    def monotonic():
        clock.now += 0.001
        return clock.now

    waits = []

    class TimedWorker:
        def __init__(self, *_args):
            self.stopped = threading.Event()
            self.thread = SimpleNamespace(is_alive=lambda: False, join=lambda _timeout: None)

        def next_action(self, obs, deadline):
            waits.append(deadline - clock.now)
            if obs["step"] == 1:
                clock.now = deadline
                raise queue.Empty
            clock.now += 0.038
            return np.full(6, 0.02), 0.5

        def stop(self):
            self.stopped.set()

    monkeypatch.setattr(policy, "time", SimpleNamespace(monotonic=monotonic))
    monkeypatch.setattr(policy, "_ControllerWorker", TimedWorker)
    monkeypatch.setattr(policy, "ACT_BUDGET_S", 0.06)
    monkeypatch.setattr(policy, "ACTION_TIMEOUT_S", 0.05)

    assert expert.act(observation(0)) == joint_action(0.02, 0.5)
    clock.now += 600  # Engine stepping and request gaps do not spend the /act budget.
    assert expert.act(observation(0)) == joint_action(0.02, 0.5)
    assert expert.episodes["a"].spent_s == pytest.approx(0.042)
    assert expert.act(observation(1)) == joint_action(0.0, 0.5)
    assert expert.act(observation(2)) == joint_action(0.0, 0.5)
    assert expert.act(observation(0, "b")) == joint_action(0.02, 0.5)
    assert waits == pytest.approx([0.049, 0.017, 0.048])
    logs = capsys.readouterr().out
    assert "episode=a step=1 status=act_budget" in logs
    assert "episode=a step=2 status=act_budget" in logs
    assert "episode=b step=0 status=ok" in logs
    assert all("act_ms=" in line and "total_act_ms=" in line and "remaining_act_ms=" in line
               for line in logs.splitlines())


def test_act_returns_even_if_timing_sink_is_blocked_and_queue_is_full(monkeypatch, expert):
    writing = threading.Event()
    release = threading.Event()
    replied = threading.Event()
    drained = threading.Event()
    actions = []
    records = []

    def blocked_write(record):
        writing.set()
        release.wait(3)
        records.append(record)
        if len(records) == 3:
            drained.set()

    def fail(_world):
        raise RuntimeError("controller failed to initialize")

    monkeypatch.setattr(policy.controller, "Expert", fail)
    monkeypatch.setattr(policy._ActLog, "_write", staticmethod(blocked_write))
    monkeypatch.setattr(policy, "ACT_LOG_QUEUE_SIZE", 2)
    expert.log = policy._ActLog()

    def request():
        for step in range(8):
            actions.append(expert.act(observation(step)))
        replied.set()

    thread = threading.Thread(target=request, daemon=True)
    expert.log.emit("prime the blocked log sink")
    try:
        assert writing.wait(1)
        thread.start()
        assert replied.wait(1), "log backpressure blocked the action response"
        assert actions == [joint_action(0.0, 0.37)] * 8
        assert expert.log.pending.full()
    finally:
        release.set()
        if thread.ident is not None:
            thread.join(1)
    assert drained.wait(1)


@pytest.mark.skipif(os.name != "posix", reason="tests a POSIX stderr pipe")
def test_process_can_exit_with_a_full_stderr_pipe():
    program = """
import os
import resource
import sys
import threading
import time

from policy.expert_policy import _ActLog

resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
sys.stderr = open(2, "w", encoding="utf-8", closefd=False)
os.set_blocking(2, False)
for fill in (b"x" * 4096, b"x"):
    try:
        while True:
            os.write(2, fill)
    except BlockingIOError:
        pass
os.set_blocking(2, True)

entered = threading.Event()
write = _ActLog._write


def marked_write(record):
    entered.set()
    write(record)


_ActLog._write = staticmethod(marked_write)
log = _ActLog()
log.emit("this write cannot complete")
assert entered.wait(1)
time.sleep(0.1)
"""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(ROOT), str(ROOT / "rc_sdk"))))
    with subprocess.Popen([sys.executable, "-c", program], env=env, stderr=subprocess.PIPE) as child:
        try:
            # Do not drain the pipe: the policy's daemon must not prevent the interpreter from exiting.
            assert child.wait(timeout=5) == 0
        finally:
            if child.poll() is None:
                child.kill()
