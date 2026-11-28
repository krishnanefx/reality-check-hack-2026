"""The manifest runs the camera policy without an oracle or simulator installation."""
from __future__ import annotations

import json
import queue
import sys
import threading
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace

import mujoco
import numpy as np
import pytest

from scripts.selftest import check_action, make_server, request, sample_observation
from rc_sdk.server import PolicyServer, import_policy

from policy import expert_policy, geometry as G
from policy.camera_scene import CameraObservationSource
from policy.expert_policy import _PolicyWorld
from policy.fixture_geom import FixturePose, NOMINAL_XY, NOMINAL_YAW, fixture_points
from policy.scene import SceneState

ROOT = Path(__file__).resolve().parents[1]


def _arm_weights(tmp_path):
    names = ["base", "upper_arm", "forearm_link", "wrist_1_link", "wrist_2_link", "wrist_3_link"]
    axes = ["1 0 0", "0 1 0", "0 0 1"] * 2
    joints = "".join(
        f'<body name="{body}"><joint name="j{i}" type="{ "slide" if i < 3 else "hinge"}" axis="{axis}"/>'
        '<geom size=".01"/>'
        for i, (body, axis) in enumerate(zip(names, axes))
    )
    motors = "".join(f'<position joint="j{i}" ctrlrange="-6 6"/>' for i in range(6))
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><camera name="wrist" pos=".57 0 .7" fovy="61.1"/>'
        f'{joints}<site name="gripperframe" pos=".525 -.067 .5"/>{"</body>" * 6}'
        f'</worldbody><actuator>{motors}</actuator></mujoco>'
    )
    arm = tmp_path / "arm"
    arm.mkdir()
    mujoco.mj_saveModel(model, str(arm / "arm.mjb"))
    return model


def _manifest_policy():
    return import_policy(json.loads((ROOT / "manifest.json").read_text())["entry_point"])


def test_manifest_requires_detector_weights_without_oracle(tmp_path, monkeypatch):
    _arm_weights(tmp_path)
    monkeypatch.setenv("RC_WEIGHTS_DIR", str(tmp_path))
    monkeypatch.delenv("RC_ORACLE_URL", raising=False)
    policy = _manifest_policy()
    with pytest.raises(RuntimeError, match="missing camera detector weights"):
        policy.load()


@pytest.mark.parametrize("transient_failure", [False, True])
def test_manifest_drives_controller_from_detector_output_without_oracle(tmp_path, monkeypatch, transient_failure):
    model = _arm_weights(tmp_path)
    monkeypatch.setenv("RC_WEIGHTS_DIR", str(tmp_path))
    monkeypatch.delenv("RC_ORACLE_URL", raising=False)
    weights = tmp_path / "perception"
    weights.mkdir()
    (weights / "model.safetensors").touch()
    (weights / "config.json").write_text("{}")
    pose = FixturePose(*NOMINAL_XY, NOMINAL_YAW)
    fixture = {k: fixture_points(pose, v[None])[0] for k, v in G.FIXTURE_LOCAL.items()}
    spec = G.KIT["washer_m33"]
    washer = {k: np.array([.48, .08, spec.thickness / 2]) + v for k, v in G.nut_body_points(spec).items()}
    cams = {"wrist": G.WristCameraModel(model).at(np.zeros(6)),
            "left": G.side_nominal("left"), "right": G.side_nominal("right")}
    calls = []

    def detected(camera, cls, points, label=None):
        pixels = cams[camera].project(np.array(list(points.values())))
        return {"class": cls, "score": 1., "pose_label": label,
                "keypoints": {k: (float(u), float(v), 1.) for k, (u, v) in zip(points, pixels)}}

    class ImageDetector:
        def __init__(self, path):
            assert path == weights

        def __call__(self, images):
            calls.append(set(images))
            assert all(img.dtype == np.uint8 and img.shape == (360, 640, 3) for img in images.values())
            if transient_failure and len(calls) == 3:
                raise RuntimeError("transient detector failure")
            detections = {name: [detected(name, "fixture", fixture)] for name in images}
            if len(calls) > 1:
                for name in images:
                    detections[name].append(detected(name, spec.part_id, washer, "flat"))
            return detections

    module = ModuleType("policy.detector")
    module.Detector = ImageDetector
    monkeypatch.setitem(sys.modules, "policy.detector", module)
    scenes = []
    observe = CameraObservationSource.__call__

    def record_scene(source, obs):
        scene = observe(source, obs)
        scenes.append(scene)
        return scene

    monkeypatch.setattr(CameraObservationSource, "__call__", record_scene)
    policy = _manifest_policy()
    server = PolicyServer(0, policy)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    server.start_load()
    thread.start()
    try:
        assert server.ready.wait(5), server.load_error
        obs = sample_observation()
        obs["instruction"] = "Put the washer in the tray."
        obs["proprio"]["joint_pos"] = [0.] * 6
        status, reply, _ = request(port, "POST", "/act", obs)
        assert status == 200, reply
        assert reply["episode_id"] == obs["episode_id"] and reply["step"] == obs["step"]
        action = reply["action"]
        check_action(action, "camera policy")
        assert action["values"] == [0.] * 6
        assert request(port, "POST", "/act", obs)[:2] == (200, reply)
        assert calls == [{"wrist", "left", "right"}, {"left", "right"}]
        actions = []
        for i in range(1, 5):
            status, reply, _ = request(port, "POST", "/act", {**obs, "step": i})
            assert status == 200 and reply["step"] == i, reply
            check_action(reply["action"], "camera policy")
            actions.append(reply["action"])
        assert scenes[-1].goals[0].seat == "tray"
        assert any(any(action["values"]) for action in actions)
        episode = policy.episodes[obs["episode_id"]]
        monkeypatch.setattr(expert_policy, "ACT_BUDGET_S", episode.spent_s)
        count = len(calls)
        status, reply, _ = request(port, "POST", "/act", {**obs, "step": 5})
        assert status == 200 and reply["action"]["values"] == [0.] * 6
        assert episode.stopped == "act_budget" and len(calls) == count
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        if getattr(policy, "worker", None) is not None:
            policy.worker.stop()
            policy.worker.thread.join(timeout=2)


def _camera_world(model, source, logs):
    return _PolicyWorld(model, model.site("gripperframe").id, source, (sample_observation(), float("inf")),
                        queue.Queue(), queue.Queue(), threading.Event(), SimpleNamespace(emit=logs.append))


@pytest.mark.parametrize("http", [False, True])
def test_slow_opening_fit_resumes_same_camera_episode(tmp_path, monkeypatch, http):
    _arm_weights(tmp_path)
    monkeypatch.setenv("RC_WEIGHTS_DIR", str(tmp_path))
    monkeypatch.delenv("RC_ORACLE_URL", raising=False)
    monkeypatch.setattr(expert_policy, "load_image_detector", lambda _: object())
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()
    observations, fit_times = [], []

    def observe(_source, obs):
        observations.append(obs["step"])
        if obs["step"] == 0:
            start = time.monotonic()
            entered.set()
            assert release.wait(5)
            fit_times.append(time.monotonic() - start)
        return SceneState({}, {}, [], obs["step"])

    class Expert:
        def __init__(self, world):
            self.world = world

        def run(self):
            assert self.world.scene.step == 0
            self.world.step(np.full(6, .01), self.world.grip_command)
            assert self.world.scene.step == 3
            finished.set()
            self.world.step(np.full(6, .02), self.world.grip_command)

    monkeypatch.setattr(CameraObservationSource, "__call__", observe)
    monkeypatch.setattr(expert_policy.controller, "Expert", Expert)
    policy = _manifest_policy()
    obs = sample_observation()
    obs["proprio"]["gripper"] = expert_policy.controller.OPEN
    hold = {"type": "joint_delta", "values": [0.] * 6, "gripper": obs["proprio"]["gripper"]}
    server = make_server(lambda: policy) if http else None
    if server is None:
        policy.load()
        act = policy.act
    else:
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        server.start_load()
        thread.start()

        def act(envelope):
            status, reply, _ = request(port, "POST", "/act", envelope)
            assert status == 200, reply
            assert (reply["episode_id"], reply["step"]) == (envelope["episode_id"], envelope["step"])
            return reply["action"]

    try:
        if server is not None:
            assert server.ready.wait(5)
        assert act(obs) == hold
        assert entered.is_set()
        assert act(obs) == hold
        assert act({**obs, "step": 1}) == hold
        assert policy.episodes[obs["episode_id"]].stopped is None
        release.set()
        assert act({**obs, "step": 2})["values"] == [.01] * 6
        assert act({**obs, "step": 3})["values"] == [.02] * 6
        assert act({**obs, "step": 1}) == hold
        assert finished.is_set()
        assert fit_times[0] > expert_policy.ACTION_TIMEOUT_S
        assert observations == [0, 3]
    finally:
        release.set()
        if server is not None:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
        if policy.worker is not None:
            policy.worker.stop()
            policy.worker.thread.join(timeout=2)


def test_camera_error_caches_last_good_scene_only_for_failed_step(tmp_path):
    model = _arm_weights(tmp_path)
    good = SceneState({}, {}, [], 0, {"observed": ["part"]})
    recovered = SceneState({}, {}, [], 2, {"observed": ["part"]})
    calls = []

    class Source(CameraObservationSource):
        def __init__(self):
            pass

        def __call__(self, obs):
            calls.append(obs["step"])
            if obs["step"] == 1:
                raise ValueError("invalid detector output")
            return good if obs["step"] == 0 else recovered

    logs = []
    world = _camera_world(model, Source(), logs)
    assert world.scene is good
    world.obs = {**world.obs, "step": 1}
    stale = world.scene
    assert stale.step == 1 and stale.parts is good.parts and stale.extra["observed"] == []
    assert world.scene is stale
    assert good.step == 0 and good.extra["observed"] == ["part"]
    world.obs = {**world.obs, "step": 2}
    assert world.scene is recovered and calls == [0, 1, 2]
    assert "camera perception failed at step 1; will retry" in logs[0]
    assert isinstance(logs[1], ValueError)


def test_camera_error_before_first_good_scene_holds_one_step(tmp_path):
    model = _arm_weights(tmp_path)
    good = SceneState({}, {}, [], 1)

    class Source(CameraObservationSource):
        def __init__(self):
            pass

        def __call__(self, obs):
            if obs["step"] == 0:
                raise ValueError("cannot decode frame")
            return good

    world = _camera_world(model, Source(), [])

    def step(dq, grip):
        np.testing.assert_array_equal(dq, np.zeros(6))
        assert grip == 1.
        assert world.obs["step"] == 0
        world.obs = {**world.obs, "step": 1}
        return True

    world.step = step
    assert world.scene is good
