"""Tests for wrist flat estimation before grasping a nut."""
import base64
import math
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from policy import controller
from policy.perception import KIT, Camera, fit_flat_nut_yaw
from policy.scene import PartState, SceneState


def test_wrist_fit_recovers_flat_normal_modulo_sixty():
    cam = Camera(np.array([0.03, -0.04, 0.32]), np.eye(3), 55)
    nut = KIT["nut_m30"]
    centre = np.array([0.0, 0.0, nut.thickness / 2])
    yaw = math.radians(-103)
    corners = yaw + np.radians(np.arange(30, 360, 60))
    r = nut.across_flats / math.sqrt(3)
    hexagon = np.column_stack([r * np.cos(corners), r * np.sin(corners), np.full(6, nut.thickness)])
    img = np.zeros((360, 640, 3), np.uint8)
    cv2.fillConvexPoly(img, np.rint(cam.project(hexagon) - 0.5).astype(np.int32), (200, 200, 200))
    got = fit_flat_nut_yaw(img, cam, centre + [0.002, -0.002, 0], nut)
    assert got is not None
    assert abs(controller.wrap(6 * (got - yaw)) / 6) <= math.radians(2)
    assert fit_flat_nut_yaw(np.zeros_like(img), cam, centre, nut) is None


@pytest.mark.parametrize("fit, expected", [(1, 61), (32, None), (None, None)])
def test_pregrasp_fit_uses_nearest_flat_and_rejects_large_corrections(monkeypatch, fit, expected):
    from policy import perception

    expert = controller.Expert.__new__(controller.Expert)
    expert.name = "nut"
    nut = KIT["nut_m30"]
    centre = np.array([0.0, 0.0, nut.thickness / 2])
    state = PartState("nut", nut, centre, np.eye(3))
    expert.w = SimpleNamespace(scene=SceneState({"nut": state}, {}, []))
    expert.freeze = False
    expert.wrist_view = lambda: (None, None)
    monkeypatch.setattr(perception, "fit_flat_nut_yaw",
                        lambda *args: None if fit is None else math.radians(fit))

    yaw = expert.look_at_nut(math.radians(59))

    if expected is None:
        assert yaw is None
    else:
        assert math.degrees(yaw) == pytest.approx(expected)


def test_policy_world_rejects_corrupt_wrist_frames(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "rc_sdk"))
    from policy.expert_policy import _PolicyWorld

    world = _PolicyWorld.__new__(_PolicyWorld)
    for invalid in (None, "", "abc", "%%%%", "AA==", 17):
        world.obs = {"images": {"wrist": invalid}}
        assert world.wrist_rgb() is None

    img = np.zeros((360, 640, 3), np.uint8)
    img[:] = (30, 90, 140)
    _, encoded = cv2.imencode(".jpg", img)
    world.obs = {"images": {"wrist": base64.b64encode(encoded).decode()}}
    assert np.allclose(world.wrist_rgb()[0, 0], (140, 90, 30), atol=2)


def test_benchmark_forwards_archived_wrist_look_signature(monkeypatch):
    pytest.importorskip("rc_engine")
    from tools.eval_nut_yaw import MeasuredExpert

    calls = []

    def archived_look(self, pos, R, hold_g):
        calls.append((pos, R, hold_g))
        return 0.0

    monkeypatch.setattr(controller.Expert, "look_at_nut", archived_look)
    expert = MeasuredExpert.__new__(MeasuredExpert)
    expert.looks = expert.fixed = 0
    assert expert.look_at_nut("pos", "R", hold_g=controller.OPEN) == 0.0
    assert calls == [("pos", "R", controller.OPEN)]
    assert (expert.looks, expert.fixed) == (1, 1)
