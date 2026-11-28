"""Tests for wrist flat estimation and the hex pocket search."""
import base64
import math
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from policy import controller
from policy.perception import KIT, Camera, fit_flat_nut_yaw, observe_nut_bottom
from policy.scene import PartState, SceneState, Seat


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


class PocketProbe(controller.Expert):
    def __init__(self, valid_angle, blocked_depths=None):
        self.name, self.free_g = "nut", controller.OPEN
        self.cmd, self.R = np.array([0.6, 0.0, 0.22]), controller.rot_down(0.0)
        self.measured = self.cmd.copy()
        self.kin = SimpleNamespace(fk=lambda _: (self.measured.copy(), self.R))
        nut = PartState("nut", KIT["nut_m30"], self.cmd.copy(), np.eye(3))
        self.w = SimpleNamespace(q=None, scene=SceneState({"nut": nut}, {}, []))
        self.valid_angle = valid_angle
        self.blocked_depths = blocked_depths or {}
        self.probes = []
        self.release = None
        self.observed_bottom = None
        self._action_step = 0

    def pocket_nut_bottom(self, seat, part):
        return self.observed_bottom

    def _go(self, pos, R, grip, **kw):
        bottom = pos[2] - 0.5 * self.sc.spec("nut").thickness
        yaw = round(math.degrees(math.atan2(R[1, 1], R[0, 1])))
        self.cmd, self.R = pos.copy(), R
        self.measured = pos.copy()
        if grip == controller.CLOSED and bottom < 0.115:
            self.probes.append(yaw)
            self.observed_bottom = bottom
            if yaw != self.valid_angle:
                self.observed_bottom = max(bottom, 0.115 - self.blocked_depths.get(yaw, 0))
        if grip == controller.OPEN and self.release is None:
            self.release = (yaw, bottom)
        self.sc.parts["nut"].pos = self.measured


def test_pocket_search_checks_descent_before_releasing():
    seat = Seat("pocket", "hex_pocket", (0.6, 0.0), 0.102, 0.115)
    found = PocketProbe(valid_angle=-8)
    assert found.place_in_pocket(None, seat, controller.CLOSED)
    assert found.probes == [0, 8, -8]
    assert found.release[0] == -8
    assert found.release[1] < seat.top_z

    blocked = PocketProbe(valid_angle=None)
    assert blocked.place_in_pocket(None, seat, controller.CLOSED)
    assert blocked.probes == [0, 8, -8, 16, -16]
    assert blocked.release[0] == 0
    assert blocked.release[1] > seat.top_z


def test_chamfer_contact_does_not_stop_pocket_search():
    seat = Seat("hex_m30", "hex_pocket", (0.6, 0.0), 0.102, 0.115, chamfer=0.004)
    found = PocketProbe(valid_angle=-8, blocked_depths={0: 0.0035})
    assert found.place_in_pocket(None, seat, controller.CLOSED)
    assert found.probes == [0, 8, -8]
    assert found.release[0] == -8
    assert found.release[1] <= seat.floor_z + 0.002

    blocked = PocketProbe(valid_angle=None, blocked_depths={0: 0.0035, 8: 0.007})
    assert blocked.place_in_pocket(None, seat, controller.CLOSED)
    assert blocked.probes == [0, 8, -8, 16, -16]
    assert blocked.release[0] == 8
    assert blocked.release[1] > seat.top_z


def test_wrist_observes_nut_stopped_above_the_floor():
    cam = Camera(np.array([0.0, 0.0, 0.24]), np.eye(3), 55)
    nut = KIT["nut_m30"]
    bottom = 0.112
    corners = np.radians(np.arange(30, 360, 60))
    r = nut.across_flats / math.sqrt(3)
    hexagon = np.column_stack([r * np.cos(corners), r * np.sin(corners), np.full(6, bottom + nut.thickness)])
    img = np.zeros((360, 640, 3), np.uint8)
    cv2.fillConvexPoly(img, np.rint(cam.project(hexagon) - 0.5).astype(np.int32), (200, 200, 200))
    got = observe_nut_bottom(img, cam, (0.0, 0.0), nut, 0.102, 0.115)
    assert got is not None and abs(got - bottom) <= 0.001
    assert observe_nut_bottom(np.zeros_like(img), cam, (0.0, 0.0), nut, 0.102, 0.115) is None


def test_clipped_motion_stops_after_its_action_budget():
    ex = PocketProbe(valid_angle=None)
    ex.w.target = np.zeros(controller.NJ)
    ex.kin.ik = lambda *_: np.ones(controller.NJ)
    actions = []
    ex.w.step = lambda dq, grip: actions.append(dq) or True
    with pytest.raises(controller.MotionLimit):
        ex.move(ex.cmd, ex.R, controller.CLOSED, deadline=3)
    assert len(actions) == 3


def test_pocket_probe_reserves_actions_for_fallback():
    seat = Seat("hex_m30", "hex_pocket", (0.6, 0.0), 0.102, 0.115, chamfer=0.004)
    expert = PocketProbe(valid_angle=None)
    expert.sc.step = 1159
    go = expert._go

    def capped_go(*args, deadline=None, **kw):
        if deadline is not None:
            if expert._action_step >= deadline:
                raise controller.MotionLimit
            expert._action_step += 1
        return go(*args, **kw)

    expert._go = capped_go
    assert expert.place_in_pocket(None, seat, controller.CLOSED)
    assert expert.probes == []
    assert expert.release[1] > seat.top_z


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
