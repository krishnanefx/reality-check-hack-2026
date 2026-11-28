"""Camera-only scene source checks without the practice engine or rendering."""
from __future__ import annotations

import math

import mujoco
import numpy as np

from policy import geometry as G
from policy.camera_scene import CAMERAS, CameraFrame, CameraScene
from policy.fixture_geom import FixturePose, NOMINAL_XY, NOMINAL_YAW, fixture_points
from policy.scene import PartState
from tools.eval_geometry import LEVELS, corrupt_dets


class ImageDetector:
    def __init__(self):
        self.scenes = {}

    def detect(self, frame):
        return self.scenes[int(frame.images["wrist"][0, 0, 0])]


def _camera_scene(detector):
    joints = "".join(f'<body><joint/><geom size=".01"/></body>' for _ in range(6))
    model = mujoco.MjModel.from_xml_string(
        f'<mujoco><worldbody>{joints}<camera name="wrist" pos=".57 0 .7" fovy="61.1"/></worldbody></mujoco>')
    return CameraScene(model, detector)


def _detect(cam, cls, points, label=""):
    return G.Detection(cls, {name: (float(u), float(v), 1.)
                             for name, (u, v) in zip(points, cam.project(np.array(list(points.values()))))}, label)


def _frame(i, joints=True):
    return CameraFrame({name: np.full((1, 1, 3), i, np.uint8) for name in CAMERAS}, np.zeros(6) if joints else None)


def test_swappable_detector_parses_and_tracks_a_lifted_washer():
    detector = ImageDetector()
    source = _camera_scene(detector)
    spec = G.KIT["washer_m33"]
    cams = {"wrist": source.wrist.at(np.zeros(6)), "left": G.side_nominal("left"), "right": G.side_nominal("right")}
    pose = FixturePose(*NOMINAL_XY, NOMINAL_YAW)
    locs = {0: np.array([.48, .08, spec.thickness / 2]), 1: np.array([.48, .08, .14])}
    for i, loc in locs.items():
        detector.scenes[i] = {}
        for name, cam in cams.items():
            fixture = _detect(cam, "fixture", {k: fixture_points(pose, v[None])[0] for k, v in G.FIXTURE_LOCAL.items()})
            washer = _detect(cam, spec.part_id, {k: loc + v for k, v in G.nut_body_points(spec).items()}, "flat")
            detector.scenes[i][name] = [fixture, washer] if i == 0 else [washer]
    start = source.start(_frame(0), "Put the washer in the tray.")
    assert start.extra["fixture_ok"]
    assert len(start.goals) == 1 and start.goals[0].seat == "tray"
    part_id = start.goals[0].part
    live = source.update(_frame(1), 42)
    assert live.goals == start.goals
    assert live.step == 42 and live.extra["observed"] == [part_id]
    np.testing.assert_allclose(live.parts[part_id].pos, locs[1], atol=.002)
    detector.scenes[2] = {}
    missing = source.update(_frame(2), 43)
    assert missing.extra["observed"] == []
    np.testing.assert_array_equal(missing.parts[part_id].pos, live.parts[part_id].pos)


def test_fit_fixture_requires_separated_keypoints():
    pose = FixturePose(*NOMINAL_XY, NOMINAL_YAW)
    cam = G.side_nominal("left")
    points = {"seat_bore_m16": fixture_points(pose, G.FIXTURE_LOCAL["seat_bore_m16"][None])[0]}
    view = G.View("left", cam, [_detect(cam, "fixture", points)], True)
    assert not G.fit_fixture([view, view, view]).ok


def test_unconstrained_bolt_fit_recovers_airborne_position_and_axis():
    spec = G.KIT["bolt_m16x50"]
    pos = np.array([.55, -.07, .2])
    current = G._bolt_R(.2, math.pi / 3)
    prior = PartState("target", spec, pos.copy(), np.eye(3))
    body = G.bolt_body_points(spec)
    kps = {k: pos + current @ v for k, v in body.items()}
    cams = [G.side_nominal("left"), G.side_nominal("right")]
    views = [(cam, _detect(cam, spec.part_id, kps, "leaning"), 1.) for cam in cams]
    fit = G.update_part(prior, (prior.pos, prior.R), views)
    assert fit is not None
    np.testing.assert_allclose(fit.pos, pos, atol=.001)
    np.testing.assert_allclose(fit.R[:, 0], current[:, 0], atol=.02)


def test_corruption_keeps_only_pixel_observations():
    labels = {
        "instances": [{"id": 3, "class": "bolt_m16x50", "pose_label": "lying", "pos": [1, 2, 3]}],
        "cameras": {"wrist": {"instances": {"3": {"pixels": 40, "keypoints": {
            "centre": [10., 20., 1], "head": [12., 22., 1], "tip": [8., 18., 0],
        }}}}},
    }
    noise = {**LEVELS["clean"], "sigma": 0., "perfect": True}
    mask = np.full((8, 8), 3)
    clean = corrupt_dets(labels, "wrist", noise, np.random.default_rng(3), segmentation=mask)
    assert clean[0].kps == {"centre": (10., 20., 1.), "head": (12., 22., 1.)}
    assert clean[0].mask.all()
    misses = corrupt_dets(labels, "wrist", {**noise, "miss": 1.}, np.random.default_rng(3))
    assert not misses
    for d in corrupt_dets(labels, "wrist", {**noise, "scale": .5}, np.random.default_rng(3)):
        assert d.kps["centre"] == clean[0].kps["centre"]
        assert d.kps["head"] != clean[0].kps["head"]
