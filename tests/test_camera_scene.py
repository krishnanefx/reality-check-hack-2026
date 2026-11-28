"""Camera-only scene source checks without the practice engine or rendering."""
from __future__ import annotations

import math
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from policy import geometry as G
from policy.camera_scene import CAMERAS, CameraFrame, CameraScene
from policy.controller import Expert
from policy.fixture_geom import FixturePose, NOMINAL_XY, NOMINAL_YAW, fixture_points, seats_for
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


@pytest.mark.parametrize(("destination", "seat"), [
    ("the hole for the biggest bolt", "bore_m30"),
    ("the smallest bolt's hole", "bore_m16"),
    ("the hole for the M24 bolt", "bore_m24"),
])
def test_bolt_sized_hole_resolves_without_a_bolt(destination, seat):
    detector = ImageDetector()
    source = _camera_scene(detector)
    pose = FixturePose(*NOMINAL_XY, NOMINAL_YAW)
    fixture = {k: fixture_points(pose, v[None])[0] for k, v in G.FIXTURE_LOCAL.items()}
    spec = G.KIT["washer_m33"]
    loc = np.array([.48, .08, spec.thickness / 2])
    washer = {k: loc + v for k, v in G.nut_body_points(spec).items()}
    cams = {"wrist": source.wrist.at(np.zeros(6)), "left": G.side_nominal("left"), "right": G.side_nominal("right")}
    detector.scenes[0] = {name: [_detect(cam, "fixture", fixture), _detect(cam, spec.part_id, washer, "flat")]
                          for name, cam in cams.items()}
    scene = source.start(_frame(0), f"Put the washer over {destination}.")
    assert scene.extra["fixture_ok"] and not scene.extra["plan_pending"]
    assert not scene.extra["scope_open"]
    assert [(g.seat, g.on) for g in scene.goals] == [(seat, "")]


def test_fit_fixture_requires_separated_keypoints():
    pose = FixturePose(*NOMINAL_XY, NOMINAL_YAW)
    cam = G.side_nominal("left")
    points = {"seat_bore_m16": fixture_points(pose, G.FIXTURE_LOCAL["seat_bore_m16"][None])[0]}
    view = G.View("left", cam, [_detect(cam, "fixture", points)], True)
    assert not G.fit_fixture([view, view, view]).ok


@pytest.mark.parametrize("text,shape,classes,expected", [
    ("Insert the smaller bolt into its matching hole.", "bolt",
     ["bolt_m24x70", "bolt_m16x50"], {"bolt_m16x50"}),
    ("Insert the bolt nearer the tray into the hole that matches its size.", "bolt",
     ["bolt_m24x70", "bolt_m16x50"], {"bolt_m16x50"}),
    ("Insert the bolt farther from the robot into its matching hole.", "bolt",
     ["bolt_m24x70", "bolt_m16x50"], {"bolt_m16x50"}),
    ("Insert the leftmost bolt into its matching hole.", "bolt",
     ["bolt_m24x70", "bolt_m16x50"], {"bolt_m16x50"}),
    ("Insert the rightmost bolt into its matching hole.", "bolt",
     ["bolt_m24x70", "bolt_m16x50"], {"bolt_m24x70"}),
    ("Put each nut into its matching pocket.", "nut", ["nut_m30", "nut_m24"], {"nut_m24", "nut_m30"}),
])
def test_scope_discovery_rebinds_before_contact(text, shape, classes, expected):
    detector = ImageDetector()
    source = _camera_scene(detector)
    cams = {"wrist": source.wrist.at(np.zeros(6)), "left": G.side_nominal("left"), "right": G.side_nominal("right")}
    pose = FixturePose(*NOMINAL_XY, NOMINAL_YAW)
    fixture = {k: fixture_points(pose, v[None])[0] for k, v in G.FIXTURE_LOCAL.items()}
    body_points = G.bolt_body_points if shape == "bolt" else G.nut_body_points
    for frame in range(3):
        detector.scenes[frame] = {}
        for name, cam in cams.items():
            ds = [_detect(cam, "fixture", fixture)]
            for i, cls in enumerate(classes if frame == 1 else classes[:1]):
                spec = G.KIT[cls]
                z = spec.lying_radius
                body = {k: np.array([.49 + .13 * i, -.13 + .02 * i, z]) + v for k, v in body_points(spec).items()}
                ds.append(_detect(cam, cls, body, "lying" if shape == "bolt" else "flat"))
            detector.scenes[frame][name] = ds
    start = source.start(_frame(0), text)
    assert start.extra["scope_open"] and start.extra["retry_until"] > 0
    if shape == "bolt":
        assert not start.goals
        for step in range(1, 10):
            incomplete = source.update(_frame(0), step)
            assert incomplete.extra["plan_pending"] and not incomplete.goals
    refreshed = source.update(_frame(1), 16)
    assert not refreshed.extra["plan_pending"]
    assert {refreshed.parts[g.part].spec.part_id for g in refreshed.goals} == expected
    source.commit_plan()
    assert source.update(_frame(2), 30).goals == refreshed.goals


def test_resolved_relative_scope_does_not_wait_or_refit_for_unrelated_single_view_detection(monkeypatch):
    detector = ImageDetector()
    source = _camera_scene(detector)
    cams = {"wrist": source.wrist.at(np.zeros(6)), "left": G.side_nominal("left"), "right": G.side_nominal("right")}
    pose = FixturePose(*NOMINAL_XY, NOMINAL_YAW)
    fixture = {k: fixture_points(pose, v[None])[0] for k, v in G.FIXTURE_LOCAL.items()}

    def part(cam, cls, x):
        spec = G.KIT[cls]
        body = G.bolt_body_points(spec) if spec.shape == "bolt" else G.nut_body_points(spec)
        points = {k: np.array([x, -.13, spec.lying_radius]) + v for k, v in body.items()}
        return _detect(cam, cls, points, "lying" if spec.shape == "bolt" else "flat")

    detector.scenes[0] = {
        name: [_detect(cam, "fixture", fixture), part(cam, "bolt_m16x50", .49),
               part(cam, "bolt_m24x70", .59), part(cam, "nut_m30", .68)]
        for name, cam in cams.items()
    }
    detector.scenes[1] = {name: ds.copy() for name, ds in detector.scenes[0].items()}
    detector.scenes[1]["wrist"].append(part(cams["wrist"], "nut_m30", .55))
    start = source.start(_frame(0), "Seat the smaller bolt in its matching hole and the nut in its matching hex pocket.")
    assert start.extra["scope_open"] and start.extra["retry_until"] == 0

    def unexpected(*args):
        pytest.fail("no new scoped part or fixture evidence to refit")

    monkeypatch.setattr(source, "_estimate", unexpected)
    refreshed = source.update(_frame(1), 1)
    assert refreshed.goals == start.goals
    assert {goal.seat for goal in refreshed.goals} == {"bore_m16", "hex_m30"}
    assert len(refreshed.parts) == len(start.parts)


def test_missing_relative_bolt_does_not_hide_an_independent_nut_goal():
    detector = ImageDetector()
    source = _camera_scene(detector)
    cams = {"wrist": source.wrist.at(np.zeros(6)), "left": G.side_nominal("left"), "right": G.side_nominal("right")}
    pose = FixturePose(*NOMINAL_XY, NOMINAL_YAW)
    fixture = {k: fixture_points(pose, v[None])[0] for k, v in G.FIXTURE_LOCAL.items()}

    def part(cam, cls, x, points, label):
        spec = G.KIT[cls]
        return _detect(cam, cls, {k: np.array([x, -.13, spec.lying_radius]) + v
                                  for k, v in points(spec).items()}, label)

    detector.scenes[0] = {
        name: [_detect(cam, "fixture", fixture), part(cam, "bolt_m24x70", .59, G.bolt_body_points, "lying"),
               part(cam, "nut_m30", .68, G.nut_body_points, "flat")]
        for name, cam in cams.items()
    }
    detector.scenes[1] = {name: [*ds, part(cams[name], "bolt_m16x50", .49, G.bolt_body_points, "lying")]
                          for name, ds in detector.scenes[0].items()}
    start = source.start(_frame(0), "Seat the smaller bolt in its matching hole and the nut in its matching hex pocket.")
    assert start.extra["plan_pending"] and {goal.seat for goal in start.goals} == {"hex_m30"}
    source.commit_plan()
    assert not source.plan_committed
    refreshed = source.update(_frame(1), 20)
    assert not refreshed.extra["plan_pending"]
    assert {goal.seat for goal in refreshed.goals} == {"hex_m30", "bore_m16"}


def _provisional_nut_reclassification_scene():
    detector = ImageDetector()
    source = _camera_scene(detector)
    cams = {"wrist": source.wrist.at(np.zeros(6)), "left": G.side_nominal("left"), "right": G.side_nominal("right")}
    pose = FixturePose(*NOMINAL_XY, NOMINAL_YAW)
    fixture = {k: fixture_points(pose, v[None])[0] for k, v in G.FIXTURE_LOCAL.items()}

    def part(cam, cls, x, points, label):
        spec = G.KIT[cls]
        return _detect(cam, cls, {k: np.array([x, -.13, spec.lying_radius]) + v
                                  for k, v in points(spec).items()}, label)

    detector.scenes[0] = {
        name: [_detect(cam, "fixture", fixture), part(cam, "bolt_m24x70", .59, G.bolt_body_points, "lying"),
               part(cam, "nut_m30", .68, G.nut_body_points, "flat")]
        for name, cam in cams.items()
    }
    detector.scenes[1] = {
        name: [*ds[:-1], part(cams[name], "nut_m24", .68, G.nut_body_points, "flat")]
        for name, ds in detector.scenes[0].items()
    }
    start = source.start(_frame(0), "Seat the smaller bolt in its matching hole and the nut in its matching hex pocket.")
    return source, start


def test_provisional_grasp_survives_nearby_class_correction():
    source, start = _provisional_nut_reclassification_scene()
    goal, = start.goals
    assert start.extra["plan_pending"]
    start.extra["conf"][goal.part] = 0.
    expert = Expert.__new__(Expert)
    expert.freeze, expert.name, expert.pending_goals = False, goal.part, start.goals.copy()
    expert.w = SimpleNamespace(scene=start, commit_plan=source.commit_plan)
    expert.commit_plan()

    expert.w.scene = source.update(_frame(1), 20)
    assert not expert.lifted(goal.part, start.parts[goal.part].pos[2])
    assert expert.w.scene.extra["plan_pending"]
    source.finish_goal()
    corrected = source.update(_frame(1), 21)
    assert goal.part not in corrected.parts


def test_rebuilt_track_gets_a_new_provisional_placement_attempt():
    source, start = _provisional_nut_reclassification_scene()
    start.extra["retry_until"] = 0

    class World:
        target = np.zeros(6)
        gripper = 1.
        steps = 0

        @property
        def scene(self):
            return source.current

        def step(self, dq, grip):
            self.steps += 1
            if self.steps == 1:
                source.current.extra["conf"][source.current.goals[0].part] = 0.
                intermediate = source.update(_frame(1), 1)
                assert intermediate.goals[0].seat == "hex_m24"
                intermediate.extra["conf"][intermediate.goals[0].part] = 0.
                rebuilt = source.update(_frame(0), 2)
                assert rebuilt.extra["plan_pending"] and rebuilt.goals[0].seat == "hex_m30"
                rebuilt.extra["retry_until"] = 0
            return self.steps < 10

    expert = Expert.__new__(Expert)
    expert.w = World()
    expert.kin = SimpleNamespace(fk=lambda _: (np.zeros(3), np.eye(3)))
    expert.freeze, expert.free_g = False, 1.
    attempts = []

    def pick_and_place(goal, kinds):
        attempts.append(goal.part)
        return len(attempts) > 1

    expert.pick_and_place = pick_and_place
    expert.run()
    assert len(attempts) == 2 and attempts[0] != attempts[1]


def test_each_nut_opening_scan_counts_frames_not_skipped_actions():
    detector = ImageDetector()
    source = _camera_scene(detector)
    pose = FixturePose(*NOMINAL_XY, NOMINAL_YAW)
    fixture = {k: fixture_points(pose, v[None])[0] for k, v in G.FIXTURE_LOCAL.items()}
    cams = {"wrist": source.wrist.at(np.zeros(6)), "left": G.side_nominal("left"), "right": G.side_nominal("right")}

    def nut(cam, cls, x):
        spec = G.KIT[cls]
        points = {key: np.array([x, -.13, spec.lying_radius]) + v for key, v in G.nut_body_points(spec).items()}
        return _detect(cam, cls, points, "flat")

    detector.scenes[0] = {name: [_detect(cam, "fixture", fixture), nut(cam, "nut_m30", .49)]
                          for name, cam in cams.items()}
    detector.scenes[1] = {name: ds.copy() for name, ds in detector.scenes[0].items()}
    detector.scenes[1]["wrist"].append(nut(cams["wrist"], "nut_m24", .62))
    start = source.start(_frame(0), "Put each nut into its matching pocket.")
    assert {goal.seat for goal in start.goals} == {"hex_m30"}
    assert start.step < start.extra["retry_until"]
    refreshed = source.update(_frame(1), step=16)
    assert {goal.seat for goal in refreshed.goals} == {"hex_m30", "hex_m24"}
    assert refreshed.step < refreshed.extra["retry_until"]
    source.update(_frame(1), step=20)
    last = source.update(_frame(1), step=24)
    assert last.step >= last.extra["retry_until"]


def test_displaced_nut_reacquired_only_with_multiple_views():
    detector = ImageDetector()
    source = _camera_scene(detector)
    spec = G.KIT["nut_m30"]
    origin = np.array([.51, -.16, spec.thickness / 2])
    displaced = origin + [.25, 0., 0.]
    cams = {name: G.side_nominal(name) for name in ("left", "right")}
    cams["wrist"] = source.wrist.at(np.zeros(6))
    pose = FixturePose(*NOMINAL_XY, NOMINAL_YAW)
    fixture = {k: fixture_points(pose, v[None])[0] for k, v in G.FIXTURE_LOCAL.items()}

    def nut(cam, pos):
        return _detect(cam, spec.part_id, {k: pos + v for k, v in G.nut_body_points(spec).items()}, "flat")

    detector.scenes[0] = {name: [_detect(cam, "fixture", fixture), nut(cam, origin)] for name, cam in cams.items()}
    detector.scenes[1] = {}
    detector.scenes[2] = {"wrist": [nut(cams["wrist"], displaced)]}
    detector.scenes[3] = {name: [nut(cam, displaced)] for name, cam in cams.items()}
    start = source.start(_frame(0), "Move the nut to the tray.")
    name = start.goals[0].part
    assert source.update(_frame(1), 10).extra["observed"] == []
    assert source.update(_frame(2), 20).extra["observed"] == []
    found = source.update(_frame(3), 30)
    assert found.extra["observed"] == [name] and found.goals == start.goals
    np.testing.assert_allclose(found.parts[name].pos, displaced, atol=.003)


def test_fixture_fit_uses_both_sides_or_recovers_on_a_later_wrist_frame():
    detector = ImageDetector()
    source = _camera_scene(detector)
    pose = FixturePose(NOMINAL_XY[0] + .035, NOMINAL_XY[1] - .02, NOMINAL_YAW + .16)
    points = {k: fixture_points(pose, v[None])[0] for k, v in G.FIXTURE_LOCAL.items()}
    detector.scenes[0] = {name: [_detect(G.side_nominal(name), "fixture", points)] for name in ("left", "right")}
    detector.scenes[1] = {"left": detector.scenes[0]["left"]}
    detector.scenes[2] = {"wrist": [_detect(source.wrist.at(np.zeros(6)), "fixture", points)]}
    side_fit = source.start(_frame(0), "Move the bolt to the tray.")
    assert side_fit.extra["fixture_ok"] and not side_fit.extra["wrist_fixture_ok"]
    np.testing.assert_allclose(side_fit.seats["tray"].xy, seats_for(pose)["tray"].xy, atol=.002)
    assert not source.start(_frame(1), "Move the bolt to the tray.").extra["fixture_ok"]
    wrist_fit = source.update(_frame(2), 1)
    assert wrist_fit.extra["wrist_fixture_ok"]
    np.testing.assert_allclose(wrist_fit.seats["tray"].xy, seats_for(pose)["tray"].xy, atol=.002)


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
