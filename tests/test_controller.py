from types import SimpleNamespace

import numpy as np
import pytest

from policy.controller import (CONTROL_DT, DEFAULT_PARAMS, FIXTURE_CLEARANCE, OPEN, EpisodeOver, Expert,
                               FixtureClearance, Kinematics, NJ, PlanChanged, Stuck, axis_rot, rot_down)
from policy.fixture_geom import FixturePose, seats_for
from policy.scene import Goal, SceneState


def test_safe_step_reserves_flange_speed_margin_on_fixture_reorientation():
    pytest.importorskip("rc_engine")
    from expert.scripted import arm_model

    model = arm_model()
    kin = Kinematics(model, model.site("gripperframe").id)
    q = np.array([-2.761311, -2.746121, -1.699876, -3.267658, 1.351063, 4.715692])
    dq = np.array([-0.038778, 0.010583, -0.001416, -0.038778, 0.038778, 0.038778])
    flange = kin.flange_pos(q)
    assert np.linalg.norm(kin.flange_pos(q + dq) - flange) / CONTROL_DT > 0.44
    limited = kin.safe_step(q, dq, q)
    assert 0.36 < np.linalg.norm(kin.flange_pos(q + limited) - flange) / CONTROL_DT <= 0.38
    measured = np.array([-2.649896, -2.701236, -1.685487, -3.244412, 1.310538, 4.670678])
    lag_limited = kin.safe_step(q, dq, measured)
    assert 0.06 < np.linalg.norm(kin.flange_pos(q + lag_limited) - flange) / CONTROL_DT <= 0.08
    np.testing.assert_allclose(kin.safe_step(q, -dq, measured), kin.safe_step(q, -dq, q))
    brake = kin.hold_step(q, measured)
    assert np.linalg.norm(kin.flange_pos(q + brake) - kin.flange_pos(measured)) < np.linalg.norm(
        kin.flange_pos(q) - kin.flange_pos(measured))
    np.testing.assert_array_equal(kin.hold_step(q, q), np.zeros(NJ))


def test_move_stops_when_joint_target_cannot_converge():
    actions = []

    def step(dq, grip):
        actions.append((dq, grip))
        return True

    expert = Expert.__new__(Expert)
    expert.params = DEFAULT_PARAMS
    expert.w = SimpleNamespace(target=np.zeros(NJ), q=np.zeros(NJ), step=step)
    expert.kin = SimpleNamespace(ik=lambda q, pos, R: np.ones(NJ),
                                 safe_step=lambda q, dq, measured: np.zeros(NJ))
    expert.cmd, expert.R = np.zeros(3), np.eye(3)
    expert.held = None
    with pytest.raises(Stuck):
        expert.move(expert.cmd, expert.R, 0.)
    assert not actions


def test_move_gives_up_on_negligible_but_nonzero_ik_progress():
    expert = Expert.__new__(Expert)
    expert.params, expert.held = DEFAULT_PARAMS, None
    joints = np.zeros(NJ)
    count = 0

    def step(dq, grip):
        nonlocal count
        joints[:] += dq
        count += 1
        return True

    expert.w = SimpleNamespace(target=joints, q=joints, step=step)
    expert.kin = SimpleNamespace(ik=lambda *_: np.ones(NJ), safe_step=lambda *_: np.full(NJ, 1e-5))
    expert.cmd, expert.R = np.zeros(3), np.eye(3)
    with pytest.raises(Stuck):
        expert.move(expert.cmd, expert.R, OPEN)
    assert 1 <= count <= 61


@pytest.mark.parametrize("obstruction", [None, .10])
def test_contact_guard_allows_tracking_lag_but_backs_off_a_blocked_descent(obstruction):
    expert = Expert.__new__(Expert)
    expert.params = DEFAULT_PARAMS
    expert.held, expert.free_g, expert.verbose = None, OPEN, False
    target = np.array([.15, 0., 0., 0., 0., 0.])
    measured = target.copy()
    actions = []

    def step(dq, grip):
        target[:] += dq
        measured[:] += np.clip(target - measured, -.010, .010)
        if obstruction is not None:
            measured[0] = max(obstruction, measured[0])
        actions.append(dq[0])
        return True

    def fk(q):
        return np.array([0., 0., q[0]]), np.eye(3)

    expert.w = SimpleNamespace(target=target, q=measured, step=step)
    expert.kin = SimpleNamespace(fk=fk, ik=lambda q, p, R: np.array([p[2], *q[1:]]),
                                 safe_step=lambda q, dq, measured: dq,
                                 hold_step=lambda q, measured: np.zeros(NJ))
    expert.cmd, expert.R = fk(target)
    destination = np.array([0., 0., .05])

    if obstruction is None:
        assert expert.move(destination, expert.R, OPEN, guard=True, hold=3)
        assert measured[0] == pytest.approx(.05)
    else:
        with pytest.raises(Stuck):
            expert.move(destination, expert.R, OPEN, guard=True)
        assert actions[-1] > 0.
        assert len(actions) < 12


def test_fixture_clearance_checks_pad_overhang_at_rotated_fixture_edge():
    pytest.importorskip("rc_engine")
    from expert.scripted import arm_model

    model = arm_model()
    kin = Kinematics(model, model.site("gripperframe").id)
    pose = FixturePose(.59, -.03, -.8)
    clearance = FixtureClearance(seats_for(pose)["tray"], kin.tool_boxes)
    pinch = np.array([*pose.to_world([.155, 0.])[0], .08])
    cross_edge = rot_down(pose.yaw)
    along_edge = rot_down(pose.yaw + np.pi / 2)
    assert clearance.margin(pinch, cross_edge) < 0.
    assert clearance.margin(pinch, along_edge) >= FIXTURE_CLEARANCE
    grasp, rotation = clearance.grasp(pinch, cross_edge, np.array([0., 0., 1.]))
    assert clearance.margin(grasp, rotation) >= FIXTURE_CLEARANCE
    height = clearance.rotation_height(pinch, along_edge, cross_edge)
    assert height > pinch[2]
    assert clearance.margin(np.array([*pinch[:2], height]), cross_edge) >= FIXTURE_CLEARANCE - 1e-8
    release = clearance.setdown(pinch, cross_edge)
    assert release[2] == pinch[2]
    assert clearance.margin(release, cross_edge) >= FIXTURE_CLEARANCE
    lift = np.array([*pinch[:2], .16])
    np.testing.assert_allclose(clearance.extraction(pinch, lift), [*pose.to_world([.190, 0.])[0], .16])


def test_blocked_waypoint_recovers_from_reachable_pose_before_retrying():
    expert = Expert.__new__(Expert)
    expert.params = DEFAULT_PARAMS
    expert.held, expert.free_g, expert.pending_goals, expert.verbose = None, OPEN, None, False
    target = np.array([0., .1, 0., 0., 0., 0.])
    actions, attempts = [], []

    def step(dq, grip):
        actions.append((dq, grip))
        target[:] += dq
        return len(actions) < 1200

    def ik(q, pos, rot):
        result = q.copy()
        result[:2] = pos[[0, 2]]
        return result

    def fk(q):
        return np.array([q[0], 0., q[1]]), np.eye(3)

    def safe_step(q, dq, measured):
        return np.clip(dq, [0., -.05, -.05, -.05, -.05, -.05], [0., .05, .05, .05, .05, .05])

    def pick(goal, kinds):
        attempts.append(len(actions))
        if len(attempts) == 1:
            expert._go(np.array([.1, 0., .1]), np.eye(3), 0.)
        else:
            np.testing.assert_allclose(fk(target)[0], [0., 0., .3], atol=.01)
        return True

    expert.w = SimpleNamespace(target=target, q=target, step=step)
    expert.kin = SimpleNamespace(ik=ik, fk=fk, safe_step=safe_step, hold_step=lambda *_: np.zeros(NJ))
    expert.cmd, expert.R = fk(target)
    expert.pick_and_place = pick
    kinds = []
    expert.execute_goals([Goal("bolt")], kinds)
    assert kinds == ["stuck"]
    assert len(attempts) == 2 and attempts[1] < 100
    assert any(grip == OPEN for _, grip in actions)


def test_controller_relooks_after_each_completed_motion_phase():
    events = []
    expert = Expert.__new__(Expert)
    expert.pending_goals = None
    expert.w = SimpleNamespace(look=lambda: events.append("look"))

    def move(completed):
        events.append("move")
        return completed

    expert.move = move
    expert._go(True)
    expert._go(True)
    with pytest.raises(EpisodeOver):
        expert._go(False)
    assert events == ["move", "look", "move", "look", "move"]


def test_leaning_bolt_lands_inside_tray():
    pytest.importorskip("rc_engine")
    from expert.scripted import Expert, make_env

    env = make_env("bolt_to_tray")
    env.render = False
    result = Expert(env).run(seed=0)
    assert result["success"], result


def test_pregrasp_phase_abandons_changed_scope_plan():
    scene = SimpleNamespace(goals=["decoy"])
    expert = Expert.__new__(Expert)
    expert.w = SimpleNamespace(scene=scene, look=lambda: setattr(scene, "goals", ["target"]))
    expert.freeze = False
    expert.pending_goals = list(scene.goals)
    expert.move = lambda: True
    with pytest.raises(PlanChanged):
        expert._go()


def test_incomplete_plan_keeps_relooking_beyond_opening_deadline():
    goal = Goal("target", "tray")

    class World:
        target = np.zeros(NJ)
        step_no = 0

        @property
        def gripper(self):
            return .99 - .003 * self.step_no

        @property
        def scene(self):
            looks.append(self.step_no)
            pending = self.step_no < 10
            return SceneState({}, {}, [] if pending else [goal], self.step_no,
                              {"retry_until": 8, "plan_pending": pending})

        def step(self, dq, grip):
            np.testing.assert_array_equal(dq, np.zeros(NJ))
            assert grip == OPEN
            self.step_no += 1
            return True

    looks = []
    expert = Expert.__new__(Expert)
    expert.w = World()
    expert.kin = SimpleNamespace(fk=lambda _: (np.zeros(3), np.eye(3)))
    expert.freeze, expert.free_g = False, OPEN

    def execute(goals, kinds):
        assert goals == [goal]
        kinds.append("recovered")
        raise EpisodeOver

    expert.execute_goals = execute
    assert expert.run() == ["recovered"]
    assert looks[:9] == list(range(9))
    assert looks[-1] == 13


@pytest.mark.parametrize("first_nut_succeeds, retry_fails", [(True, False), (False, False), (False, True)])
def test_resolved_goal_moves_while_another_goal_remains_missing(first_nut_succeeds, retry_fails):
    nut, bolt = Goal("nut", "hex_m30"), Goal("bolt", "bore_m16")
    calls = []

    class World:
        target = np.zeros(NJ)
        gripper = OPEN
        step_no = 0

        @property
        def scene(self):
            pending = self.step_no < 20
            goals = [nut, bolt] if retry_fails else [bolt, nut]
            return SceneState({}, {}, [nut] if pending else goals, self.step_no,
                              {"retry_until": 8, "plan_pending": pending})

        def step(self, dq, grip):
            self.step_no += 1
            return self.step_no < 25

    expert = Expert.__new__(Expert)
    expert.w = World()
    expert.kin = SimpleNamespace(fk=lambda _: (np.zeros(3), np.eye(3)))
    expert.freeze, expert.free_g = False, OPEN
    def pick_and_place(goal, _):
        calls.append((expert.w.step_no, goal))
        if retry_fails:
            return goal == bolt
        return first_nut_succeeds or len(calls) > 1

    expert.pick_and_place = pick_and_place
    expert.run()
    if retry_fails:
        assert calls == [(8, nut), (23, nut), (23, bolt)]
        return
    assert calls[:2] == [(8, nut), (23, bolt)]
    assert calls[2:] == ([] if first_nut_succeeds else [(23, nut)])


@pytest.mark.parametrize("requires_relay", [False, True])
def test_only_preparatory_scoped_bolt_grasp_waits_for_confirmation(requires_relay):
    scene = SimpleNamespace(step=0, extra={"scope_confirm_until": 3}, goals=["target"])
    expert = Expert.__new__(Expert)
    expert.freeze = False
    expert.for_hole = True
    expert.pending_goals = list(scene.goals)
    expert.needs_relay = lambda _: requires_relay

    def step(dq, grip):
        np.testing.assert_array_equal(dq, np.zeros(NJ))
        assert grip == OPEN
        scene.step += 1
        return True

    expert.w = SimpleNamespace(scene=scene, gripper=OPEN, step=step)
    expert.confirm_bolt_relay("target")
    assert scene.step == (3 if requires_relay else 0)


def test_nut_release_slides_across_pad_away_from_pocket_before_lift():
    expert = Expert.__new__(Expert)
    pinch = np.array([.6, -.2, .11])
    R = axis_rot(np.array([1., 0., 0.]), np.radians(65))
    expert.w = SimpleNamespace(q=np.zeros(NJ))
    expert.kin = SimpleNamespace(fk=lambda _: (pinch, R))
    expert.cmd = np.array([.6, -.2, .038])
    moves = []
    expert._go = lambda *args, **kwargs: moves.append((args, kwargs))
    expert.clear_nut_pad(R, (.7, -.1))
    ((target, orientation, grip), kwargs), = moves
    np.testing.assert_allclose(target, [.515, -.2, .11])
    np.testing.assert_array_equal(orientation, R)
    assert grip == OPEN and kwargs["hold"] > 0


@pytest.mark.parametrize("return_to_view", [False, True])
def test_released_nut_requires_a_fresh_settled_pose(return_to_view):
    part = SimpleNamespace(pos=np.array([.6, -.2, .15]),
                           spec=SimpleNamespace(thickness=.026, across_flats=.046))
    scene = SimpleNamespace(parts={"nut": part}, extra={"observed": ["nut"]})
    expert = Expert.__new__(Expert)
    expert.w = SimpleNamespace(scene=scene)
    expert.freeze = False
    expert.cmd, expert.R = np.zeros(3), np.eye(3)
    pauses = []

    def go(target, R, grip, hold):
        assert grip == OPEN
        assert target is expert.cmd and R is expert.R
        pauses.append(hold)
        if len(pauses) == 1:
            part.pos = np.array([.8, -.2, .013])
            scene.extra["observed"] = []
        elif return_to_view:
            scene.extra["observed"] = ["nut"]

    expert._go = go
    assert expert.find_released_nut("nut") is return_to_view
    assert pauses == [4] * (2 if return_to_view else 4)
