from types import SimpleNamespace

import numpy as np
import pytest

from policy.controller import OPEN, EpisodeOver, Expert, NJ, PlanChanged, Stuck, axis_rot


def test_move_stops_when_joint_target_cannot_converge():
    actions = []

    def step(dq, grip):
        actions.append((dq, grip))
        return True

    expert = Expert.__new__(Expert)
    expert.w = SimpleNamespace(target=np.zeros(NJ), step=step)
    expert.kin = SimpleNamespace(ik=lambda q, pos, R: np.ones(NJ))
    expert.cmd, expert.R = np.zeros(3), np.eye(3)
    expert.held = None
    with pytest.raises(Stuck):
        expert.move(expert.cmd, expert.R, 0.)
    assert 0 < len(actions) < 300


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
