from types import SimpleNamespace

import numpy as np
import pytest

from policy.controller import EpisodeOver, Expert, NJ, Stuck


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
