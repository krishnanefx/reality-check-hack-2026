from unittest.mock import Mock

import numpy as np
import pytest

from policy.controller import CLOSED, DEFAULT_PARAMS, OPEN, Expert
from policy.scene import Goal, PartSpec, PartState, SceneState, Seat


@pytest.fixture
def washer_controller():
    expert = Expert.__new__(Expert)
    expert.params = DEFAULT_PARAMS
    expert.name, expert.free_g = "washer", CLOSED
    expert.held, expert.freeze = None, False
    expert.R = np.eye(3)
    washer = PartState("washer", PartSpec("washer_m33", "washer", thickness=0.005,
                                         hole=0.034, outer_diameter=0.06),
                       np.array([0.5, 0.0, 0.1175]), np.eye(3))
    seat = Seat("bore_m30", "hole_vertical", (0.5, 0.0), 0, 0.115)
    scene = SceneState({"washer": washer}, {seat.seat_id: seat}, [])
    expert.w = Mock(scene=scene)
    return expert, washer, seat


def test_withdrawal_starts_with_short_vertical_steps(washer_controller):
    expert, _, seat = washer_controller
    expert.cmd = np.zeros(3)
    moves = []

    def move(target, rotation, grip, hold=0):
        expert.cmd = np.array(target)
        moves.append((expert.cmd.copy(), grip, hold))

    expert._go = move
    expert.drop_washer_over(seat.xy, 0.118, 0.002, "washer", OPEN, np.eye(3))
    release = next(i for i, (_, grip, _) in enumerate(moves) if grip == CLOSED)
    heights = [pos[2] for pos, _, _ in moves[release:]]
    assert all(grip == CLOSED and np.allclose(pos[:2], seat.xy) for pos, grip, _ in moves[release:])
    upward = np.diff(heights)
    assert upward[-1] == pytest.approx(0.095)
    assert np.all(upward[:-1] <= 0.0071)
    assert sum(upward[:-1]) == pytest.approx(0.025)
    assert moves[release][2] == 8
    assert all(hold == 0 for pos, _, hold in moves[release:] if pos[2] > heights[0])


@pytest.mark.parametrize("recovers", [False, True])
def test_off_centre_washer_is_replaced_and_checked_again(washer_controller, recovers):
    expert, washer, seat = washer_controller
    goal = Goal("washer", seat.seat_id)
    expert.settle_washer = Mock()
    expert.regrasp_washer = Mock(return_value=True)
    washer.pos[0] += 0.006

    def drop(*args):
        if recovers and expert.drop_washer_over.call_count == 2:
            washer.pos[0] = 0.5

    expert.drop_washer_over = Mock(side_effect=drop)
    assert expert.place_washer(goal, OPEN, seat) is recovers
    assert expert.drop_washer_over.call_count == 2
    expert.regrasp_washer.assert_called_once()


def test_off_centre_washer_on_post_does_not_regrasp_through_shank(washer_controller):
    expert, washer, _ = washer_controller
    bolt = PartState("post", PartSpec("bolt_m30x100", "bolt", across_flats=0.046,
                                    diameter=0.03, length=0.1, head_height=0.02),
                     np.array([0.5, 0, 0.06]), np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]]))
    expert.sc.parts["post"] = bolt
    expert._standing_base_start_xy = {"post": bolt.pos[:2].copy()}
    goal = Goal("washer", on="post")
    expert.drop_washer_over = Mock()
    expert.settle_washer = Mock()
    expert._go = Mock()
    washer.pos = expert.sc.seated_pose(goal) + [0.004, 0, 0]
    assert not expert.place_washer(goal, OPEN)
    assert expert.drop_washer_over.call_count == 1
    expert._go.assert_not_called()


@pytest.mark.parametrize("invalid", [None, "drift", "contact"])
def test_next_goal_requires_valid_standing_post(washer_controller, invalid):
    expert, washer, _ = washer_controller
    bolt = PartState("post", PartSpec("bolt_m30x100", "bolt", across_flats=0.046,
                                    diameter=0.03, length=0.1, head_height=0.02),
                     np.array([0.5, 0, 0.06]), np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]]))
    scene = expert.sc
    scene.parts["post"] = bolt
    stack, next_goal = Goal("washer", on="post"), Goal("nut", "tray")
    scene.goals = [stack, next_goal]
    expert.kin = Mock()
    expert.kin.fk.return_value = np.zeros(3), np.eye(3)
    expert.w.step.return_value = False
    expert.settle_washer = Mock()
    expert.regrasp_washer = Mock()

    def drop(*args):
        if invalid == "drift":
            bolt.pos[0] += 0.04
        elif invalid == "contact":
            scene.extra["robot_contacts"] = ["post"]
        washer.pos = scene.seated_pose(stack)

    expert.drop_washer_over = Mock(side_effect=drop)
    expert.pick_and_place = Mock(side_effect=lambda goal, _: (
        expert.place_washer(goal, OPEN) if goal == stack else True))

    expert.run()

    expert.drop_washer_over.assert_called_once()
    expert.regrasp_washer.assert_not_called()
    assert [call.args[0] for call in expert.pick_and_place.call_args_list] == (
        [stack, next_goal] if invalid is None else [stack])
