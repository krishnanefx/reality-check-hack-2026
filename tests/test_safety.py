import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rcpolicy import safety  # noqa: E402
from rcpolicy.convert import HOME_Q, apply_step, convert_chunk  # noqa: E402
from rcpolicy.safety import (BODIES, DT, J3_RANGE, JOINT_MARGIN, LEAD_HARD, SafetyGuard, box_slack,  # noqa: E402
                             flange, joint_origins, joint_slack)

LIM = safety.SPEED * DT + 1e-9


def chunk_from(joints, grip=1.0):
    joints = np.asarray(joints, dtype=float)
    return np.concatenate([joints, np.full((len(joints), 1), grip)], axis=1)


def test_home_is_inside_with_margin():
    pts = joint_origins(HOME_Q)
    assert pts.shape == (len(BODIES), 3)
    assert box_slack(pts) > 0 and joint_slack(HOME_Q) > 0
    np.testing.assert_allclose(pts[-1], pts[-2])  # tool0 sits at the wrist_3 origin


def test_small_slow_step_is_unchanged():
    g = SafetyGuard()
    T = np.array(HOME_Q)
    T_new = T + np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.01])  # wrist 3 only: the flange barely moves
    np.testing.assert_allclose(g.filter(T, T_new, T), T_new)
    assert g.stats["speed"] == g.stats["box"] == g.stats["joint"] == g.stats["lead"] == 0


def test_speed_cap_keeps_direction():
    g = SafetyGuard()
    T = np.array(HOME_Q)
    d = np.array([0.05, -0.05, 0.05, 0.0, 0.0, 0.0])
    out = g.filter(T, T + d, T)
    step = out - T
    assert np.linalg.norm(flange(out) - flange(T)) <= LIM
    assert np.linalg.norm(flange(T + d) - flange(T)) > LIM  # the raw step was too fast
    cos = step @ d / (np.linalg.norm(step) * np.linalg.norm(d))
    assert cos > 1 - 1e-9 and g.stats["speed"] == 1


def _walk_to_left_plane():
    """Joints whose next J1 step would take a joint origin past the left plane's margin."""
    q = np.array(HOME_Q)
    while box_slack(joint_origins(q + [0.01, 0, 0, 0, 0, 0])) > 0:
        q = q + [0.01, 0, 0, 0, 0, 0]
    return q


def test_box_step_is_cut_at_the_margin():
    q = _walk_to_left_plane()
    g = SafetyGuard(speed=10.0)  # isolate the box rule
    out = g.filter(q, q + [0.05, 0, 0, 0, 0, 0], q)
    assert box_slack(joint_origins(out)) >= 0
    assert out[0] > q[0] - 1e-12 and g.stats["box"] == 1
    # The step back inside is never cut.
    back = q - [0.05, 0, 0, 0, 0, 0]
    np.testing.assert_allclose(SafetyGuard(speed=10.0).filter(q, back, q), back)


def test_outside_target_may_only_move_back_in():
    q = _walk_to_left_plane() + [0.08, 0, 0, 0, 0, 0]
    base = box_slack(joint_origins(q))
    assert base < 0
    g = SafetyGuard(speed=10.0)
    out = g.filter(q, q + [0.05, 0, 0, 0, 0, 0], q)
    assert box_slack(joint_origins(out)) >= base - 1e-12


def test_j3_range():
    q = np.array(HOME_Q)
    q[2] = J3_RANGE[1] - JOINT_MARGIN - 0.01
    g = SafetyGuard(speed=10.0)
    out = g.filter(q, q + [0, 0, 0.05, 0, 0, 0], q)
    assert out[2] <= J3_RANGE[1] - JOINT_MARGIN + 1e-9 and g.stats["joint"] == 1
    assert out[1] == q[1] and out[3:].tolist() == q[3:].tolist()  # the clip touches J3 only
    # Already past the margin: may stay or move back, never further out.
    q[2] = J3_RANGE[1] - JOINT_MARGIN / 2
    out = SafetyGuard(speed=10.0).filter(q, q + [0, 0, 0.02, 0, 0, 0], q)
    assert out[2] == q[2]


def test_lead_rule_stops_a_snagged_arm():
    T = np.array(HOME_Q)
    measured = T.copy()
    T = T + [0.0, 0.0, 0.08, 0.0, 0.0, 0.0]  # the target already far ahead of the arm (elbow)
    assert np.linalg.norm(flange(T) - flange(measured)) > LEAD_HARD
    g = SafetyGuard()
    out = g.filter(T, T + [0.0, 0.0, 0.01, 0.0, 0.0, 0.0], measured)
    np.testing.assert_allclose(out, T)
    assert g.stats["lead"] == 1


def test_convert_chunk_with_guard_stays_safe_and_exact():
    rng = np.random.default_rng(0)
    for _ in range(20):
        g = SafetyGuard()
        T = np.array(HOME_Q)
        goal = T + rng.normal(0, 0.8, 6)
        pred = chunk_from(np.linspace(T, goal, 16))
        actions, targets = convert_chunk(pred, T, T, mode="target", n=16, guard=g)
        prev = T
        for a, Tk in zip(actions, targets):
            np.testing.assert_allclose(apply_step(prev, np.array(a["values"])), Tk, atol=1e-12)
            assert np.linalg.norm(flange(Tk) - flange(prev)) <= LIM
            assert box_slack(joint_origins(Tk)) >= min(0.0, box_slack(joint_origins(prev))) - 1e-12
            assert joint_slack(Tk) >= min(0.0, joint_slack(prev)) - 1e-12
            prev = Tk


def test_guard_off_matches_plain_conversion():
    T = np.array(HOME_Q)
    pred = chunk_from(np.linspace(T, T + 0.3, 16))
    a0, t0 = convert_chunk(pred, T, T, mode="target", n=16)
    a1, t1 = convert_chunk(pred, T, T, mode="target", n=16, guard=None)
    assert a0 == a1


def _engine_model():
    mujoco = pytest.importorskip("mujoco")
    engine = Path(os.environ.get("RC_PACK_ENGINE",
                                 ROOT / "reality-check-contestant-pack/reality-check-practice/engine"))
    if not (engine / "rc_engine").is_dir():
        pytest.skip("no rc_engine (set RC_PACK_ENGINE)")
    sys.path.insert(0, str(engine))
    try:
        from rc_engine.arm_limits import BOX_BODIES, SafetyBox
        from rc_engine.tasks import tabletop as tt
        from expert.planner.variants import task as lookup
    except ImportError as exc:
        pytest.skip(f"rc_engine not importable: {exc}")
    env = tt.TabletopEnv(lookup("bolt_to_tray"))
    return mujoco, env.model, SafetyBox(env.model), BOX_BODIES


def test_fk_matches_engine():
    mujoco, model, box, box_bodies = _engine_model()
    assert tuple(box_bodies) == BODIES
    data = mujoco.MjData(model)
    rng = np.random.default_rng(1)
    worst = 0.0
    for _ in range(300):
        q = rng.uniform(-math.pi, math.pi, 6)
        data.qpos[:6] = q
        mujoco.mj_kinematics(model, data)
        worst = max(worst, float(np.linalg.norm(joint_origins(q) - box.points(data), axis=1).max()))
    assert worst < 1e-6
