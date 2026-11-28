"""Policy-side guard against the engine's protective stop (contestants/SAFETY.md, pack a4979fc).

The judge ends a repetition, unsuccessful, on the first 50 ms step where the flange (tool0) moves faster
than 0.6 m/s, a UR joint origin leaves the safety box, or J1/J3 leave their ranges. ``SafetyGuard.filter``
takes one step of the commanded target T -> T_new (what the engine will add) and scales it down, direction
kept, so that:

- speed: the flange moves at most ``speed`` (default 0.45 m/s) * 50 ms on the commanded target;
- lead: steps that pull the target further ahead of the (predicted) measured arm shrink once the flange
  lead passes ``LEAD_SOFT`` and stop at ``LEAD_HARD`` (a snagged arm that frees itself would otherwise
  close the gap in a jolt over 0.6 m/s);
- joint ranges: J1 and J3 of the next target are clipped (per joint) ``JOINT_MARGIN`` inside their ranges;
- box: the next target keeps every joint origin ``BOX_MARGIN`` inside the box (largest safe fraction of the
  step, by bisection). A target already outside a limit may only move back in.

Constants and the per-joint J1/J3 clip follow the team's scripted controller (policy/controller.py,
`Kinematics.safe_step`, on branch safety-speed-limit): 0.45 m/s, 15 mm box margin, 0.5 deg joint margin
(far, low reaches need J3 near -30 deg). The target-lead rule and this numpy FK are ours.

Pure numpy: the UR12e forward kinematics below is the engine model's body chain (rc_engine, MuJoCo 4.0.1),
checked against it in tests/test_safety.py. Positions are base-frame (base_link origin, world axes), as the
engine's SafetyBox measures them.
"""
from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np

DT = 0.05  # s per control step
HOME_J1 = -2.932028
STOP_SPEED = 0.6  # m/s, the engine's limit
SPEED = 0.45  # m/s, our cap (servo transients add ~15%)
LEAD_SOFT, LEAD_HARD = 0.035, 0.05  # m, flange distance commanded target -> measured arm
LAG_ALPHA = 0.47  # per-step first-order model of the servo (steady lag ~25 mm at 0.45 m/s)
BOX_MARGIN = 0.015  # m
JOINT_MARGIN = math.radians(0.5)  # the commanded target never overshoots
# name -> (axis, bound, +1 lower bound / -1 upper bound), base frame; no top plane.
PLANES = {"bottom": (2, -0.20, 1), "left": (1, 0.45, -1), "right": (1, -0.60, 1),
          "back": (0, -0.50, 1), "front": (0, 0.95, -1)}
J1_RANGE = (HOME_J1 - math.radians(90.0), HOME_J1 + math.radians(90.0))
J3_RANGE = (math.radians(-160.0), math.radians(-30.0))
BODIES = ("shoulder_link", "upper_arm_link", "forearm_link", "wrist_1_link", "wrist_2_link", "wrist_3_link",
          "tool0")

_S = math.sqrt(0.5)
# (body, position in parent, quaternion wxyz in parent, joint index or None); joints rotate about local z.
_CHAIN = (
    ("base_link_inertia", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), None),
    ("shoulder_link", (0.0, 0.0, 0.1807), (1.0, 0.0, 0.0, 0.0), 0),
    ("upper_arm_link", (0.0, 0.0, 0.0), (_S, _S, 0.0, 0.0), 1),
    ("forearm_link", (-0.6127, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), 2),
    ("wrist_1_link", (-0.57155, 0.0, 0.17415), (1.0, 0.0, 0.0, 0.0), 3),
    ("wrist_2_link", (0.0, -0.11985, -2.45816e-11), (_S, _S, 0.0, 0.0), 4),
    ("wrist_3_link", (0.0, 0.11655, -2.39048e-11), (_S, -_S, 0.0, 0.0), 5),
)  # flange and tool0 sit at the wrist_3 origin (zero offsets)


def _quat_mat(w: float, x: float, y: float, z: float) -> np.ndarray:
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


_LINKS = tuple((name, np.array(pos), _quat_mat(*quat), j) for name, pos, quat, j in _CHAIN)


def joint_origins(q) -> np.ndarray:
    """(7, 3) base-frame positions of BODIES at arm joints q (6,)."""
    q = np.asarray(q, dtype=np.float64)
    p, R = np.zeros(3), np.eye(3)
    out = []
    for name, pos, rot, j in _LINKS:
        p = p + R @ pos
        R = R @ rot
        if j is not None:
            c, s = math.cos(q[j]), math.sin(q[j])
            R = R @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        if name != "base_link_inertia":
            out.append(p)
    out.append(p)  # tool0 = wrist_3 origin
    return np.array(out)


def flange(q) -> np.ndarray:
    return joint_origins(q)[-1]


def box_slack(points: np.ndarray) -> float:
    """Smallest distance (m) of the points inside the box minus BOX_MARGIN; negative when too close/outside."""
    return min(float((sign * (points[:, axis] - bound)).min()) for axis, bound, sign in PLANES.values()) - BOX_MARGIN


def joint_slack(q) -> float:
    """Smallest distance (rad) of J1/J3 inside their ranges minus JOINT_MARGIN."""
    return min(q[0] - J1_RANGE[0], J1_RANGE[1] - q[0], q[2] - J3_RANGE[0], J3_RANGE[1] - q[2]) - JOINT_MARGIN


class SafetyGuard:
    """Per-episode step filter; counts how often each rule scaled a step (``stats``)."""

    def __init__(self, speed: float = SPEED, log=print):
        self.speed = float(speed)
        self.log = log
        self.stats = {"steps": 0, "speed": 0, "lead": 0, "box": 0, "joint": 0}

    @staticmethod
    def _clip_joints(T: np.ndarray, T_new: np.ndarray) -> np.ndarray:
        """J1/J3 of T_new inside their ranges less JOINT_MARGIN, never further out than T already is."""
        out = T_new.copy()
        for j, (lo, hi) in ((0, J1_RANGE), (2, J3_RANGE)):
            lo, hi = lo + JOINT_MARGIN, hi - JOINT_MARGIN
            out[j] = min(max(out[j], min(lo, T[j])), max(hi, T[j]))
        return out

    def filter(self, T: np.ndarray, T_new: np.ndarray, measured: Optional[np.ndarray] = None) -> np.ndarray:
        """The commanded target after this step: T + s * (T_new - T), s in [0, 1]."""
        T = np.asarray(T, dtype=np.float64)
        T_new = np.asarray(T_new, dtype=np.float64)
        self.stats["steps"] += 1
        clipped = self._clip_joints(T, T_new)
        self.stats["joint"] += bool(np.any(clipped != T_new))
        d = clipped - T
        if not np.any(d):
            return T.copy()
        p0 = flange(T)
        lim = self.speed * DT
        scaled = False
        for _ in range(4):  # speed on the commanded target (FK is nonlinear in the step)
            dist = float(np.linalg.norm(flange(T + d) - p0))
            if dist <= lim:
                break
            d = d * (0.98 * lim / dist)
            scaled = True
        self.stats["speed"] += scaled
        if measured is not None:
            m = flange(measured)
            lead_now = float(np.linalg.norm(p0 - m))
            lead_next = float(np.linalg.norm(flange(T + d) - m))
            if lead_next > lead_now and lead_next > LEAD_SOFT:
                d = d * max(0.0, (LEAD_HARD - lead_next) / (LEAD_HARD - LEAD_SOFT))
                self.stats["lead"] += 1
        floor = min(0.0, box_slack(joint_origins(T)))  # outside already: may only move back in
        if box_slack(joint_origins(T + d)) < floor:
            self.stats["box"] += 1
            lo, hi = 0.0, 1.0
            for _ in range(12):
                mid = 0.5 * (lo + hi)
                if box_slack(joint_origins(T + mid * d)) >= floor:
                    lo = mid
                else:
                    hi = mid
            d = d * lo
        return T + d


def predict_measured(m: np.ndarray, T_next: np.ndarray) -> np.ndarray:
    """The measured joints one step later, the servo chasing T_next (first-order model)."""
    return m + LAG_ALPHA * (np.asarray(T_next) - m)


def summary(stats: Dict[str, int]) -> str:
    return ", ".join(f"{k} {v}" for k, v in stats.items())
