"""The scripted pick-and-place controller, independent of where the scene comes from.

It drives a `World`:
    world.model, world.tip   MuJoCo model of the arm + gripper (arm-only is enough) and the gripperframe site id
    world.target             commanded joint target (6,), which the engine integrates from our deltas
    world.q                  measured joint positions (6,)
    world.gripper            measured gripper opening, 0 closed .. 1 open
    world.scene              SceneState for the current step (true state, or perceived)
    world.look()             optional refresh of camera observations after a motion phase
    world.step(dq, grip)     send one action; False when the episode is over

The planning is the expert from expert/scripted.py (see expert/README.md for how each grasp works). Needs
only numpy and mujoco, both in the judged image.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import product

import mujoco
import numpy as np

from .fixture_geom import BLOCK, SPEC
from .scene import SceneState

NJ = 6
HOME_Q = np.array((-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307))
POSTURE_GAIN = 0.1           # pull toward the home posture, in the IK's null space
STEP_CLAMP = 0.05            # rad per 50 ms step, the engine's clamp
# The real arm's safety configuration, enforced as a protective stop by the engine (contestants/SAFETY.md):
# the flange (tool0) at most 0.6 m/s, J1 within HOME +-90 deg, J3 within [-160, -30] deg. We keep margins:
# the engine's servo lags the commanded target, so the measured flange speed can briefly exceed ours.
FLANGE_SPEED_LIMIT = 0.38    # m/s, commanded flange speed (stop at 0.6 measured)
JOINT_TRACKING_MARGIN = 0.05 # rad, derate motion that drives farther ahead of measured joints
CONTROL_DT = 0.05            # s per control step
JOINT_MARGIN = math.radians(0.5)  # the joint target never overshoots; far, low reaches need J3 near -30 deg
# Safety box on every UR joint origin, base frame (SAFETY.md): (axis, bound, +1 lower / -1 upper), shrunk by BOX_MARGIN.
SAFETY_PLANES = ((2, -0.20, 1), (1, 0.45, -1), (1, -0.60, 1), (0, -0.50, 1), (0, 0.95, -1))
BOX_BODIES = ("shoulder_link", "upper_arm_link", "forearm_link", "wrist_1_link", "wrist_2_link", "wrist_3_link", "tool0")
BOX_MARGIN = 0.015
UNREACHED_TOL = 0.015  # m between the commanded and the reachable pinch point before a move counts as stuck
PINCH = 0.082                # pinch point below the gripperframe site, along its z (measured from the pads)
LEAN_DEPTHS = (0.075, 0.03, 0.06, 0.09)  # grasp depth down a leaning bolt's shank, one per attempt
PAD_FLOOR = 0.037            # lowest useful pinch height: the pad bottoms touch the table
ROT_RATE_HELD = 0.03         # rad per step when turning a part in the hand (faster flings it out)
RELEASE_ABOVE = 0.006        # let go of a bolt with its bearing face this far above its seated height
import os
USE_FRAME = os.environ.get("RC_FRAME", "1") == "1"
FRAME_BONUS = float(os.environ.get("RC_FRAME_BONUS", "1.0"))
USE_TOPPLE = os.environ.get("RC_TOPPLE", "1") == "1"
TOPPLE_PAD = float(os.environ.get("RC_TOPPLE_PAD", "0.026"))
TOPPLE_MIN_DIST = float(os.environ.get("RC_TOPPLE_MIN", "0.25"))
NUT_PINCH_Z = float(os.environ.get("RC_NUT_Z", "0.03"))
WASHER_PINCH_Z = float(os.environ.get("RC_WASHER_Z", "0.04"))
TRANSIT_Z = 0.30            # pinch height for travelling over the fixture and the bolts standing in it
FIXTURE_CLEARANCE = 0.004
BLOCKED_LAG = 0.035
HOLD_FLANGE_LEAD = 0.03
MOVE_PROGRESS_RAD = 0.001
MOVE_STALL_STEPS = 60
ON_BASE_DRIFT = 0.03
VMAX = 0.012                 # m per step of the commanded pinch point (0.24 m/s)
OPEN, CLOSED = 1.0, 0.0
ARM_BODIES = ("forearm_link", "wrist_1_link", "wrist_2_link", "wrist_3_link")


@dataclass(frozen=True)
class ControllerParams:
    leaning_depths: tuple[float, ...] = LEAN_DEPTHS
    vertical_depth: float = 0.030
    tray_shank_fraction: float = 0.35
    washer_grasp_z: float = WASHER_PINCH_Z
    pad_floor: float = PAD_FLOOR
    lift_z: float = 0.22
    bolt_release_above: float = RELEASE_ABOVE
    translation_per_step: float = VMAX
    held_rotation_per_step: float = ROT_RATE_HELD


DEFAULT_PARAMS = ControllerParams()


def rot_down(yaw: float) -> np.ndarray:
    """Site frame with z pointing down and the finger-opening axis (site y) at `yaw` in the table plane."""
    y = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    z = np.array([0.0, 0.0, -1.0])
    return np.column_stack([np.cross(y, z), y, z])


def _frame_from(u_local, a_local, u_world, a_world) -> np.ndarray:
    """Rotation taking local direction u to u_world, with local a (made orthogonal to u) towards a_world."""
    def basis(u, a):
        u = u / np.linalg.norm(u)
        a = a - (a @ u) * u
        a = a / np.linalg.norm(a)
        return np.column_stack([u, a, np.cross(u, a)])
    return basis(u_world, a_world) @ basis(u_local, a_local).T


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def frame(z: np.ndarray, y_hint: np.ndarray) -> np.ndarray:
    """Rotation whose z is `z` and whose y is as close as possible to `y_hint`."""
    z = z / np.linalg.norm(z)
    y = y_hint - z * (y_hint @ z)
    y = y / np.linalg.norm(y)
    return np.column_stack([np.cross(y, z), y, z])


def axis_rot(u: np.ndarray, ang: float) -> np.ndarray:
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def rot_step(R: np.ndarray, R_goal: np.ndarray, max_angle: float) -> tuple[np.ndarray, float]:
    """Rotate R toward R_goal by at most max_angle (radians); returns the new R and the remaining angle."""
    E = R_goal @ R.T
    angle = math.acos(float(np.clip((np.trace(E) - 1) / 2, -1, 1)))
    if angle < 1e-6:
        return R_goal.copy(), 0.0
    t = min(1.0, max_angle / angle)
    w = np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]]) / (2 * math.sin(angle))
    return axis_rot(w, t * angle) @ R, angle - t * angle


def nearest_yaw(yaw: float, ref: float) -> float:
    """The yaw equal to `yaw` modulo pi (the gripper is symmetric) nearest `ref`."""
    return ref + wrap(2 * (yaw - ref)) / 2


class FixtureClearance:
    def __init__(self, seat, tool_boxes: np.ndarray) -> None:
        tray = SPEC["tray"]
        offset = -0.0005 * np.array([sum(tray["inner_x"]), sum(tray["inner_y"])])
        origin = seat.world(offset)
        self.tool_boxes = tool_boxes
        self.lo, self.hi = BLOCK.min(axis=0), BLOCK.max(axis=0)
        c, s = math.cos(seat.yaw), math.sin(seat.yaw)
        self.axes = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
        self.origin = np.array([*origin, 0.])

    def margin(self, pinch: np.ndarray, R: np.ndarray) -> float:
        if not len(self.tool_boxes):
            return math.inf
        boxes = (self.tool_boxes @ R.T + pinch - self.origin) @ self.axes
        gaps = np.maximum(self.lo - boxes.max(axis=1), boxes.min(axis=1) - self.hi)
        return float(np.max(gaps, axis=1).min())

    def grasp(self, pinch: np.ndarray, R: np.ndarray, ascent: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.margin(pinch, R) >= FIXTURE_CLEARANCE:
            return pinch, R
        yaw = math.atan2(R[1, 1], R[0, 1])
        best = (math.inf, pinch, R)
        for shift, turn in product((0., .005, .010, .015), (0, -15, 15, -30, 30, -45, 45, -60, 60, 90)):
            p = pinch + shift * ascent
            rotation = rot_down(nearest_yaw(yaw + math.radians(turn), yaw))
            margin = self.margin(p, rotation)
            cost = shift + .0001 * abs(turn) + 4 * max(0., FIXTURE_CLEARANCE - margin)
            if cost < best[0]:
                best = (cost, p, rotation)
        return best[1:]

    def rotation_height(self, pinch: np.ndarray, start: np.ndarray, end: np.ndarray) -> float:
        height = pinch[2]
        R = start
        for _ in range(23):
            p = np.array([pinch[0], pinch[1], height])
            if self.margin(p, R) < FIXTURE_CLEARANCE:
                height = max(height, self.hi[2] + FIXTURE_CLEARANCE - float((self.tool_boxes @ R.T)[..., 2].min()))
            R, remaining = rot_step(R, end, math.radians(8))
            if remaining == 0.0:
                break
        if self.margin(np.array([*pinch[:2], height]), end) < FIXTURE_CLEARANCE:
            height = max(height, self.hi[2] + FIXTURE_CLEARANCE - float((self.tool_boxes @ end.T)[..., 2].min()))
        return height

    def setdown(self, pinch: np.ndarray, R: np.ndarray) -> np.ndarray:
        if self.margin(pinch, R) >= FIXTURE_CLEARANCE:
            return pinch
        here = (pinch - self.origin) @ self.axes
        moves = np.r_[self.lo[:2] - here[:2], here[:2] - self.hi[:2]]
        best = pinch
        best_margin = self.margin(pinch, R)
        sides = np.array([[-1., 0., 0.], [0., -1., 0.], [1., 0., 0.], [0., 1., 0.]])
        for distance in (.025, .05, .075, .10, .13):
            for i in np.argsort(moves)[::-1]:
                if moves[i] < moves.max() - .06:
                    continue
                p = pinch + distance * (sides[i] @ self.axes.T)
                margin = self.margin(p, R)
                if margin >= FIXTURE_CLEARANCE:
                    return p
                if margin > best_margin:
                    best, best_margin = p, margin
        return best

    def extraction(self, grasp: np.ndarray, lift: np.ndarray) -> np.ndarray:
        local = (grasp - self.origin) @ self.axes
        x_face = self.hi[0]
        if abs(local[0] - x_face) > .065 or abs(local[1]) > self.hi[1] + .02:
            return lift
        return lift + max(.0, x_face + .065 - local[0]) * self.axes[:, 0]


class Kinematics:
    """Damped least-squares IK for the pinch point and orientation, on its own MjData."""

    def __init__(self, model: mujoco.MjModel, tip: int) -> None:
        self.m = model
        self.d = mujoco.MjData(model)
        self.site = tip
        self.body = int(model.site_bodyid[tip])
        self.lo, self.hi = model.jnt_range[:NJ, 0] + 0.01, model.jnt_range[:NJ, 1] - 0.01
        try:
            self.flange = model.body("tool0").id
        except KeyError:  # an arm model without the UR flange body: no speed limiting possible
            self.flange = None
        try:
            self.box_bodies = np.array([model.body(b).id for b in BOX_BODIES])
            self.base_pos = model.body("base_link").pos.copy()
        except KeyError:
            self.box_bodies, self.base_pos = None, None
        # Safety ranges (SAFETY.md), tightened by JOINT_MARGIN: J1 = HOME +-90 deg, J3 = [-160, -30] deg.
        self.safe_lo, self.safe_hi = self.lo.copy(), self.hi.copy()
        self.safe_lo[0] = max(self.safe_lo[0], HOME_Q[0] - math.radians(90.0) + JOINT_MARGIN)
        self.safe_hi[0] = min(self.safe_hi[0], HOME_Q[0] + math.radians(90.0) - JOINT_MARGIN)
        self.safe_lo[2] = max(self.safe_lo[2], math.radians(-160.0) + JOINT_MARGIN)
        self.safe_hi[2] = min(self.safe_hi[2], math.radians(-30.0) - JOINT_MARGIN)
        pinch, R = self.fk(self.m.qpos0[:NJ])
        signs = np.array(list(product((-1., 1.), repeat=3)))
        boxes = []
        for g in range(self.m.ngeom):
            if not (self.m.geom_contype[g] or self.m.geom_conaffinity[g]):
                continue
            body = self.m.body(self.m.geom_bodyid[g]).name
            name = self.m.geom(g).name
            if not (body.startswith("gripper/") or name.startswith("wrist_mount_") or name == "wrist_camera_collision"):
                continue
            centre, half = self.m.geom_aabb[g].reshape(2, 3)
            G = self.d.geom_xmat[g].reshape(3, 3)
            boxes.append((self.d.geom_xpos[g] + (centre + signs * half) @ G.T - pinch) @ R)
        self.tool_boxes = np.array(boxes)

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.d.qpos[:NJ] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)  # mj_jac needs the com-based quantities too
        R = self.d.site_xmat[self.site].reshape(3, 3).copy()
        return self.d.site_xpos[self.site] + R[:, 2] * PINCH, R

    def flange_pos(self, q: np.ndarray) -> np.ndarray:
        self.d.qpos[:NJ] = q
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.xpos[self.flange].copy()

    def box_margin(self, q: np.ndarray) -> float:
        """Smallest distance (m) of the UR joint origins inside the shrunk safety box; negative when outside."""
        if self.box_bodies is None:
            return 1.0
        self.d.qpos[:NJ] = q
        mujoco.mj_kinematics(self.m, self.d)
        pts = self.d.xpos[self.box_bodies] - self.base_pos
        return min(float((sign * (pts[:, a] - bound)).min()) for a, bound, sign in SAFETY_PLANES) - BOX_MARGIN

    def safe_step(self, q_target: np.ndarray, dq: np.ndarray, q_measured: np.ndarray) -> np.ndarray:
        """`dq` clamped to the engine's per-step limit, kept inside the J1/J3 safety ranges, and scaled down so
        the flange moves at most FLANGE_SPEED_LIMIT (the real arm protective-stops at 0.6 m/s)."""
        q_target = np.asarray(q_target, float)
        dq = np.clip(np.asarray(dq, float), -STEP_CLAMP, STEP_CLAMP)
        dq = np.clip(q_target + dq, self.safe_lo, self.safe_hi) - q_target
        if self.flange is None or not np.any(dq):
            return dq
        p0 = self.flange_pos(q_target)
        limit = FLANGE_SPEED_LIMIT * CONTROL_DT
        lag = float(np.max(np.sign(dq) * (q_target - q_measured)))
        if lag > JOINT_TRACKING_MARGIN:
            limit *= (JOINT_TRACKING_MARGIN / lag) ** 2
        for _ in range(3):  # FK is nonlinear: rescale until the predicted flange step is within the limit
            d = float(np.linalg.norm(self.flange_pos(q_target + dq) - p0))
            if d <= limit:
                break
            dq = dq * (limit / d) * 0.98
        m0 = self.box_margin(q_target)
        for _ in range(5):  # never step (further) outside the safety box: shrink the step, finally hold
            m1 = self.box_margin(q_target + dq)
            if m1 >= 0.0 or m1 >= m0:
                return dq
            dq = dq * 0.5
        return np.zeros_like(dq)

    def hold_step(self, q_target: np.ndarray, q_measured: np.ndarray) -> np.ndarray:
        if self.flange is not None:
            lead = float(np.linalg.norm(self.flange_pos(q_target) - self.flange_pos(q_measured)))
            if lead > HOLD_FLANGE_LEAD:
                return self.safe_step(q_target, (q_measured - q_target) * (1. - HOLD_FLANGE_LEAD / lead), q_measured)
        return np.zeros(NJ)

    def ik(self, q0: np.ndarray, p_des: np.ndarray, R_des: np.ndarray, iters: int = 30) -> np.ndarray:
        q = np.array(q0, dtype=float)
        jacp, jacr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        for _ in range(iters):
            p, R = self.fk(q)
            e_p = p_des - p
            e_r = 0.5 * sum(np.cross(R[:, i], R_des[:, i]) for i in range(3))
            if np.linalg.norm(e_p) < 1e-4 and np.linalg.norm(e_r) < 1e-3:
                break
            mujoco.mj_jac(self.m, self.d, jacp, jacr, p, self.body)
            J = np.vstack([jacp[:, :NJ], jacr[:, :NJ]])
            e = np.concatenate([e_p, 0.5 * e_r])
            J_pinv = J.T @ np.linalg.inv(J @ J.T + 1e-4 * np.eye(6))
            dq = J_pinv @ e
            # Secondary task in the null space: stay near the home posture (elbow up, wrist off the table).
            dq += (np.eye(NJ) - J_pinv @ J) @ (POSTURE_GAIN * (HOME_Q - q))
            q = np.clip(q + np.clip(dq, -0.2, 0.2), self.safe_lo, self.safe_hi)
        return q


class EpisodeOver(Exception):
    pass


class Stuck(Exception):
    """A move that never converged (joint limit, contact): give the part up and re-plan the goal."""


class PlanChanged(Exception):
    pass


class Expert:
    """Pick-and-place from Cartesian waypoints for the pinch point, re-planned from the scene when a grasp
    misses."""

    MAX_ATTEMPTS = 5

    def __init__(self, world, freeze_inhand: bool = False, *, params: ControllerParams = DEFAULT_PARAMS) -> None:
        """`freeze_inhand`: after a grasp, the held part's pose is taken from the hand (its pose in the fingers
        at the moment they closed) instead of the live scene, and a grasp counts as held from the measured
        gripper opening. That is all a camera policy can know while the part is in the fingers."""
        self.w = world
        self.freeze = freeze_inhand
        self.params = params
        self.held: str | None = None
        self._rel = None
        self.kin = Kinematics(world.model, world.tip)
        self.arm_bodies = [world.model.body(n).id for n in ARM_BODIES]
        self.verbose = False
        self.free_g = OPEN
        self.name = ""
        self._standing_base_start_xy: dict[str, np.ndarray] = {}
        self._wrist_camera = None
        self.pending_goals: list | None = None
        self.fixture_clearance = None

    @property
    def sc(self) -> SceneState:
        scene = self.w.scene
        if not (self.freeze and self.held and self._rel is not None):
            return scene
        pinch, R = self.kin.fk(self.w.q)
        old = scene.parts[self.held]
        parts = dict(scene.parts)
        parts[self.held] = type(old)(old.name, old.spec, pinch + R @ self._rel[0], R @ self._rel[1])
        return SceneState(parts, scene.seats, scene.goals, scene.step, scene.extra)

    def grab(self, name: str) -> None:
        """The fingers have just closed on `name`: remember where it sits in the hand."""
        self.held = name
        if self.freeze:
            scene = self.w.scene
            pos, Rp = scene.parts[name].pos, scene.parts[name].R
            pinch, R = self.kin.fk(self.w.q)
            self._rel = (R.T @ (pos - pinch), R.T @ Rp)

    def lifted(self, name: str, z0: float, inside: bool = False) -> bool:
        """Did the grasp pick `name` up? Live height normally; in freeze mode the gripper opening (a gripper
        that closed on nothing reads fully closed, or, for the inside grip, fully open)."""
        if self.freeze:
            return self.w.gripper < 0.9 if inside else self.w.gripper > 0.08
        return self.sc.part_pose(name)[0][2] > z0 + 0.04

    # ---------------------------------------------------------------- one episode
    def run(self, verbose: bool = False) -> list[str]:
        """Plan and execute every goal, then hold still. Returns the grasp kinds used."""
        self.verbose = verbose
        self.cmd, self.R = self.kin.fk(np.array(self.w.target))
        kinds: list[str] = []
        completed: list = []
        failed_provisional: list[tuple] = []

        def available_goals(scene):
            plan = tuple(scene.goals)
            return [g for g in scene.goals if g not in completed
                    and (not scene.extra.get("plan_pending") or (g, plan) not in failed_provisional)]

        try:
            while True:
                scene = self.sc
                while scene.step < scene.extra.get("retry_until", 0):
                    if not self.w.step(np.zeros(NJ), self.w.gripper):
                        return kinds
                    scene = self.sc
                goals = available_goals(scene)
                while scene.extra.get("plan_pending") and not goals:
                    for _ in range(5):
                        if not self.w.step(np.zeros(NJ), self.w.gripper):
                            return kinds
                    scene = self.sc
                    goals = available_goals(scene)
                self._standing_base_start_xy = {
                    goal.on: scene.part_pose(goal.on)[0][:2]
                    for goal in goals if not goal.seat and goal.on in scene.parts
                }
                self.pending_goals = list(scene.goals) if scene.extra.get("scope_open") or scene.extra.get("plan_pending") else None
                try:
                    if scene.extra.get("plan_pending"):
                        placed = self.execute_goals(goals[:1], kinds)
                        if placed:
                            completed.extend(placed)
                        else:
                            failed_provisional.append((goals[0], tuple(scene.goals)))
                        continue
                    if failed_provisional and not scene.extra.get("plan_ordered"):
                        self.execute_goals(goals, kinds, retrying=tuple(g for g, _ in failed_provisional))
                    else:
                        self.execute_goals(goals, kinds)
                    break
                except PlanChanged:
                    continue
            while self.w.step(np.zeros(NJ), self.free_g):  # hold still until success or time
                pass
        except EpisodeOver:
            pass
        return kinds

    def execute_goals(self, goals: list, kinds: list[str], *, retrying: tuple = ()) -> list:
        completed = []
        for goal in goals:
            self.name = goal.part
            try:
                done = self.execute_goal(goal, kinds)
            finally:
                finish = getattr(self.w, "finish_goal", None)
                if finish is not None:
                    finish()
            if done:
                completed.append(goal)
            elif goal not in retrying:
                break
        return completed

    def execute_goal(self, goal, kinds: list[str]) -> bool:
        for _ in range(2):
            try:
                return self.pick_and_place(goal, kinds)
            except Stuck:
                kinds.append("stuck")
                self.held = None
                self.free_g = OPEN
                try:  # let go of whatever we hold, back off upward, and plan the goal again
                    self.cmd, self.R = self.kin.fk(self.w.target)
                    self._go(self.cmd, self.R, OPEN, hold=8)
                    self._go(np.array([self.cmd[0], self.cmd[1], max(self.cmd[2], 0.30)]), self.R, OPEN)
                except Stuck:
                    pass
        return False

    def commit_plan(self) -> None:
        if self.pending_goals is not None:
            self.w.commit_plan(self.name)
            self.pending_goals = None

    # ---------------------------------------------------------------- planning
    def grasp_for(self, name: str, ref_yaw: float, attempt: int = 0) -> tuple[np.ndarray, np.ndarray, str]:
        """World pinch point, gripper rotation and grasp kind to pick up part `name`."""
        part = self.sc.spec(name)
        if part.shape == "bolt":
            pts = self.sc.bolt_points(name)
            axis = pts["axis"]  # toward the head
            if abs(axis[2]) > 0.7:  # standing on its head, or leaning: grasp the shank near the top end
                top = pts["tip"] if pts["tip"][2] > pts["head"][2] else pts["head"]
                down = pts["centre"] - top
                down /= np.linalg.norm(down)
                depth = self.params.leaning_depths[attempt % len(self.params.leaning_depths)] if down[2] >= -0.95 else self.params.vertical_depth
                depth = min(depth, max(0.012, (top[2] - self.params.pad_floor) / max(-down[2], 0.3)))  # short bolts
                g = top + down * depth
                if down[2] < -0.95:
                    return g, rot_down(ref_yaw), "vertical"
                if (attempt % 2 == 1) != (down[2] > -0.94):  # a tilted hand can't get its fingers down beside a low shank: pinch the
                    # shank near its top end with the hand upright, fingers across its horizontal run
                    g = top + down * (0.02 + 0.015 * (attempt // 2))
                    g[2] = max(g[2], self.params.pad_floor + 0.005)
                    h = axis[:2] / max(np.linalg.norm(axis[:2]), 1e-6)
                    return g, rot_down(nearest_yaw(math.atan2(h[1], h[0]) + math.pi / 2, ref_yaw)), "leaning_v"
                # leaning: approach along the shank, fingers across it, horizontal
                y = np.cross(down, [0.0, 0.0, 1.0])
                return g, frame(down, y), "leaning"
            if self.for_hole:
                # hold the head, so the shank sticks out to go into the hole once the wrist turns it upright
                g = pts["head"].copy()
            else:
                g = pts["under_head"] + self.params.tray_shank_fraction * (pts["tip"] - pts["under_head"])
            g[2] = max(g[2], self.params.pad_floor)  # pads reach the table here; lower only jams the fingers
            yaw = nearest_yaw(math.atan2(axis[1], axis[0]) + math.pi / 2, ref_yaw)
            return g, rot_down(yaw), "lying"
        pos, R = self.sc.part_pose(name)
        if part.shape == "washer":
            # Too thin to pinch from above: the finger housings reach the table first. Inside grip:
            # lower the closed fingers into the hole, then open them against its inner rim.
            return np.array([pos[0], pos[1], self.params.washer_grasp_z]), rot_down(ref_yaw), "inside"
        # A nut: pinch across two flats. Any of its three flat pairs works, so take the one whose arm posture
        # stays furthest inside the safety box (near the front or side planes one yaw can put the wrist outside).
        g = np.array([pos[0], pos[1], max(pos[2], NUT_PINCH_Z)])
        base = math.atan2(R[1, 0], R[0, 0])
        yaws = [nearest_yaw(base + k * math.pi / 3, ref_yaw) for k in range(3)]
        return g, rot_down(self.safest_yaw(g, yaws)), "flat"

    def safest_yaw(self, g: np.ndarray, yaws: list[float]) -> float:
        """Of the candidate top-down grasp yaws at pinch point `g`, the reachable one with the largest safety-box
        margin (ties broken by the order given, so the first, nearest yaw wins when all are safe)."""
        best, best_key = yaws[0], None
        for i, yaw in enumerate(yaws):
            Rg = rot_down(yaw)
            q = self.kin.ik(self.w.target, g + np.array([0.0, 0.0, 0.10]), Rg, iters=60)  # the approach pose
            p, _ = self.kin.fk(q)
            if np.linalg.norm(p - (g + np.array([0.0, 0.0, 0.10]))) > 0.01:
                continue
            q2 = self.kin.ik(q, g, Rg, iters=60)
            margin = min(self.kin.box_margin(q), self.kin.box_margin(q2))
            key = (margin >= 0.0, min(margin, 0.05), -i)  # safe first, then margin up to 5 cm, then order
            if best_key is None or key > best_key:
                best, best_key = yaw, key
        return best

    def needs_relay(self, name: str) -> bool:
        """True when part `name` must first be set down lying flat: a nut standing on a flat (we can only seat a
        nut held flat), or a bolt bound for a hole that leans or stands head-down."""
        part = self.sc.spec(name)
        _, R = self.sc.part_pose(name)
        if part.shape == "nut":
            return abs(R[2, 2]) < 0.5
        if part.shape == "bolt" and self.for_hole:
            return self.sc.bolt_points(name)["axis"][2] < -0.3
        return False

    def confirm_bolt_relay(self, name: str) -> None:
        if self.pending_goals is None or not self.for_hole or not self.needs_relay(name):
            return
        scene = self.sc
        while scene.step < scene.extra.get("scope_confirm_until", 0):
            if not self.w.step(np.zeros(NJ), self.w.gripper):
                raise EpisodeOver
            scene = self.sc
            if scene.goals != self.pending_goals:
                raise PlanChanged

    def find_released_nut(self, name: str) -> bool:
        """Wait for a fresh table-height pose before attempting another grasp."""
        for sample in range(5):
            scene = self.sc
            part = scene.parts[name]
            if (name in scene.extra.get("observed", scene.parts)
                    and part.pos[2] <= 0.5 * part.spec.thickness + part.spec.across_flats):
                return True
            if sample < 4:
                self._go(self.cmd, self.R, OPEN, hold=4)
        return False

    def clear_nut_pad(self, R: np.ndarray, pocket_xy: tuple[float, float]) -> None:
        """Slide across the open pad at measured height before lifting it."""
        pinch, _ = self.kin.fk(self.w.q)
        side = R[:2, 0].copy()
        if side @ (pinch[:2] - pocket_xy) < 0:
            side = -side
        side *= 0.085 / np.linalg.norm(side)
        self._go(pinch + [side[0], side[1], 0.], R, OPEN, hold=14)

    def relay(self, name: str, ref_yaw: float, attempt: int,
              *, pocket_xy: tuple[float, float] | None = None) -> bool:
        """Pick the part up as it stands, turn it a quarter (or most of one) in the air, and set it down lying
        flat beside where it was."""
        self.free_g = OPEN
        part = self.sc.spec(name)
        pos, Rp = self.sc.part_pose(name)
        if part.shape == "nut":
            yaw = nearest_yaw(math.atan2(Rp[1, 2], Rp[0, 2]), ref_yaw)  # pads on its two faces
            g, R_g = np.array([pos[0], pos[1], max(pos[2] + 0.008, self.params.pad_floor)]), rot_down(yaw)
            turn_axis, turn = 0, math.radians(65)  # about the hand's x: the nut's faces turn toward up/down
        else:
            # From straight above (a hand tilted along the shank runs into the fixture it leans on): pads
            # across the shank just below its top end.
            pts = self.sc.bolt_points(name)
            top = pts["tip"] if pts["tip"][2] > pts["head"][2] else pts["head"]
            down = pts["centre"] - top
            down /= np.linalg.norm(down)
            g = top + down * (0.012 + 0.008 * attempt)
            g[2] = max(g[2], self.params.pad_floor)
            side = np.cross(down, [0.0, 0.0, 1.0])
            yaw = math.atan2(side[1], side[0]) if np.linalg.norm(side) > 0.1 else ref_yaw
            R_g = rot_down(nearest_yaw(yaw, ref_yaw))
            if self.fixture_clearance is not None:
                g, R_g = self.fixture_clearance.grasp(g, R_g, -down)
            turn_axis, turn = 1, None  # about the finger axis, by whatever lays the shank flat
        approach = R_g[:, 2]
        self.transit(g, R_g, OPEN)
        self._go(g - approach * 0.10, R_g, OPEN)
        self.commit_plan()
        self._go(g, R_g, OPEN, hold=3, guard=self.fixture_clearance is not None)
        self._go(g, R_g, CLOSED, hold=15)
        self.grab(name)
        z0 = pos[2]
        lift = np.array([g[0], g[1], 0.16])
        if self.fixture_clearance is not None and part.shape == "bolt":
            lift = self.fixture_clearance.extraction(g, lift)
        self._go(lift, R_g, CLOSED)
        if not self.lifted(name, z0):
            self._go(self.cmd, self.R, OPEN, hold=5)
            return True  # missed; the caller plans again
        best = None
        if turn is None:  # a bolt: spin the hand about the vertical first (any hand direction is fine for a
            # bolt that will be laid down), then turn it about the finger axis until the shank is horizontal
            a = self.sc.bolt_points(name)["axis"]
            Rz_list = [axis_rot(np.array([0.0, 0.0, 1.0]), phi) for phi in np.radians(np.arange(-180, 180, 20))]
            for phi, Rz in zip(np.radians(np.arange(-180, 180, 20)), Rz_list):
                R1, a1 = Rz @ R_g, Rz @ a
                u = R1[:, 1]
                for ang in (math.radians(d) for d in range(-120, 121, 10)):
                    if abs((axis_rot(u, ang) @ a1)[2]) > 0.15:
                        continue
                    R2 = axis_rot(u, ang) @ R1
                    q = self.kin.ik(self.w.target, self.cmd, R2, iters=60)
                    p, Rr = self.kin.fk(q)
                    err = float(np.linalg.norm(p - self.cmd)) + 0.2 * float(np.linalg.norm(Rr - R2))
                    clear = min(float(self.kin.d.xpos[b][2]) for b in self.arm_bodies)
                    err += max(0., -self.kin.box_margin(q))
                    # and it must still reach down to set the bolt on the table
                    q2 = self.kin.ik(q, np.array([self.cmd[0], self.cmd[1], 0.05]), R2, iters=60)
                    p2, Rr2 = self.kin.fk(q2)
                    err += float(np.linalg.norm(p2 - [self.cmd[0], self.cmd[1], 0.05])) \
                        + 0.2 * float(np.linalg.norm(Rr2 - R2))
                    clear = min(clear, min(float(self.kin.d.xpos[b][2]) for b in self.arm_bodies))
                    err += max(0., -self.kin.box_margin(q2))
                    score = err - 0.2 * min(clear, 0.2) + 0.02 * abs(ang) + 0.04 * abs(phi)
                    if best is None or score < best[0]:
                        best = (score, R2, R1)
            if best is not None and best[1] is not None:
                if self.fixture_clearance is not None:
                    height = self.fixture_clearance.rotation_height(self.cmd, R_g, best[2])
                    height = self.fixture_clearance.rotation_height(np.array([*self.cmd[:2], height]), best[2], best[1])
                    if height > self.cmd[2] + 1e-5:
                        self._go(np.array([*self.cmd[:2], height]), R_g, CLOSED)
                self._go(self.cmd, best[2], CLOSED, hold=3, rot_rate=self.params.held_rotation_per_step)
        else:
            u = R_g[:, turn_axis]
            for ang in (turn, -turn):  # whichever way keeps the hand reachable
                R2 = axis_rot(u, ang) @ R_g
                q = self.kin.ik(self.w.target, self.cmd, R2, iters=60)
                p, _ = self.kin.fk(q)
                err = float(np.linalg.norm(p - self.cmd))
                if best is None or err < best[0]:
                    best = (err, R2)
            if self.fixture_clearance is not None:
                height = self.fixture_clearance.rotation_height(self.cmd, R_g, best[1])
                if height > self.cmd[2] + 1e-5:
                    self._go(np.array([*self.cmd[:2], height]), R_g, CLOSED)
        self._go(self.cmd, best[1], CLOSED, hold=5, rot_rate=self.params.held_rotation_per_step)
        low = self.lowest_below_pinch(name)
        release = np.array([*self.cmd[:2], low + .012])
        if self.fixture_clearance is not None:
            release = self.fixture_clearance.setdown(release, best[1])
            if not np.array_equal(self.cmd[:2], release[:2]):
                self._go(np.array([*release[:2], self.cmd[2]]), best[1], CLOSED)
        self._go(release, best[1], CLOSED, hold=3, guard=self.fixture_clearance is not None)
        self._go(self.cmd, best[1], OPEN, hold=15)
        if pocket_xy is not None:
            self.clear_nut_pad(best[1], pocket_xy)
        else:
            # The set-down part can lean on one open pad and ride up with it: slide the hand sideways off that pad first
            off = float((self.sc.part_pose(name)[0] - self.kin.fk(self.w.q)[0]) @ self.R[:, 1])
            side = self.R[:, 1] * (0.045 if off > 0 else -0.045)
            self._go(self.cmd + [side[0], side[1], 0.0], best[1], OPEN, hold=3)
        self._go(np.array([self.cmd[0], self.cmd[1], self.params.lift_z]), best[1], OPEN)
        self._go(self.cmd, rot_down(ref_yaw), OPEN, hold=10)
        return True

    def fixture_dist(self, name: str) -> float:
        """Horizontal distance from part `name` to the nearest seat."""
        pos = self.sc.part_pose(name)[0][:2]
        return min(float(np.linalg.norm(pos - np.array(s.xy))) for s in self.sc.seats.values())

    def topple(self, name: str, ref_yaw: float) -> bool:
        """A nut standing on a side flat: push its top over along its axis, away from the fixture, with the
        closed fingers (skill adapted from Yubo Wang's planner, devin/flux-submission 412458f)."""
        part = self.sc.spec(name)
        pos, Rp = self.sc.part_pose(name)
        axis = np.array([Rp[0, 2], Rp[1, 2], 0.0])
        if np.linalg.norm(axis) < 0.2:
            return False
        axis /= np.linalg.norm(axis)
        centre = np.mean([s.xy for s in self.sc.seats.values()], axis=0)
        if axis[:2] @ (pos[:2] - centre) < 0:
            axis = -axis  # fall away from the fixture
        Rg = rot_down(nearest_yaw(math.atan2(axis[1], axis[0]), ref_yaw))
        z = 0.75 * part.across_flats + TOPPLE_PAD
        start = pos - axis * (0.5 * part.thickness + 0.02)
        end = pos + axis * 0.02
        self.free_g = OPEN
        self._go(np.array([self.cmd[0], self.cmd[1], max(self.cmd[2], TRANSIT_Z)]), self.R, CLOSED)
        self._go(np.array([start[0], start[1], max(z + 0.08, 0.2)]), Rg, CLOSED)
        self.commit_plan()
        self._go(np.array([start[0], start[1], z]), Rg, CLOSED, hold=2)
        self._go(np.array([end[0], end[1], z]), Rg, CLOSED, hold=4)
        self._go(np.array([end[0], end[1], z + 0.10]), Rg, OPEN, hold=6)
        return True

    def lowest_below_pinch(self, name: str) -> float:
        """How far the part's lowest point hangs below the pinch point right now."""
        part = self.sc.spec(name)
        pinch, _ = self.kin.fk(self.w.q)
        if part.shape == "bolt":
            pts = self.sc.bolt_points(name)
            low = min(pts["tip"][2], pts["head"][2]) - 0.5 * part.across_flats * 0.5
        else:
            low = self.sc.part_pose(name)[0][2] - 0.5 * part.thickness
        return float(pinch[2] - low)

    # ---------------------------------------------------------------- motion
    def move(self, target: np.ndarray, R_goal: np.ndarray, grip: float, hold: int = 0,
             rot_rate: float = 0.08, *, guard: bool = False) -> bool:
        """Drive the pinch point to `target` and the gripper to `R_goal`; False when the episode ended."""
        w = self.w
        n_iter = 0
        best_residual, no_progress = math.inf, 0
        vmax = self.params.translation_per_step
        if self.held and grip == self.free_g:
            self.held = None  # fingers open (or, for the inside grip, close): the part is free
        while True:
            delta = target - self.cmd
            dist = float(np.linalg.norm(delta))
            self.cmd = target.copy() if dist <= vmax else self.cmd + delta / dist * vmax
            self.R, rest = rot_step(self.R, R_goal, rot_rate)
            if guard and delta[2] <= 0.:
                measured, _ = self.kin.fk(w.q)
                commanded, _ = self.kin.fk(w.target)
                if measured[2] - commanded[2] > BLOCKED_LAG:
                    dq = self.kin.safe_step(w.target, w.q - w.target, w.q)
                    if not w.step(dq, grip):
                        return False
                    raise Stuck
            q_des = self.kin.ik(w.target, self.cmd, self.R)
            dq = self.kin.safe_step(w.target, q_des - w.target, w.q)
            at_waypoint = dist <= vmax and rest == 0.0
            if at_waypoint and np.abs(dq).max() < 1e-6 and np.abs(q_des - w.target).max() >= 0.01:
                raise Stuck
            if at_waypoint:
                residual = float(np.abs(q_des - w.target).max())
                if residual < best_residual - MOVE_PROGRESS_RAD:
                    best_residual, no_progress = residual, 0
                else:
                    no_progress += 1
                if no_progress >= MOVE_STALL_STEPS:
                    raise Stuck
            if not np.any(dq) and hold:
                dq = self.kin.hold_step(w.target, w.q)
            if not w.step(dq, grip):
                return False
            n_iter += 1
            if n_iter > 600:  # slower near the speed limit, so allow more steps before calling it stuck
                raise Stuck
            if at_waypoint and np.abs(q_des - w.target).max() < 0.01:
                reached, _ = self.kin.fk(w.target)
                if np.linalg.norm(reached - self.cmd) > UNREACHED_TOL:
                    raise Stuck  # the IK/safety limits stopped short: never act (e.g. release) as if we got there
                break
        for _ in range(hold):
            brake = self.kin.hold_step(w.target, w.q)
            if not w.step(brake, grip):
                return False
            if np.any(brake):
                self.cmd, self.R = self.kin.fk(w.target)
        if self.verbose:
            pp, _ = self.kin.fk(w.q)
            print(f"  step={self.sc.step} cmd={self.cmd.round(3)} pinch={pp.round(3)} "
                  f"part={self.sc.part_pose(self.name)[0].round(3)} ax={self.sc.part_pose(self.name)[1][:, 0].round(2)} "
                  f"grip={w.gripper:.2f}")
        return True

    def transit(self, g: np.ndarray, R_g: np.ndarray, grip: float) -> None:
        """Go to above `g` at a height that clears whatever stands in the fixture, then the caller descends
        (a diagonal descent clips the fixture or a bolt standing in it with the open fingers)."""
        self._go(np.array([self.cmd[0], self.cmd[1], max(self.cmd[2], TRANSIT_Z)]), self.R, grip)
        self._go(np.array([g[0], g[1], max(self.cmd[2], TRANSIT_Z)]), R_g, grip)

    def _go(self, *args, **kw) -> None:
        if not self.move(*args, **kw):
            raise EpisodeOver
        look = getattr(self.w, "look", None)
        if look is not None:
            look()
        if self.pending_goals is not None and self.sc.goals != self.pending_goals:
            raise PlanChanged

    def look_at_nut(self, planned_yaw: float) -> float | None:
        from .perception import fit_flat_nut_yaw

        view = self.wrist_view()
        if view is None:
            return None
        centre, _ = self.sc.part_pose(self.name)
        yaw = fit_flat_nut_yaw(*view, centre, self.sc.spec(self.name))
        if yaw is None:
            return None
        delta = wrap(6 * (yaw - planned_yaw)) / 6
        return planned_yaw + delta if abs(delta) <= math.radians(18) else None

    def wrist_view(self):
        wrist_rgb = getattr(self.w, "wrist_rgb", None)
        img = wrist_rgb() if wrist_rgb is not None else None
        if img is None:
            return None
        from .perception import WristCameraModel

        if self._wrist_camera is None:
            self._wrist_camera = WristCameraModel(self.w.model)
        return img, self._wrist_camera.at(self.w.q)

    def pick_and_place(self, goal, kinds: list[str]) -> bool:
        name = self.name
        ref_yaw = math.atan2(self.R[1, 1], self.R[0, 1])
        seat0 = self.sc.seats.get(goal.seat) if goal.seat else None
        tray = self.sc.seats.get("tray")
        self.fixture_clearance = (FixtureClearance(tray, self.kin.tool_boxes)
                                  if tray is not None and seat0 is not None and seat0.kind != "tray" else None)
        pocket_xy = seat0.xy if seat0 is not None and seat0.kind == "hex_pocket" else None
        self.for_hole = seat0 is not None and seat0.kind == "hole_vertical" and self.sc.spec(name).shape == "bolt"
        self.for_stand = goal.pose == "standing" and seat0 is not None and seat0.kind == "tray"
        self.confirm_bolt_relay(name)
        for attempt in range(self.MAX_ATTEMPTS):
            if self.needs_relay(name):
                if USE_TOPPLE and self.sc.spec(name).shape == "nut" and attempt < 2 and self.fixture_dist(name) > TOPPLE_MIN_DIST:
                    kinds.append("topple")
                    self.topple(name, ref_yaw)
                    continue
                kinds.append("relay")
                self.relay(name, ref_yaw, attempt, pocket_xy=pocket_xy)
                if pocket_xy is not None and not self.find_released_nut(name):
                    return False
                continue
            g_pos, R_g, kind = self.grasp_for(name, ref_yaw, attempt)
            if self.fixture_clearance is not None and kind == "lying":
                g_pos, R_g = self.fixture_clearance.grasp(g_pos, R_g, np.array([0., 0., 1.]))
            kinds.append(kind)
            hold_g, self.free_g = (OPEN, CLOSED) if kind == "inside" else (CLOSED, OPEN)
            approach = R_g[:, 2]
            z0 = self.sc.part_pose(name)[0][2]
            self.transit(g_pos, R_g, self.free_g)
            self._go(g_pos - approach * 0.10, R_g, self.free_g)
            if kind == "flat" and seat0 is not None and seat0.kind == "hex_pocket":
                yaw = self.look_at_nut(math.atan2(R_g[1, 1], R_g[0, 1]))
                if yaw is not None:
                    R_g = rot_down(yaw)
            self.commit_plan()
            self._go(g_pos, R_g, self.free_g, hold=3, guard=self.fixture_clearance is not None)
            self._go(g_pos, R_g, hold_g, hold=15)
            self.grab(name)
            self._go(np.array([g_pos[0], g_pos[1], self.params.lift_z]), R_g, hold_g)
            if self.lifted(name, z0, inside=kind == "inside"):
                break
            self._go(self.cmd, self.R, self.free_g, hold=5)  # missed: let go and re-plan from what we see now
        else:
            return False
        seat = self.sc.seats.get(goal.seat) if goal.seat else None
        if self.sc.spec(name).shape == "washer" and (
                (seat is None and goal.on) or (seat is not None and seat.kind == "hole_vertical")):
            return self.place_washer(goal, hold_g, seat)
        if seat is not None and seat.kind == "hole_vertical":
            return self.place_in_hole(goal, seat, hold_g)
        if self.for_stand:
            return self.place_standing(goal, seat, hold_g)
        if seat is not None and seat.kind == "hex_pocket":
            return self.place_in_pocket(goal, seat, hold_g)
        seat_pos = self.sc.seated_pose(goal)
        if kind == "lying" and seat is not None:
            place_R = rot_down(nearest_yaw(seat.yaw, ref_yaw))  # bolt along the tray's long side
        else:
            place_R = rot_down(ref_yaw)
        above = np.array([seat_pos[0], seat_pos[1], self.params.lift_z])
        self._go(above, place_R, hold_g, hold=5)
        if seat is not None and seat.kind == "tray" and kind in ("leaning", "leaning_v"):
            points = self.sc.bolt_points(name)
            axis = points["axis"]
            if abs(axis[2]) > 0.7 and np.linalg.norm(points["head"] - points["tip"]) > 2 * seat.half[0]:
                # Keep the bolt's fall direction along the tray's long axis, not across a wall.
                yaw = math.atan2(axis[1], axis[0])
                turn = nearest_yaw(seat.yaw + math.pi / 2, yaw) - yaw
                place_R = axis_rot(np.array([0.0, 0.0, 1.0]), turn) @ place_R
                self._go(above, place_R, hold_g, hold=5, rot_rate=ROT_RATE_HELD)
        floor = seat.floor_z if seat is not None else seat_pos[2]
        release_z = floor + self.lowest_below_pinch(name) + 0.012
        self._go(np.array([seat_pos[0], seat_pos[1], release_z]), place_R, hold_g, hold=3)
        self._go(self.cmd, place_R, self.free_g, hold=12)
        self._go(above, place_R, self.free_g)
        return True

    def place_in_pocket(self, goal, seat, hold_g: float) -> bool:
        """Nut held across two flats: turn a flat to a pocket flat, centre over the pocket, drop it in."""
        name = self.name
        part = self.sc.spec(name)
        cur = math.atan2(self.R[1, 1], self.R[0, 1])
        yaw = cur + wrap(6 * (seat.flat_normal_yaw - cur)) / 6  # the nearest of the six flat normals
        R = rot_down(yaw)
        hover = seat.top_z + 0.06
        self._go(np.array([seat.xy[0], seat.xy[1], max(self.params.lift_z, hover)]), R, hold_g, hold=3)
        for _ in range(3):  # servo the nut's centre onto the pocket axis
            err = np.array(seat.xy) - self.sc.part_pose(name)[0][:2]
            self._go(self.cmd + [err[0], err[1], 0.0], R, hold_g, hold=2)
        drop = seat.top_z + 0.004 + 0.5 * part.thickness  # nut bottom 4 mm above the top face
        nut_z = self.sc.part_pose(name)[0][2]
        self._go(self.cmd + [0, 0, drop - nut_z], R, hold_g, hold=3)
        err = np.array(seat.xy) - self.sc.part_pose(name)[0][:2]
        self._go(self.cmd + [err[0], err[1], 0.0], R, hold_g, hold=2)
        self._go(self.cmd, R, self.free_g, hold=10)
        self._go(self.cmd + [0, 0, 0.10], R, self.free_g)
        return True

    def turn_search(self, hover: np.ndarray, sign: int, seat_yaw=None):
        """Hand orientation that, after a spin about the vertical and a quarter turn about the finger axis, leaves
        the held bolt's head up (sign +1) or down (-1) and is reachable at `hover` with the arm off the table."""
        axis = self.sc.bolt_points(self.name)["axis"]  # toward the head
        best = None
        for phi in np.radians(np.arange(-180, 180, 15)):
            Rz = axis_rot(np.array([0.0, 0.0, 1.0]), phi)
            R1, a1 = Rz @ self.R, Rz @ axis
            y = R1[:, 1]
            for ang in (math.pi / 2, -math.pi / 2):
                Q = axis_rot(y, ang)
                if sign * (Q @ a1)[2] < 0.9:
                    continue  # this turn would leave the head the wrong way
                R2 = Q @ R1
                q = self.kin.ik(self.w.target, hover, R2, iters=60)
                p, Rr = self.kin.fk(q)
                if np.linalg.norm(p - hover) > 0.005 or np.linalg.norm(Rr - R2) > 0.05:
                    continue  # out of reach
                clear = min(float(self.kin.d.xpos[b][2]) for b in self.arm_bodies)  # keep the arm off the table
                score = min(clear, 0.25) - 0.05 * float(np.abs(q - self.w.target).max())
                if best is None or score > best[0]:
                    best = (score, R2)
        if sign > 0 and USE_FRAME and seat_yaw is not None:
            # Yubo Wang's insertion pose (planner skills.insert_bolt, devin/flux-submission 412458f): bolt tip
            # down, tool horizontal along the fixture's x axis, so the arm body hangs over the low tray side.
            pinch, Rn = self.kin.fk(self.w.q)
            u_local = Rn.T @ (-axis)  # head -> tip, in the tool frame
            for sgn in (1.0, -1.0):
                approach = sgn * np.array([math.cos(seat_yaw), math.sin(seat_yaw), 0.0])
                R2 = _frame_from(u_local, np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -1.0]), approach)
                q = self.kin.ik(self.w.target, hover, R2, iters=80)
                p, Rr = self.kin.fk(q)
                if np.linalg.norm(p - hover) > 0.005 or np.linalg.norm(Rr - R2) > 0.05:
                    continue
                clear = min(float(self.kin.d.xpos[b][2]) for b in self.arm_bodies)
                score = min(clear, 0.25) - 0.05 * float(np.abs(q - self.w.target).max()) + FRAME_BONUS
                if best is None or score > best[0]:
                    best = (score, R2)
        return None if best is None else best[1]

    def fix_tilt(self, R: np.ndarray, sign: int) -> np.ndarray:
        """The bolt can turn a little in the fingers: turn the wrist on until its axis is vertical."""
        for _ in range(3):
            a = sign * self.sc.bolt_points(self.name)["axis"]
            y = R[:, 1]
            tilt = math.atan2(float(np.cross(a, [0.0, 0.0, 1.0]) @ y), float(a[2]))
            if abs(tilt) < 0.03:
                break
            R = axis_rot(y, tilt) @ R
            self._go(self.cmd, R, CLOSED, hold=4, rot_rate=self.params.held_rotation_per_step)
        return R

    def place_standing(self, goal, seat, hold_g: float) -> bool:
        """Bolt stood on its head in the tray: hold it by the shank, head down, lower it until the head touches
        the floor, let go."""
        name = self.name
        part = self.sc.spec(name)
        pos = self.sc.seated_pose(goal)
        R = self.R
        if self.sc.bolt_points(name)["axis"][2] > -0.7:  # not hanging head-down in the hand yet
            R = self.turn_search(np.array([pos[0], pos[1], 0.25]), -1)
            if R is None:
                return False
        self._go(np.array([self.cmd[0], self.cmd[1], 0.30]), self.R, hold_g)
        self._go(np.array([pos[0], pos[1], 0.30]), R, hold_g, hold=5, rot_rate=self.params.held_rotation_per_step)
        R = self.fix_tilt(R, -1)
        for _ in range(2):
            err = np.array(pos[:2]) - self.sc.bolt_points(name)["centre"][:2]
            self._go(self.cmd + [err[0], err[1], 0.0], R, hold_g, hold=3)
        head_bottom = self.sc.bolt_points(name)["head"][2] - 0.5 * part.head_height
        self._go(self.cmd + [0, 0, (seat.floor_z + 0.003) - head_bottom], R, hold_g, hold=4)
        self._go(self.cmd, R, OPEN, hold=12)
        self._go(self.cmd + [0, 0, 0.12], R, OPEN)
        return True

    def drop_washer_over(self, xy, z_bottom: float, tol: float, name: str, hold_g: float, R) -> None:
        """Washer held by the inside grip: centre it on `xy` (servoed on its live pose), lower it until its
        underside is `z_bottom`, close the fingers so it falls free, and back off."""
        part = self.sc.spec(name)
        self._go(np.array([xy[0], xy[1], self.params.lift_z]), R, hold_g, hold=3)
        for _ in range(4):
            err = np.array(xy) - self.sc.part_pose(name)[0][:2]
            if np.linalg.norm(err) < tol:
                break
            self._go(self.cmd + [err[0], err[1], 0.0], R, hold_g, hold=2)
        bottom = self.sc.part_pose(name)[0][2] - 0.5 * part.thickness
        self._go(self.cmd + [0, 0, z_bottom - bottom + 0.03], R, hold_g, hold=3)
        for _ in range(2):
            err = np.array(xy) - self.sc.part_pose(name)[0][:2]
            self._go(self.cmd + [err[0], err[1], 0.0], R, hold_g, hold=2)
        bottom = self.sc.part_pose(name)[0][2] - 0.5 * part.thickness
        self._go(self.cmd + [0, 0, z_bottom - bottom], R, hold_g, hold=3)
        self._go(self.cmd, R, self.free_g, hold=8)
        err = self.sc.part_pose(name)[0][:2] - self.cmd[:2]  # centre the closed fingers in the hole before lifting
        if np.linalg.norm(err) < 0.006:
            self._go(self.cmd + [err[0], err[1], 0.0], R, self.free_g, hold=3)
        release = self.cmd.copy()
        # Clear the inner rim with the closed fingers before lifting at transit speed.
        for lift in (0.003, 0.006, 0.009, 0.012, 0.018, 0.025):
            self._go(release + [0, 0, lift], R, self.free_g)
        self._go(release + [0, 0, 0.12], R, self.free_g)

    def settle_washer(self, name: str, rest_z: float) -> None:
        """A washer that landed tilted or wedged: press its high rim down with the closed fingers."""
        part = self.sc.spec(name)
        R0 = rot_down(0.0)
        for _ in range(2):
            pos, Rw = self.sc.part_pose(name)
            n = Rw[:, 2] if Rw[2, 2] > 0 else -Rw[:, 2]
            bad = n[2] < math.cos(math.radians(6)) or abs(pos[2] - rest_z) > 0.0015
            if not bad:
                return
            h = n[:2] / max(np.linalg.norm(n[:2]), 1e-6)
            spot = pos[:2] - h * 0.5 * (part.hole + part.outer_diameter) * 0.5 if np.linalg.norm(n[:2]) > 0.02 \
                else pos[:2] + np.array([0.5 * (part.hole + part.outer_diameter) * 0.5, 0.0])
            self._go(np.array([spot[0], spot[1], 0.30]), R0, CLOSED)
            self._go(np.array([spot[0], spot[1], pos[2] + 0.5 * part.thickness + 0.03]), R0, CLOSED, hold=2)
            self._go(np.array([spot[0], spot[1], pos[2] + 0.5 * part.thickness + 0.026]), R0, CLOSED, hold=6)
            self._go(np.array([spot[0], spot[1], 0.30]), R0, CLOSED)

    def place_washer(self, goal, hold_g: float, seat=None) -> bool:
        name = self.name
        part = self.sc.spec(name)
        flat = math.cos(math.radians(10))
        for attempt in range(2):
            if seat is not None:
                xy, release_z, servo_tol, centre_tol = seat.xy, seat.top_z + 0.003, 0.002, 0.005
            else:
                scene = self.sc
                if not self.standing_base_ok(scene, goal.on, flat):
                    return False
                pts = scene.bolt_points(goal.on)
                xy, release_z, servo_tol = pts["tip"][:2], pts["tip"][2] + 0.012, 0.0015
                centre_tol = 0.5 * (part.hole - self.sc.spec(goal.on).diameter) + 0.0005
            self.drop_washer_over(xy, release_z, servo_tol, name, hold_g, self.R)
            scene = self.sc
            if seat is None and not self.standing_base_ok(scene, goal.on, flat):
                return False
            self.settle_washer(name, scene.seated_pose(goal)[2])
            scene = self.sc
            if seat is None and not self.standing_base_ok(scene, goal.on, flat):
                return False
            target = scene.seated_pose(goal)
            pos, rot = scene.part_pose(name)
            if (np.linalg.norm(pos[:2] - target[:2]) <= centre_tol
                    and abs(pos[2] - target[2]) <= 0.002 and abs(rot[2, 2]) >= flat):
                return True
            if attempt == 0 and not self.regrasp_washer(goal, pos, hold_g):
                return False
        return False

    def standing_base_ok(self, scene: SceneState, base: str, flat: float) -> bool:
        start = self._standing_base_start_xy.get(base)
        post = scene.parts.get(base)
        return (start is not None and post is not None and -post.R[2, 0] >= flat
                and np.linalg.norm(post.pos[:2] - start) <= ON_BASE_DRIFT
                and base not in scene.extra.get("robot_contacts", ()))

    def regrasp_washer(self, goal, pos, hold_g: float) -> bool:
        part = self.sc.spec(self.name)
        if not goal.seat:
            pts = self.sc.bolt_points(goal.on)
            bolt = self.sc.spec(goal.on)
            # Don't put the inside-grip fingers back through a washer still surrounding the post.
            clear = 0.5 * (part.outer_diameter + bolt.across_flats) + 0.005
            if np.linalg.norm(pos[:2] - pts["under_head"][:2]) < clear:
                return False
        grasp = np.array([pos[0], pos[1], pos[2] - 0.5 * part.thickness + self.params.washer_grasp_z])
        R = self.R
        self.transit(grasp, R, self.free_g)
        self._go(grasp, R, self.free_g, hold=3)
        self._go(grasp, R, hold_g, hold=15)
        self.grab(self.name)
        self._go(np.array([grasp[0], grasp[1], max(self.params.lift_z, grasp[2] + 0.06)]), R, hold_g)
        if self.lifted(self.name, pos[2], inside=True):
            return True
        self._go(self.cmd, R, self.free_g, hold=5)
        return False

    def place_in_hole(self, goal, seat, hold_g: float) -> bool:
        """Bolt held by its head: a slow quarter turn of the wrist makes it head-up, then the tip goes into
        the hole and the hand lets go just above the seat."""
        name = self.name
        low_pinch = np.array([seat.xy[0], seat.xy[1], seat.top_z + 0.09])  # roughly where we let go
        R = self.turn_search(low_pinch, +1, seat.yaw)
        if R is None:
            return False
        self._go(np.array([self.cmd[0], self.cmd[1], 0.30]), self.R, hold_g)
        self._go(np.array([seat.xy[0], seat.xy[1], 0.30]), R, hold_g, hold=5, rot_rate=self.params.held_rotation_per_step)
        R = self.fix_tilt(R, +1)
        for _ in range(4):  # servo the shank (tip and bearing face) onto the hole axis
            pts = self.sc.bolt_points(name)
            if pts["axis"][2] < 0.5:
                return False  # it slipped in the hand
            err = np.array(seat.xy) - 0.5 * (pts["tip"][:2] + pts["under_head"][:2])
            self._go(self.cmd + [err[0], err[1], 0.0], R, hold_g, hold=3)
        tip_z = self.sc.bolt_points(name)["tip"][2]
        top = seat.top_z + (self.sc.spec(goal.on).thickness if goal.on else 0.0)
        self._go(self.cmd + [0, 0, (top + 0.008) - tip_z], R, hold_g, hold=4)
        err = np.array(seat.xy) - self.sc.bolt_points(name)["tip"][:2]
        self._go(self.cmd + [err[0], err[1], 0.0], R, hold_g, hold=3)
        if goal.on:  # through a washer: the head rests on the washer's top face
            rest = self.sc.part_pose(goal.on)[0][2] + 0.5 * self.sc.spec(goal.on).thickness
        else:
            rest = seat.top_z - SceneState.head_sink(self.sc.spec(name), seat)  # bearing face when seated
        uh = self.sc.bolt_points(name)["under_head"][2]
        self._go(self.cmd + [0, 0, (rest + self.params.bolt_release_above) - uh], R, hold_g, hold=3)
        self._go(self.cmd, R, OPEN, hold=12)
        self._go(self.cmd + [0, 0, 0.10], R, OPEN)
        return True
