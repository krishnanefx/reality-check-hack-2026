"""Generate the perception dataset: simulator frames with exact labels for every camera.

One sample = one moment of one episode, seen by all three policy cameras. Per sample folder:
  wrist.jpg left.jpg right.jpg          RGB as the policy gets it (JPEG q90, 640x360)
  wrist_seg.png left_seg.png right_seg.png   instance ids (uint8): 0 background, 1 robot, 2 fixture, 3+ parts
  labels.json                           everything else (see `sample_labels`)

Sample kinds per episode (seed):
  start   step 0, arm at home: what the policy sees first
  goal    the episode's goal scene (parts seated, arm parked), rendered like the goal views the policy gets
  look    the arm moved by IK so the wrist camera looks at a part, a seat or a random table point from
          0.15-0.6 m: the close-up views a controller takes before grasping or placing
  roll    frames from the scripted expert's own run (oracle): parts in the gripper, mid-air, on the fixture

Tasks: the two public ones plus our hidden-style guesses in tasks/*.json. Profiles: the public variation, or
our wider guess at the eval profile (tasks/profiles/eval.json, mounted as "eval").

Run from the kit's engine folder (needs rc_engine):
    cd ~/Downloads/reality-check-practice/engine
    PYTHONPATH=. MUJOCO_GL=cgl .venv/bin/python "$REPO/tools/gen_dataset.py" --out OUT --seeds 0-9 \
        --tasks all --profiles public,eval --looks 4 --roll 0
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import zlib
import time
import traceback
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "expert"))

from rc_engine.tasks.tabletop import TableTask, TabletopEnv  # noqa: E402
from rc_engine.tasks.variation import load_eval_profile  # noqa: E402

from policy import controller  # noqa: E402
from policy.scene import scene_from_env  # noqa: E402

CAMS = ("wrist", "left", "right")
W, H = 640, 360
JPEG_QUALITY = 90
PUBLIC_TASKS = ("bolt_to_tray", "bolt_and_nut_to_fixture")
PACK_DIR = REPO / "tasks"
ROBOT, FIXTURE = 1, 2
VIS_TOL = 0.015  # m: a keypoint is visible when the rendered depth at its pixel is within this of its own


def parse_seeds(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b or a) + 1))
    return out


def make_env(task: str) -> TabletopEnv:
    if task in PUBLIC_TASKS:
        return TabletopEnv(task)
    return TabletopEnv(TableTask.from_pack(json.loads((PACK_DIR / f"{task}.json").read_text()), PACK_DIR))


# ---------------------------------------------------------------------------------------------- geometry
def part_keypoints(spec, pos: np.ndarray, R: np.ndarray) -> dict[str, list[float]]:
    """Named 3D keypoints of one part (world). Bolt body +x runs tip -> head; nut/washer axis is body z."""
    if spec.shape == "bolt":
        ax = R[:, 0]
        return {"head": (pos + ax * 0.5 * spec.length).tolist(),
                "under_head": (pos + ax * 0.5 * (spec.length - spec.head_height)).tolist(),
                "tip": (pos - ax * 0.5 * (spec.length + spec.head_height)).tolist(),
                "centre": pos.tolist()}
    t = spec.thickness
    kp = {"centre": pos.tolist(), "face_a": (pos + R[:, 2] * 0.5 * t).tolist(),
          "face_b": (pos - R[:, 2] * 0.5 * t).tolist()}
    if spec.shape == "nut":  # one flat's midpoint fixes the yaw modulo 60°
        kp["flat"] = (pos + R[:, 0] * 0.5 * spec.across_flats).tolist()
    return kp


def fixture_keypoints(env) -> dict[str, list[float]]:
    from policy import fixture_geom as P  # the same fixture tables the policy uses

    fp = env.fixture_pose
    pose = P.FixturePose(fp.x, fp.y, fp.yaw)
    kp = {}
    for tag, box in (("block", P.BLOCK), ("tray", P.TRAY)):
        top = box[box[:, 2] == box[:, 2].max()]
        for i, p in enumerate(P.fixture_points(pose, top)):
            kp[f"{tag}_top{i}"] = p.tolist()
    for k, s in env.seats.items():
        z = s.floor_z if s.kind == "tray" else s.top_z
        kp[f"seat_{k}"] = [float(s.xy[0]), float(s.xy[1]), float(z)]
    return kp


def scene_parts(env, data) -> dict[str, tuple]:
    """name -> (body id, spec, pos, R, role) for every visible part in `data` (task parts + active clutter)."""
    goal_parts = {g.part for g in env.task.goals} | {g.on for g in env.task.goals if g.on}
    decoys = {d.part for d in env.task.decoys}
    active = set(getattr(env, "active_clutter", ()) or ())
    out = {}
    for name, b in env.part_body.items():
        is_task = name in {tp.name for tp in env.task.parts}
        if not is_task and name not in active:
            continue
        part = env._parts[name].part
        role = "goal" if name in goal_parts else "decoy" if name in decoys else "clutter" if not is_task else "other"
        out[name] = (b, part, data.xpos[b].copy(), data.xmat[b].reshape(3, 3).copy(), role)
    return out


def start_pose_label(spec, R: np.ndarray) -> str:
    if spec.shape == "bolt":
        az = R[2, 0]  # body +x (toward the head), vertical component
        if az < -0.95:
            return "standing"  # on its head, shank up
        if az > 0.95:
            return "inverted"  # head up (as in a hole)
        return "lying" if abs(az) < 0.35 else "leaning"
    return "flat" if abs(R[2, 2]) > 0.8 else "on_edge"


# ---------------------------------------------------------------------------------------------- render
class Labeler:
    """RGB (the engine's own renderer, so pixels match the policy's), segmentation and depth per camera."""

    def __init__(self, env: TabletopEnv) -> None:
        self.env = env
        self._model = None

    def _ensure(self) -> None:
        m = self.env.model
        if self._model is m:
            return
        for r in getattr(self, "_rs", ()):
            r.close()
        self.seg_r = mujoco.Renderer(m, H, W)
        self.seg_r.enable_segmentation_rendering()
        self.dep_r = mujoco.Renderer(m, H, W)
        self.dep_r.enable_depth_rendering()
        self._rs = (self.seg_r, self.dep_r)
        self._model = m
        # body -> instance class: robot (base_link subtree), fixture, part, background
        self.robot_bodies = set()
        base = m.body("base_link").id
        for b in range(m.nbody):
            a = b
            while a > 0:
                if a == base:
                    self.robot_bodies.add(b)
                    break
                a = int(m.body_parentid[a])
        self.fixture_body = m.body("fixture").id

    def render(self, data, parts: dict) -> dict:
        self._ensure()
        m, env = self.env.model, self.env
        body_inst = {b: ROBOT for b in self.robot_bodies}
        body_inst[self.fixture_body] = FIXTURE
        names = sorted(parts)
        for i, n in enumerate(names):
            body_inst[parts[n][0]] = 3 + i
        lut = np.zeros(m.ngeom + 1, np.uint8)
        for g in range(m.ngeom):
            lut[g] = body_inst.get(int(m.geom_bodyid[g]), 0)
        out = {}
        for cam in CAMS:
            rgb = env._grab(data, cam, (W, H))
            self.seg_r.update_scene(data, camera=cam)
            seg = self.seg_r.render()
            ids = np.where(seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[..., 0], -1)
            inst = np.where(ids >= 0, lut[np.clip(ids, 0, m.ngeom)], 0).astype(np.uint8)
            self.dep_r.update_scene(data, camera=cam)
            depth = self.dep_r.render()
            i = m.camera(cam).id
            pose = {"pos": data.cam_xpos[i].tolist(), "R": data.cam_xmat[i].reshape(3, 3).tolist(),
                    "fovy": float(m.cam_fovy[i]), "width": W, "height": H}
            out[cam] = (rgb, inst, depth, pose)
        return {"cams": out, "names": names}


def project(pose: dict, pts: np.ndarray, depth: np.ndarray, inst: np.ndarray, own: int) -> list[list[float]]:
    """World points -> [[u, v, visible]]: 1 in view and not hidden by another object, 0 hidden by another
    object, -1 out of view. A keypoint inside or behind its own part (a bolt's centre, a nut's far face) counts
    as visible: what matters to a detector is whether something else covers it."""
    R, p = np.array(pose["R"]), np.array(pose["pos"])
    f = 0.5 * H / math.tan(math.radians(pose["fovy"]) / 2)
    out = []
    for c in (np.atleast_2d(pts) - p) @ R:
        z = -c[2]
        if z <= 1e-3:
            out.append([0.0, 0.0, -1])
            continue
        u, v = W / 2 + f * c[0] / z, H / 2 - f * c[1] / z
        if not (0 <= u < W and 0 <= v < H):
            out.append([round(u, 2), round(v, 2), -1])
            continue
        iv, iu = int(v), int(u)
        win = inst[max(iv - 1, 0):iv + 2, max(iu - 1, 0):iu + 2]
        dwin = depth[max(iv - 1, 0):iv + 2, max(iu - 1, 0):iu + 2]
        # Not hidden when its own part is at (or next to) the pixel, or nothing there is in front of it.
        vis = int(bool((win == own).any()) or float(dwin.max()) > z - VIS_TOL)
        out.append([round(u, 2), round(v, 2), vis])
    return out


def bbox(mask: np.ndarray) -> list[int] | None:
    ys, xs = np.nonzero(mask)
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if len(xs) else None


def capture_frame(env, data, labeler: Labeler) -> tuple[dict, dict]:
    parts = scene_parts(env, data)
    r = labeler.render(data, parts)
    fkp = fixture_keypoints(env)
    instances = [{"id": ROBOT, "name": "robot", "class": "robot"},
                 {"id": FIXTURE, "name": "fixture", "class": "fixture", "keypoints3d": fkp}]
    for i, n in enumerate(r["names"]):
        b, spec, pos, R, role = parts[n]
        instances.append({"id": 3 + i, "name": n, "class": spec.part_id, "shape": spec.shape, "role": role,
                          "pose_label": start_pose_label(spec, R), "pos": pos.tolist(), "R": R.tolist(),
                          "keypoints3d": part_keypoints(spec, pos, R)})
    cams = {}
    for cam, (_, inst, depth, pose) in r["cams"].items():
        per = {}
        for ins in instances:
            mask = inst == ins["id"]
            e = {"pixels": int(mask.sum()), "bbox": bbox(mask)}
            if "keypoints3d" in ins:
                kn = list(ins["keypoints3d"])
                e["keypoints"] = dict(zip(kn, project(pose, np.array([ins["keypoints3d"][k] for k in kn]), depth,
                                                      inst, ins["id"])))
            per[str(ins["id"])] = e
        cams[cam] = {"pose": pose, "instances": per}
    fp = env.fixture_pose
    labels = {"instruction": env.spec.sentence(),
              "goals": [{"part": g.part, "seat": g.seat, "on": g.on, "pose": g.pose} for g in env.task.goals],
              "ordered": bool(env.task.ordered),
              "decoys": [{"part": d.part, "not_in": list(d.not_in)} for d in env.task.decoys],
              "fixture_pose": {"x": fp.x, "y": fp.y, "yaw": fp.yaw},
              "joint_pos": data.qpos[:6].tolist(), "instances": instances, "cameras": cams}
    return labels, r["cams"]


def write_sample(root: Path, env, data, labeler: Labeler, meta: dict) -> None:
    labels, cams = capture_frame(env, data, labeler)
    root.mkdir(parents=True, exist_ok=True)
    for cam, (rgb, inst, _, _) in cams.items():
        Image.fromarray(rgb).save(root / f"{cam}.jpg", quality=JPEG_QUALITY)
        Image.fromarray(inst).save(root / f"{cam}_seg.png", optimize=True)
    (root / "labels.json").write_text(json.dumps({**meta, **labels}, default=float))


# ---------------------------------------------------------------------------------------------- look poses
class Looker:
    """Arm poses (by IK on the arm alone) that put the wrist camera over a point of interest."""

    def __init__(self) -> None:
        from scripted import arm_model
        from rc_engine.embodiment import GRIPPERFRAME

        self.model = arm_model()
        self.kin = controller.Kinematics(self.model, self.model.site(GRIPPERFRAME).id)

    def pose_for(self, focus: np.ndarray, rng: np.random.Generator) -> np.ndarray | None:
        h = rng.uniform(0.15, 0.6)
        yaw = rng.uniform(-math.pi, math.pi)
        target = np.array([focus[0] + rng.normal(0, 0.03), focus[1] + rng.normal(0, 0.03), focus[2] + h])
        q = self.kin.ik(controller.HOME_Q, target, controller.rot_down(yaw), iters=80)
        p, _ = self.kin.fk(q)
        if np.linalg.norm(p - target) > 0.01 or np.abs(q[2]) > math.radians(160):
            return None
        return q


def looks(env, data, looker: Looker, rng, n: int):
    """Yield n arm configurations aimed at parts, seats and random table points."""
    pois = [v[2] for v in scene_parts(env, data).values()]
    pois += [np.array([s.xy[0], s.xy[1], s.top_z]) for s in env.seats.values()]
    got, tries = 0, 0
    while got < n and tries < 6 * n:
        tries += 1
        r = rng.random()
        focus = (pois[rng.integers(len(pois))] if r < 0.85 else
                 np.array([rng.uniform(0.35, 1.0), rng.uniform(-0.55, 0.3), 0.0]))
        q = looker.pose_for(focus, rng)
        if q is not None:
            got += 1
            yield q


# ---------------------------------------------------------------------------------------------- main
def run_episode(env, labeler, looker, task, seed, profile, out: Path, n_looks: int, n_roll: int) -> int:
    obs = env.reset(seed, {"profile": profile})
    del obs
    tag = f"{task}__{profile}__s{seed}"
    meta = {"task": task, "seed": seed, "profile": profile, "room": getattr(env, "room", None)}
    write_sample(out / f"{tag}__start", env, env.data, labeler, {**meta, "kind": "start", "step": 0})
    n = 1
    write_sample(out / f"{tag}__goal", env, env._goal_data, labeler, {**meta, "kind": "goal", "step": -1})
    n += 1
    rng = np.random.default_rng([seed, 0x1007, zlib.crc32(task.encode()) & 0xFFFF, int(profile == "eval")])
    if n_looks:
        q_home = env.data.qpos[:6].copy()
        for k, q in enumerate(looks(env, env.data, looker, rng, n_looks)):
            env.data.qpos[:6] = q
            mujoco.mj_forward(env.model, env.data)
            write_sample(out / f"{tag}__look{k}", env, env.data, labeler, {**meta, "kind": "look", "step": 0})
            n += 1
        env.data.qpos[:6] = q_home
        mujoco.mj_forward(env.model, env.data)
    if n_roll:
        n += roll_episode(env, labeler, task, seed, profile, out, tag, meta, n_roll, rng)
    return n


def roll_episode(env, labeler, task, seed, profile, out, tag, meta, n_roll, rng) -> int:
    """Run the oracle expert and save n_roll frames at random steps (it may fail; the frames still count)."""
    from scripted import SimWorld

    world = SimWorld(env)
    world.obs = env.reset(seed, {"profile": profile})
    world.last, world.steps, world.max_steps, world._scene = None, 0, 1200, None
    # Tray episodes finish in ~150 steps, fixture ones in ~400-700: half the picks early, half anywhere.
    early = n_roll - n_roll // 2
    picks = set(int(s) for s in rng.integers(15, 160, size=early)) | set(
        int(s) for s in rng.integers(15, 700, size=n_roll // 2))
    saved = [0]

    def rec(before, dq, grip):
        if world.steps in picks:
            write_sample(out / f"{tag}__roll{world.steps}", env, env.data, labeler,
                         {**meta, "kind": "roll", "step": world.steps})
            saved[0] += 1
    world.recorder = rec
    try:
        controller.Expert(world).run()
    except Exception:  # noqa: BLE001 - an expert bug must not stop data generation
        traceback.print_exc()
    return saved[0]


def episode_done(out: Path, tag: str, n_looks: int, wants_roll: bool) -> bool:
    """True when a previous run finished this episode (its marker, or for runs before markers existed: the
    start, goal and last look samples complete, plus a rollout frame when rollouts were asked for)."""
    if (out / ".done" / tag).exists():
        return True
    need = [f"{tag}__start", f"{tag}__goal"] + ([f"{tag}__look{n_looks - 1}"] if n_looks else [])
    if not all((out / n / "labels.json").exists() for n in need):
        return False
    return not wants_roll or any((d / "labels.json").exists() for d in out.glob(f"{tag}__roll*"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--profiles", default="public,eval")
    ap.add_argument("--looks", type=int, default=4)
    ap.add_argument("--roll", type=int, default=0, help="expert-rollout frames per episode")
    args = ap.parse_args()
    load_eval_profile(PACK_DIR)
    tasks = (list(PUBLIC_TASKS) + sorted(p.stem for p in PACK_DIR.glob("x_*.json"))
             if args.tasks == "all" else args.tasks.split(","))
    looker = Looker() if args.looks else None
    out = Path(args.out)
    t0, total = time.time(), 0
    for task in tasks:
        env = make_env(task)
        env.render = False  # we render ourselves, only the frames we keep
        labeler = Labeler(env)
        for profile in args.profiles.split(","):
            for seed in parse_seeds(args.seeds):
                tag = f"{task}__{profile}__s{seed}"
                if episode_done(out, tag, args.looks, task in PUBLIC_TASKS and args.roll > 0):
                    continue
                for old in out.glob(f"{tag}__*"):  # a half-written episode from a killed run: redo it whole
                    shutil.rmtree(old)
                try:
                    total += run_episode(env, labeler, looker, task, seed, profile, out, args.looks,
                                         args.roll if task in PUBLIC_TASKS else 0)
                    (out / ".done").mkdir(parents=True, exist_ok=True)
                    (out / ".done" / tag).touch()
                except Exception:  # noqa: BLE001
                    print(f"FAILED {task} {profile} {seed}", flush=True)
                    traceback.print_exc()
        print(f"{task}: {total} samples so far, {time.time() - t0:.0f}s", flush=True)
    print(f"DONE {total} samples in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
