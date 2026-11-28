"""Dump step-0 camera frames with the true scene, for building and scoring perception.

Per seed, into OUT/<task>/<seed>/: wrist.jpg, left.jpg, right.jpg (JPEG, like the wire), and truth.json
(the true SceneState, every camera's true pose and fovy, the joint state and the instruction).

Run from the kit's engine folder so `rc_engine` imports:
    cd ~/Downloads/reality-check-practice/engine
    PYTHONPATH=. MUJOCO_GL=cgl .venv/bin/python "$REPO/tools/dump_frames.py" --tasks bolt_to_tray --seeds 0-9 --out /tmp/frames
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rc_engine.tasks.tabletop import TabletopEnv  # noqa: E402

from policy.scene import scene_from_env  # noqa: E402

CAMS = ("wrist", "left", "right")
JPEG_QUALITY = 90  # schema.Observation.to_json default


def parse_seeds(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b or a) + 1))
    return out


def camera_poses(env) -> dict:
    m, d = env.model, env.data
    out = {}
    for name in CAMS:
        i = m.camera(name).id
        out[name] = {"pos": d.cam_xpos[i].tolist(), "R": d.cam_xmat[i].reshape(3, 3).tolist(),
                     "fovy": float(m.cam_fovy[i])}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="bolt_to_tray,bolt_and_nut_to_fixture")
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--out", required=True)
    ap.add_argument("--room", default="", help="force a room (practice only)")
    args = ap.parse_args()
    for task in args.tasks.split(","):
        env = TabletopEnv(task)
        env.render = True
        for seed in parse_seeds(args.seeds):
            obs = env.reset(seed, {"room": args.room} if args.room else None)
            d = Path(args.out) / task / str(seed)
            d.mkdir(parents=True, exist_ok=True)
            for c in CAMS:
                Image.fromarray(obs.images[c]).save(d / f"{c}.jpg", quality=JPEG_QUALITY)
            truth = {"task": task, "seed": seed, "instruction": env.spec.sentence(),
                     "scene": scene_from_env(env).to_dict(), "cameras": camera_poses(env),
                     "joint_pos": np.asarray(obs.joint_pos).tolist(), "gripper": float(obs.gripper),
                     "fixture": {k: (list(v) if isinstance(v, (tuple, list)) else v)
                                 for k, v in vars(getattr(env, "fixture_pose", None) or object()).items()}
                     if getattr(env, "fixture_pose", None) is not None else None}
            (d / "truth.json").write_text(json.dumps(truth, default=float))
            print(task, seed, flush=True)


if __name__ == "__main__":
    main()
