"""Score perception against the true scene on frames from tools/dump_frames.py.

    .venv/bin/python tools/eval_perception.py FRAMES_DIR --weights WEIGHTS_DIR [--show N]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from policy import perception as P  # noqa: E402


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("frames")
    ap.add_argument("--weights", required=True)
    args = ap.parse_args()
    model = mujoco.MjModel.from_binary_path(str(Path(args.weights) / "arm" / "arm.mjb"))
    wcm = P.WristCameraModel(model)
    rows = []
    for tj in sorted(Path(args.frames).glob("*/*/truth.json")):
        t = json.loads(tj.read_text())
        img = np.asarray(Image.open(tj.parent / "wrist.jpg").convert("RGB"))
        cam = wcm.at(t["joint_pos"])
        tc = t["cameras"]["wrist"]
        cam_err = float(np.linalg.norm(cam.pos - np.array(tc["pos"])))
        t0 = time.time()
        pose, iou = P.fit_fixture(img, cam)
        dt = time.time() - t0
        fx = t["fixture"]
        seats = P.seats_for(pose)
        hole_err = max(float(np.linalg.norm(np.array(seats[k].xy) - np.array(v["xy"])))
                       for k, v in t["scene"]["seats"].items())
        rows.append((t["task"], t["seed"], cam_err, math.hypot(pose.x - fx["x"], pose.y - fx["y"]),
                     math.degrees(abs(wrap(pose.yaw - fx["yaw"]))), hole_err, iou, dt))
    a = np.array([r[2:] for r in rows])
    for r in rows:
        print(f"{r[0]:26s} {r[1]:5d} cam {r[2]*1e3:5.2f} mm  fixture xy {r[3]*1e3:5.1f} mm  yaw {r[4]:4.1f}°  "
              f"worst seat {r[5]*1e3:5.1f} mm  iou {r[6]:.3f}  {r[7]*1e3:.0f} ms")
    print(f"N={len(rows)}  seat err mm: median {np.median(a[:, 3])*1e3:.1f}  p90 {np.percentile(a[:, 3], 90)*1e3:.1f}  "
          f"max {a[:, 3].max()*1e3:.1f}   yaw deg: median {np.median(a[:, 2]):.2f} max {a[:, 2].max():.2f}   "
          f"time ms median {np.median(a[:, 5])*1e3:.0f}")


if __name__ == "__main__":
    main()
