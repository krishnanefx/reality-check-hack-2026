"""Offline checks run INSIDE the judged policy image (see run.sh). Prints one JSON object.

    python3 tools/image_dryrun/checks.py --sample /data/sample   # run from the repo root, inside the image
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

RENDER_CHILD = r"""
import json, os, statistics, sys, time
out = {"MUJOCO_GL": os.environ.get("MUJOCO_GL")}
try:
    import mujoco
    m = mujoco.MjModel.from_binary_path(sys.argv[1])
    d = mujoco.MjData(m)
    d.qpos[:6] = json.loads(sys.argv[3])
    mujoco.mj_forward(m, d)
    t = time.perf_counter(); r = mujoco.Renderer(m, height=360, width=640); out["context_s"] = time.perf_counter() - t
    out["gl_vendor_renderer"] = None
    try:
        from OpenGL import GL
        out["gl_vendor_renderer"] = f"{GL.glGetString(GL.GL_VENDOR).decode()} / {GL.glGetString(GL.GL_RENDERER).decode()}"
    except Exception as e:
        out["gl_vendor_renderer"] = f"unavailable: {type(e).__name__}"
    times = []
    for i in range(int(sys.argv[2]) + 3):
        t = time.perf_counter(); r.update_scene(d, camera="wrist"); px = r.render(); dt = time.perf_counter() - t
        if i >= 3:
            times.append(dt)
    times.sort()
    r.update_scene(d)  # free camera, to show the arm itself renders
    free = r.render()
    out.update(ok=True, shape=list(px.shape), wrist_mean_pixel=float(px.mean()),
               free_cam_mean_pixel=float(free.mean()), free_cam_pixel_std=float(free.std()), n=len(times),
               render_ms_median=1000 * statistics.median(times), render_ms_min=1000 * times[0],
               render_ms_max=1000 * times[-1])
except BaseException as e:
    out.update(ok=False, error=f"{type(e).__name__}: {e}")
print(json.dumps(out))
"""


def check_mujoco_load(mjb: Path) -> dict:
    import mujoco
    t = time.perf_counter()
    m = mujoco.MjModel.from_binary_path(str(mjb))
    dt = time.perf_counter() - t
    return {"ok": True, "mujoco_version": mujoco.__version__, "load_s": dt, "nbody": m.nbody, "njnt": m.njnt,
            "ncam": m.ncam, "has_wrist_camera": m.camera("wrist").id >= 0}


def check_render(mjb: Path, backend: str, n: int) -> dict:
    env = dict(os.environ, MUJOCO_GL=backend)
    if backend == "osmesa":
        env["PYOPENGL_PLATFORM"] = "osmesa"
    elif backend == "egl":
        env["PYOPENGL_PLATFORM"] = "egl"
    home_q = json.loads((ROOT / "policy" / "cell_cameras.json").read_text())["home_q"]
    p = subprocess.run([sys.executable, "-c", RENDER_CHILD, str(mjb), str(n), json.dumps(home_q[:6])], env=env, capture_output=True,
                       text=True, timeout=600)
    lines = [ln for ln in p.stdout.splitlines() if ln.startswith("{")]
    if lines:
        return json.loads(lines[-1])
    return {"MUJOCO_GL": backend, "ok": False, "error": (p.stderr or p.stdout).strip()[-600:]}


def check_imports() -> dict:
    out = {}
    for name in ("torchvision", "cv2", "scipy", "timm"):
        t = time.perf_counter()
        try:
            mod = __import__(name)
            out[name] = {"ok": True, "version": getattr(mod, "__version__", "?"), "import_s": time.perf_counter() - t}
        except BaseException as e:
            out[name] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    return out


def check_fit_fixture(sample: Path, mjb: Path, n: int) -> dict:
    import math

    import cv2
    import mujoco

    sys.path.insert(0, str(ROOT))
    from policy.perception import WristCameraModel, fit_fixture

    wcm = WristCameraModel(mujoco.MjModel.from_binary_path(str(mjb)))
    dirs = sorted(p.parent for p in (sample / "sim_frames").glob("*/wrist.jpg"))[:n]
    rows = []
    for d in dirs:
        lab = json.loads((d / "labels.json").read_text())
        img = cv2.cvtColor(cv2.imread(str(d / "wrist.jpg")), cv2.COLOR_BGR2RGB)
        cam = wcm.at(lab["joint_pos"])
        t = time.perf_counter()
        pose, iou = fit_fixture(img, cam)
        dt = time.perf_counter() - t
        fp = lab["fixture_pose"]
        dyaw = (pose.yaw - fp["yaw"] + math.pi) % (2 * math.pi) - math.pi
        rows.append({"sample": d.name, "fit_s": dt, "iou": iou,
                     "err_mm": 1000 * math.hypot(pose.x - fp["x"], pose.y - fp["y"]),
                     "err_yaw_deg": math.degrees(dyaw)})
    ts = [r["fit_s"] for r in rows]
    return {"n": len(rows), "total_s": sum(ts), "median_s": statistics.median(ts), "min_s": min(ts),
            "max_s": max(ts), "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default="/data/sample")
    ap.add_argument("--renders", type=int, default=50)
    ap.add_argument("--fits", type=int, default=10)
    a = ap.parse_args()
    sample = Path(a.sample)
    mjb = sample / "arm" / "arm.mjb"
    res = {"python": sys.version.split()[0], "machine": platform.machine(), "cpus": os.cpu_count(),
           "env": {k: os.environ.get(k) for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "MUJOCO_GL",
                                                  "PYOPENGL_PLATFORM", "NVIDIA_VISIBLE_DEVICES")}}
    try:
        import socket
        socket.create_connection(("huggingface.co", 443), timeout=3).close()
        res["network"] = "reachable"
    except OSError as e:
        res["network"] = f"unreachable ({type(e).__name__})"
    try:
        res["mujoco_load"] = check_mujoco_load(mjb)
    except BaseException as e:
        res["mujoco_load"] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    res["render"] = {b: check_render(mjb, b, a.renders) for b in ("egl", "osmesa")}
    res["imports"] = check_imports()
    try:
        res["fit_fixture"] = check_fit_fixture(sample, mjb, a.fits)
    except BaseException as e:
        res["fit_fixture"] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
