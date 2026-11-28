"""Evaluate policy/geometry.py on the perception dataset's ground-truth 2D labels, with detector-like corruption.

    .venv/bin/python tools/eval_geometry.py DATA_DIR --weights WEIGHTS_DIR [--levels clean,mild,medium,severe]
        [--configs start_wrist,start,start+1,start+all] [--max-scenes N] [--tasks a,b] [--seed 0]

A scene = one (task, profile, seed) episode; its `start` frame and `look` frames share the same table. Per config
the estimator gets the listed frames' three cameras (the wrist pose from joint_pos through arm.mjb, the tripod
cameras from their nominal pose only). Errors are against the true 3D poses in labels.json.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import mujoco
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from policy import geometry as G  # noqa: E402
from policy.fixture_geom import FixturePose, seats_for  # noqa: E402
from policy.perception import KIT  # noqa: E402

CAMS = ("wrist", "left", "right")
LEVELS = {  # sigma px, kp drop, det miss, class swap, label error, outlier kp, false dets per image
    "clean": dict(sigma=0.5, drop=0.0, miss=0.0, swap=0.0, label=0.0, outlier=0.0, fp=0.0),
    "mild": dict(sigma=1.0, drop=0.05, miss=0.02, swap=0.0, label=0.01, outlier=0.01, fp=0.1),
    "medium": dict(sigma=2.0, drop=0.10, miss=0.05, swap=0.03, label=0.03, outlier=0.03, fp=0.3),
    "severe": dict(sigma=3.0, drop=0.20, miss=0.10, swap=0.06, label=0.08, outlier=0.06, fp=1.0),
}
SIZE_ORDER = {s: sorted([k for k, v in KIT.items() if v.shape == s], key=lambda k: G.size_of(KIT[k]))
              for s in ("bolt", "nut", "washer")}
ALL_LABELS = G.LABELS


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


# ---------------------------------------------------------------------------------------------- data
def load_scenes(root: Path, tasks=None, max_scenes=None, profiles=None) -> dict:
    scenes: dict = defaultdict(lambda: {"start": None, "look": []})
    for lj in sorted(root.glob("*/labels.json")):
        try:
            lab = json.loads(lj.read_text())
        except Exception:  # noqa: BLE001
            continue
        lab["_dir"] = str(lj.parent)
        if lab.get("kind") not in ("start", "look"):
            continue
        key = (lab["task"], lab["profile"], lab["seed"])
        if tasks and lab["task"] not in tasks:
            continue
        if profiles and lab["profile"] not in profiles:
            continue
        if lab["kind"] == "start":
            scenes[key]["start"] = lab
        else:
            scenes[key]["look"].append(lab)
    out = {k: v for k, v in scenes.items() if v["start"] is not None}
    keys = sorted(out)
    if max_scenes:
        keys = keys[:: max(1, len(keys) // max_scenes)][:max_scenes]
    return {k: out[k] for k in keys}


_SEG: dict = {}


def seg_of(lab: dict, cam: str) -> np.ndarray:
    k = (lab["_dir"], cam)
    if k not in _SEG:
        if len(_SEG) > 64:
            _SEG.clear()
        _SEG[k] = np.asarray(Image.open(f"{lab['_dir']}/{cam}_seg.png"))
    return _SEG[k]


def corrupt_mask(m: np.ndarray, lv: dict, rng: np.random.Generator) -> np.ndarray:
    """A predicted-mask stand-in: a per-mask boundary bias (dilate/erode), blur-threshold boundary noise, 1 px shift."""
    m = m.astype(np.uint8)
    d = rng.normal(0, 0.5 * lv["sigma"])
    r = int(round(abs(d)))
    if r:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        m = cv2.dilate(m, k) if d > 0 else cv2.erode(m, k)
    b = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 0.7 + 0.3 * lv["sigma"])
    m = (b > 0.5 + rng.normal(0, 0.08)).astype(np.uint8)
    dx, dy = rng.integers(-1, 2, 2) if lv["sigma"] > 1 else (0, 0)
    return np.roll(np.roll(m, int(dy), 0), int(dx), 1).astype(bool)


USE_MASKS = False


def corrupt_dets(lab: dict, cam: str, lv: dict, rng: np.random.Generator, *,
                 segmentation: np.ndarray | None = None) -> list[G.Detection]:
    dets = []
    inst = {str(i["id"]): i for i in lab["instances"]}
    for iid, e in lab["cameras"][cam]["instances"].items():
        i = inst[iid]
        if (i["class"] != "fixture" and i["class"] not in KIT) or e["pixels"] < 25 or "keypoints" not in e:
            continue
        if rng.random() < lv["miss"]:
            continue
        kps = {}
        for k, (u, v, vis) in e["keypoints"].items():
            if vis != 1 or rng.random() < lv["drop"]:
                continue
            if rng.random() < lv["outlier"]:
                u, v = u + rng.uniform(-60, 60), v + rng.uniform(-40, 40)
            else:
                u, v = u + rng.normal(0, lv["sigma"]), v + rng.normal(0, lv["sigma"])
            kps[k] = (float(u), float(v), 1.0 if lv.get("perfect") else float(rng.uniform(0.6, 1.0)))
        if not kps:
            continue
        cls, label = i["class"], i.get("pose_label", "")
        if cls != "fixture":
            spread = lv.get("scale", 0.0)
            if spread:
                centre = np.array(kps["centre"][:2]) if "centre" in kps else np.mean([v[:2] for v in kps.values()], axis=0)
                factor = np.exp(rng.normal(0., spread))
                kps = {k: (*map(float, centre + factor * (np.array(v[:2]) - centre)), v[2]) for k, v in kps.items()}
            if rng.random() < lv["swap"]:
                order = SIZE_ORDER[KIT[cls].shape]
                j = order.index(cls) + rng.choice([-1, 1])
                cls = order[min(max(j, 0), len(order) - 1)]
            if rng.random() < lv["label"]:
                label = str(rng.choice([x for x in ALL_LABELS[KIT[cls].shape] if x != label]))
        mask = None
        if cls != "fixture" and (segmentation is not None or USE_MASKS):
            inst_mask = (seg_of(lab, cam) if segmentation is None else segmentation) == i["id"]
            mask = corrupt_mask(inst_mask, lv, rng) if lv["sigma"] else inst_mask
        dets.append(G.Detection(cls, kps, label, 1.0 if lv.get("perfect") else float(rng.uniform(0.7, 1.0)), mask))
    for _ in range(rng.poisson(lv["fp"])):
        cls = str(rng.choice(list(KIT)))
        c = np.array([rng.uniform(40, 600), rng.uniform(40, 320)])
        names = ["head", "under_head", "tip", "centre"] if KIT[cls].shape == "bolt" else ["centre", "face_a", "face_b"]
        kps = {n: (float(c[0] + rng.normal(0, 15)), float(c[1] + rng.normal(0, 15)), float(rng.uniform(0.3, 0.7)))
               for n in names}
        dets.append(G.Detection(cls, kps, str(rng.choice(ALL_LABELS[KIT[cls].shape])), float(rng.uniform(0.3, 0.7))))
    return dets


def build_estimator(wcm_model, frames: list, lv: dict, rng, use_sides=True) -> G.Estimator:
    est = G.Estimator(wcm_model)
    for lab in frames:
        for cam in CAMS:
            if cam != "wrist" and not use_sides:
                continue
            dets = corrupt_dets(lab, cam, lv, rng)
            if cam == "wrist":
                est.add_wrist(dets, lab["joint_pos"], sigma=max(lv["sigma"], 1.0))
            else:
                est.add_side(cam, dets, sigma=max(lv["sigma"], 1.0))
    return est


# ---------------------------------------------------------------------------------------------- scoring
def score_scene(est_out: G.Estimate, lab: dict, rec: dict) -> None:
    fp = lab["fixture_pose"]
    seats_t = seats_for(FixturePose(fp["x"], fp["y"], fp["yaw"]))
    seats_e = seats_for(est_out.fixture)
    for k in seats_t:
        rec["seat_mm"].append(1000 * float(np.linalg.norm(np.array(seats_t[k].xy) - np.array(seats_e[k].xy))))
    rec["fix_yaw_deg"].append(math.degrees(abs(wrap(est_out.fixture.yaw - fp["yaw"]))))
    rec["fixture_fail"].append(float(not est_out.fixture_ok))
    gts = [i for i in lab["instances"] if i.get("class") in KIT]
    ests = est_out.parts
    cost = np.full((len(gts), max(len(ests), 1)), 1e3)
    for a, g in enumerate(gts):
        for b, e in enumerate(ests):
            if KIT[g["class"]].shape == e.spec.shape:
                cost[a, b] = np.linalg.norm(np.array(g["pos"])[:2] - e.pos[:2])
    matched = {}
    if len(ests):
        ra, cb = linear_sum(cost)
        for a, b in zip(ra, cb):
            if cost[a, b] < 0.04:
                matched[a] = b
    rec["fp_parts"].append(len(ests) - len(matched))
    for a, g in enumerate(gts):
        spec = KIT[g["class"]]
        role = g.get("role", "")
        rec["n_gt"].append(1)
        if a not in matched:
            rec["missed"].append(1.0)
            rec["missed_by_role"][role].append(1.0)
            continue
        rec["missed"].append(0.0)
        rec["missed_by_role"][role].append(0.0)
        e = ests[matched[a]]
        pos, R = np.array(g["pos"]), np.array(g["R"])
        key = (spec.shape, g["pose_label"])
        rec["cls_ok"].append(float(e.spec.part_id == g["class"]))
        rec["label_ok"][key].append(float(e.label == g["pose_label"]))
        rec["stand_vs_lie"].append(float((e.label == "standing") != (g["pose_label"] == "standing")))
        rec["pos_xy_mm"][key].append(1000 * float(np.linalg.norm(pos[:2] - e.pos[:2])))
        rec["pos_z_mm"][key].append(1000 * float(abs(pos[2] - e.pos[2])))
        rec["std_mm"][key].append(e.xy_std_mm)
        rec["std_err"].append((e.xy_std_mm, 1000 * float(np.linalg.norm(pos[:2] - e.pos[:2])), len(e.views)))
        if spec.shape == "bolt":
            a_t, a_e = R[:, 0], e.R[:, 0]
            ang = math.degrees(math.acos(float(np.clip(a_t @ a_e, -1, 1))))
            rec["axis_deg"][key].append(ang)
            rec["flip"].append(float(ang > 90))
            tip_t = pos + a_t * spec.tip_x
            tip_e = e.pos + a_e * spec.tip_x
            hd_t = pos + a_t * spec.head_local_x
            hd_e = e.pos + a_e * spec.head_local_x
            rec["tip_xy_mm"][key].append(1000 * float(np.linalg.norm(tip_t[:2] - tip_e[:2])))
            rec["head_xy_mm"][key].append(1000 * float(np.linalg.norm(hd_t[:2] - hd_e[:2])))
        elif spec.shape == "nut" and g["pose_label"] == "flat" and e.label == "flat":
            d = wrap(6 * (math.atan2(R[1, 0], R[0, 0]) - math.atan2(e.R[1, 0], e.R[0, 0]))) / 6
            rec["nut_yaw_deg"].append(math.degrees(abs(d)))
            rec["yaw_std_err"].append((e.yaw_std_deg, math.degrees(abs(d))))


def linear_sum(cost):
    from scipy.optimize import linear_sum_assignment
    return linear_sum_assignment(cost)


def new_rec() -> dict:
    d = {k: [] for k in ("seat_mm", "fix_yaw_deg", "fixture_fail", "fp_parts", "n_gt", "missed", "cls_ok", "stand_vs_lie",
                         "flip", "nut_yaw_deg", "time_s", "std_err", "yaw_std_err")}
    for k in ("pos_xy_mm", "pos_z_mm", "label_ok", "axis_deg", "tip_xy_mm", "head_xy_mm", "std_mm"):
        d[k] = defaultdict(list)
    d["missed_by_role"] = defaultdict(list)
    return d


def pct(x, q):
    return float(np.percentile(x, q)) if len(x) else float("nan")


def flat(dd: dict, shapes=None, labels=None):
    out = []
    for (s, l), v in dd.items():
        if (shapes is None or s in shapes) and (labels is None or l in labels):
            out += v
    return out


def report(name: str, rec: dict) -> None:
    sm = rec["seat_mm"]
    print(f"\n=== {name}   scenes={len(rec['fix_yaw_deg'])}")
    print(f"  fixture seats mm: median {pct(sm, 50):.2f}  p90 {pct(sm, 90):.2f}  max {max(sm) if sm else float('nan'):.1f}   "
          f"yaw deg median {pct(rec['fix_yaw_deg'], 50):.2f} p90 {pct(rec['fix_yaw_deg'], 90):.2f}  fails {sum(rec['fixture_fail']):.0f}")
    print(f"  parts: n_gt {len(rec['n_gt'])}  missed {np.mean(rec['missed']) * 100:.1f}%  "
          f"(goal {np.mean(rec['missed_by_role']['goal']) * 100 if rec['missed_by_role']['goal'] else float('nan'):.1f}%  "
          f"clutter {np.mean(rec['missed_by_role']['clutter']) * 100 if rec['missed_by_role']['clutter'] else float('nan'):.1f}%)  "
          f"false parts/scene {np.mean(rec['fp_parts']):.2f}  class ok {np.mean(rec['cls_ok']) * 100:.1f}%  "
          f"standing-vs-not wrong {np.mean(rec['stand_vs_lie']) * 100:.1f}%  bolt head/tip flips {np.sum(rec['flip']):.0f}/{len(rec['flip'])}")
    print(f"  {'group':22s} {'n':>4s} {'xy med':>7s} {'p90':>6s} {'max':>6s} {'z med':>6s} {'axis med':>8s} {'p90':>6s} {'tipxy p90':>9s} {'label ok':>8s}")
    groups = sorted({k for k in rec["pos_xy_mm"]})
    for k in groups + ["nut yaw"]:
        if k == "nut yaw":
            y = rec["nut_yaw_deg"]
            if y:
                print(f"  {'nut yaw (flat) deg':22s} {len(y):4d} med {pct(y, 50):.2f}  p90 {pct(y, 90):.2f}  max {max(y):.1f}   >3deg: {np.mean(np.array(y) > 3) * 100:.0f}%")
            continue
        xy, z, ax = rec["pos_xy_mm"][k], rec["pos_z_mm"][k], rec["axis_deg"][k]
        print(f"  {k[0] + '/' + k[1]:22s} {len(xy):4d} {pct(xy, 50):7.2f} {pct(xy, 90):6.2f} {max(xy):6.1f} {pct(z, 50):6.2f} "
              f"{pct(ax, 50):8.2f} {pct(ax, 90):6.2f} {pct(rec['tip_xy_mm'][k], 90):9.2f} {np.mean(rec['label_ok'][k]) * 100:7.0f}%")
    se = np.array(rec["std_err"]) if rec["std_err"] else np.zeros((0, 3))
    if len(se):
        buckets = [(0, 1), (1, 2), (2, 4), (4, 1e9)]
        txt = "  by predicted xy std (mm): "
        for lo, hi in buckets:
            m = (se[:, 0] >= lo) & (se[:, 0] < hi)
            if m.any():
                txt += f"[{lo}-{hi if hi < 1e8 else 'inf'}) n={m.sum()} med {np.median(se[m, 1]):.2f} p90 {np.percentile(se[m, 1], 90):.2f} | "
        print(txt)
    ye = np.array(rec["yaw_std_err"]) if rec["yaw_std_err"] else np.zeros((0, 2))
    if len(ye):
        txt = "  nut yaw err by predicted yaw std (deg): "
        for lo, hi in ((0, 1.5), (1.5, 3), (3, 1e9)):
            m = (ye[:, 0] >= lo) & (ye[:, 0] < hi)
            if m.any():
                txt += f"[{lo}-{hi if hi < 1e8 else 'inf'}) n={m.sum()} med {np.median(ye[m, 1]):.2f} p90 {np.percentile(ye[m, 1], 90):.2f} | "
        print(txt)
    allxy = flat(rec["pos_xy_mm"])
    print(f"  all parts xy: median {pct(allxy, 50):.2f}  p90 {pct(allxy, 90):.2f}  >3mm {np.mean(np.array(allxy) > 3) * 100:.0f}%   "
          f"time/scene median {pct(rec['time_s'], 50):.2f}s p90 {pct(rec['time_s'], 90):.2f}s")


# ---------------------------------------------------------------------------------------------- main
def frames_for(cfg: str, sc: dict) -> tuple[list, bool]:
    s, looks = sc["start"], sorted(sc["look"], key=lambda l: l["joint_pos"])
    if cfg == "start_wrist":
        return [s], False
    if cfg == "start":
        return [s], True
    if cfg.startswith("start+") and cfg != "start+all":
        n = int(cfg.split("+")[1])
        return [s] + looks[:n], True
    if cfg == "start+all":
        return [s] + looks, True
    if cfg == "looks_wrist":
        return looks, False
    raise ValueError(cfg)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--levels", default="clean,mild,medium,severe")
    ap.add_argument("--configs", default="start_wrist,start,start+1,start+all")
    ap.add_argument("--max-scenes", type=int, default=0)
    ap.add_argument("--tasks", default="")
    ap.add_argument("--profiles", default="public,eval")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mask-sigma", type=float, default=1.5)
    ap.add_argument("--no-refine", action="store_true")
    ap.add_argument("--masks", action="store_true", help="give the estimator (corrupted GT) masks: silhouette refinement")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    model = mujoco.MjModel.from_binary_path(str(Path(args.weights) / "arm" / "arm.mjb"))
    scenes = load_scenes(Path(args.data), set(filter(None, args.tasks.split(","))), args.max_scenes or None,
                         set(args.profiles.split(",")))
    global USE_MASKS
    USE_MASKS = args.masks
    print(f"{len(scenes)} scenes from {args.data}")
    for lvl in args.levels.split(","):
        for cfg in args.configs.split(","):
            recs = {"public": new_rec(), "eval": new_rec()}
            for si, (key, sc) in enumerate(scenes.items()):
                rng = np.random.default_rng([args.seed, si, 7])
                frames, sides = frames_for(cfg, sc)
                if not frames:
                    continue
                est = build_estimator(model, frames, LEVELS[lvl], rng, sides)
                est.refine_with_parts = not args.no_refine
                est.use_masks = args.masks
                est.mask_sigma = args.mask_sigma
                t0 = time.time()
                out = est.estimate()
                dt = time.time() - t0
                rec = recs[key[1]]
                rec["time_s"].append(dt)
                score_scene(out, sc["start"], rec)
                if args.verbose:
                    print(key, f"{dt:.2f}s", out.side_info)
            for prof, rec in recs.items():
                if rec["fix_yaw_deg"]:
                    report(f"level={lvl} config={cfg} profile={prof}", rec)


if __name__ == "__main__":
    main()
