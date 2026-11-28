"""Evaluate an exported weights folder on a held-out split, through the same `Detector` the policy uses.

    python evaluate.py --weights DIR/perception --data DIR/val [--limit N] [--out metrics.json]

Matching: per image, predictions (score-sorted) are matched greedily to unmatched ground-truth instances by mask IoU
>= 0.5, whatever the class; a match with the right class is a true positive, a match with the wrong class is a
confusion (and a false positive for the predicted class, a miss for the true class). Ground truth counts only
instances with >= MIN_GT_PIXELS visible pixels. Keypoint error: matched, correct-class instances, ground-truth
keypoints marked visible (vis == 1), pixels in the 640x360 image.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402

det = D.det
MIN_GT_PIXELS = 30


class SampleSet(torch.utils.data.Dataset):
    def __init__(self, samples):
        self.ds = D.PerceptionData(samples, train=False)
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        meta = json.loads((self.samples[i] / "labels.json").read_text())
        out = []
        for c in range(3):
            img, tgt = self.ds[3 * i + c]
            out.append(((img.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8), tgt))
        return out, {k: meta.get(k) for k in ("profile", "kind", "task")}, self.samples[i].name


def mask_iou(pm: np.ndarray, gm: np.ndarray) -> np.ndarray:
    a = pm.reshape(len(pm), -1).astype(np.float32)
    b = gm.reshape(len(gm), -1).astype(np.float32)
    inter = a @ b.T
    return inter / np.maximum(a.sum(1)[:, None] + b.sum(1)[None] - inter, 1)


def run(weights, data, limit=0, workers=6, device=None, score_thresh=0.3):
    detector = det.Detector(weights, device=device, score_thresh=score_thresh)
    samples = D.list_samples(data)
    if limit:  # an even stride through the sorted list covers every task/profile/seed
        samples = samples[::max(1, len(samples) // limit)][:limit]
    dl = torch.utils.data.DataLoader(SampleSet(samples), batch_size=None, shuffle=False, num_workers=workers, prefetch_factor=4 if workers else None)
    gts, preds, kps, poses, times = [], [], [], [], []
    for n, (cams, meta, name) in enumerate(dl):
        imgs = {c: cams[k][0] for k, c in enumerate(D.CAMS)}
        if device != "cpu":
            torch.cuda.synchronize()
        t0 = time.time()
        out = detector(imgs)
        if device != "cpu":
            torch.cuda.synchronize()
        times.append(time.time() - t0)
        for k, c in enumerate(D.CAMS):
            tgt = cams[k][1]
            tag = (meta["profile"], c, meta["kind"])
            keep = [j for j in range(len(tgt["labels"])) if int(tgt["labels"][j]) != det.CLASS_ID["robot"]
                    and int(tgt["masks"][j].sum()) >= MIN_GT_PIXELS]
            gm = tgt["masks"][keep].numpy() if keep else np.zeros((0,) + imgs[c].shape[:2], np.uint8)
            P = out[c]
            matched_p, matched_g = {}, {}
            if len(P) and len(keep):
                iou = mask_iou(np.stack([p["mask"] for p in P]), gm)
                for pi in range(len(P)):  # P is score-sorted by the detector
                    cand = [(iou[pi, gi], gi) for gi in range(len(keep)) if gi not in matched_g and iou[pi, gi] >= 0.5]
                    if cand:
                        gi = max(cand)[1]
                        matched_p[pi], matched_g[gi] = gi, pi
            for gi, j in enumerate(keep):
                cls = det.CLASSES[int(tgt["labels"][j])]
                pi = matched_g.get(gi)
                gts.append((tag, cls, int(gm[gi].sum()), pi is not None, pi is not None and P[pi]["class"] == cls,
                            P[pi]["class"] if pi is not None else None))
                if pi is not None:
                    p = P[pi]
                    if p["class"] == cls:
                        for name_, (u, v, vis) in zip(det.KEYPOINTS, tgt["keypoints"][j].tolist()):
                            pass
                        gk = tgt["keypoints"][j].numpy()
                        for s, kn in enumerate(det.KEYPOINTS):
                            if kn in p["keypoints"] and gk[s, 2] > 0:
                                # flag 1 covers visible and hidden in-view keypoints; look up true vis in labels
                                err = float(np.hypot(p["keypoints"][kn][0] - gk[s, 0], p["keypoints"][kn][1] - gk[s, 1]))
                                kps.append((tag, cls, kn, err, int(tgt["ids"][j])))
                        pl = det.POSES[int(tgt["poses"][j])] if int(tgt["poses"][j]) >= 0 else None
                        if pl is not None:
                            poses.append((tag, cls, pl, p["pose_label"]))
            for pi, p in enumerate(P):
                ok = pi in matched_p and det.CLASSES[int(tgt["labels"][keep[matched_p[pi]]])] == p["class"]
                preds.append((tag, p["class"], p["score"], pi in matched_p, ok))
        if n % 200 == 0:
            print(f"{n}/{len(samples)} samples, {1000 * np.mean(times):.0f} ms per 3-camera call", flush=True)
    return gts, preds, kps, poses, times


def summarize(gts, preds, kps, poses, times, vis_lookup=None):
    def sel(rows, f):
        return [r for r in rows if f(r[0])]

    def block(f):
        g, p, k, po = sel(gts, f), sel(preds, f), sel(kps, f), sel(poses, f)
        r = {"n_gt": len(g), "recall": float(np.mean([x[4] for x in g])) if g else None,
             "detected_any_class": float(np.mean([x[3] for x in g])) if g else None,
             "precision": float(np.mean([x[4] for x in p])) if p else None, "n_pred": len(p)}
        if k:
            e = np.array([x[3] for x in k])
            r["kp_median_px"], r["kp_p90_px"], r["n_kp"] = float(np.median(e)), float(np.percentile(e, 90)), len(e)
        if po:
            r["pose_acc"], r["n_pose"] = float(np.mean([x[2] == x[3] for x in po])), len(po)
        return r

    out = {"overall": block(lambda t: True)}
    for prof in sorted({t[0][0] for t in gts}):
        out[f"profile={prof}"] = block(lambda t, prof=prof: t[0] == prof)
    for cam in D.CAMS:
        out[f"cam={cam}"] = block(lambda t, cam=cam: t[1] == cam)
    for kind in sorted({t[0][2] for t in gts}):
        out[f"kind={kind}"] = block(lambda t, kind=kind: t[2] == kind)
    for prof in sorted({t[0][0] for t in gts}):
        for cam in D.CAMS:
            out[f"profile={prof},cam={cam}"] = block(lambda t, prof=prof, cam=cam: t[0] == prof and t[1] == cam)
    # per class (recall/precision) overall and per profile
    pc = {}
    for cls in det.CLASSES[1:-1]:
        g = [x for x in gts if x[1] == cls]
        p = [x for x in preds if x[1] == cls]
        pc[cls] = {"n_gt": len(g), "recall": float(np.mean([x[4] for x in g])) if g else None,
                   "precision": float(np.mean([x[4] for x in p])) if p else None, "n_pred": len(p)}
        for prof in sorted({x[0][0] for x in gts}):
            gp = [x for x in g if x[0][0] == prof]
            pp = [x for x in p if x[0][0] == prof]
            pc[cls][f"recall_{prof}"] = float(np.mean([x[4] for x in gp])) if gp else None
            pc[cls][f"precision_{prof}"] = float(np.mean([x[4] for x in pp])) if pp else None
        ks = [x[3] for x in kps if x[1] == cls]
        if ks:
            pc[cls]["kp_median_px"], pc[cls]["kp_p90_px"] = float(np.median(ks)), float(np.percentile(ks, 90))
        ps = [x for x in poses if x[1] == cls]
        if ps:
            pc[cls]["pose_acc"] = float(np.mean([x[2] == x[3] for x in ps]))
    out["per_class"] = pc
    conf = defaultdict(Counter)
    for x in gts:
        conf[x[1]][x[5] if x[3] else "MISSED"] += 1
    out["confusion_gt_to_pred"] = {k: dict(v) for k, v in conf.items()}
    kn = defaultdict(list)
    for x in kps:
        kn[f"{x[1].split('_')[0] if x[1] != 'fixture' else 'fixture'}.{x[2]}"].append(x[3])
    out["kp_by_name"] = {k: {"median_px": float(np.median(v)), "p90_px": float(np.percentile(v, 90)), "n": len(v)} for k, v in sorted(kn.items())}
    pconf = defaultdict(Counter)
    for x in poses:
        pconf[x[2]][x[3]] += 1
    out["pose_confusion"] = {k: dict(v) for k, v in pconf.items()}
    # size breakdown of misses
    bins = [(30, 100), (100, 300), (300, 1000), (1000, 10 ** 9)]
    out["recall_by_gt_pixels"] = {f"{a}-{b if b < 10 ** 9 else 'inf'}": {"n": len([x for x in gts if a <= x[2] < b]),
                                 "recall": float(np.mean([x[4] for x in gts if a <= x[2] < b])) if any(a <= x[2] < b for x in gts) else None}
                                 for a, b in bins}
    t = np.array(times[1:] or times)
    out["time_ms_per_3cam_call"] = {"mean": float(1000 * t.mean()), "p90": float(1000 * np.percentile(t, 90))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default=None)
    ap.add_argument("--score-thresh", type=float, default=0.3)
    a = ap.parse_args()
    res = summarize(*run(a.weights, a.data, a.limit, a.workers, a.device, a.score_thresh))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        if isinstance(v, dict) and "recall" in v:
            print(k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()})
    print("time", res["time_ms_per_3cam_call"])


if __name__ == "__main__":
    main()
