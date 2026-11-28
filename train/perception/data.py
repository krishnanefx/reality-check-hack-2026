"""Dataset + augmentation for the perception model. One item = one camera image of one sample.

Reads the folders written by tools/gen_dataset.py: <cam>.jpg, <cam>_seg.png (0 bg, 1 robot, 2 fixture, 3+ parts),
labels.json. Augmentation (train only): random scale/rotate/shift (labels warped with the image), colour tint,
brightness/contrast/gamma/saturation/hue, lighting gradient and vignette, blur (gaussian, motion, low-res), noise,
cutout, JPEG re-compression. The policy sees real PLA parts in real light, so the photometric side is wide on
purpose.
"""
from __future__ import annotations

import importlib.util
import json
import math
import random
from pathlib import Path

import cv2
import numpy as np
import torch

_spec = importlib.util.spec_from_file_location("rc_detector", Path(__file__).resolve().parents[2] / "policy" / "detector.py")
det = importlib.util.module_from_spec(_spec)
import sys  # noqa: E402

sys.modules["rc_detector"] = det
_spec.loader.exec_module(det)

CAMS = ("wrist", "left", "right")
W, H = 640, 360
MIN_PIXELS = 12
cv2.setNumThreads(1)


def list_samples(root: str | Path, limit: int | None = None) -> list[Path]:
    root = Path(root)
    out = sorted(p for p in root.iterdir() if (p / "labels.json").exists())
    return out[:limit] if limit else out


# ---------------------------------------------------------------------------------------------- augmentation
def random_affine(rng: random.Random, strength: float = 1.0):
    s = math.exp(rng.uniform(math.log(0.8), math.log(1.35)) * strength)
    a = math.radians(rng.uniform(-5, 5) * strength)
    tx, ty = rng.uniform(-0.12, 0.12) * W * strength, rng.uniform(-0.12, 0.12) * H * strength
    c, sn = math.cos(a) * s, math.sin(a) * s
    cx, cy = W / 2, H / 2
    return np.array([[c, -sn, cx - c * cx + sn * cy + tx], [sn, c, cy - sn * cx - c * cy + ty]], np.float32)


def photometric(img: np.ndarray, rng: random.Random, nrng: np.random.Generator) -> np.ndarray:
    x = img.astype(np.float32) / 255.0
    if rng.random() < 0.8:  # tint: per-channel gain
        g = nrng.normal(1.0, 0.07, 3).astype(np.float32) * (1 + rng.uniform(-0.08, 0.08))
        x = x * g
    if rng.random() < 0.35:  # stronger colour cast (coloured light, white-balance)
        x = x * nrng.uniform(0.7, 1.3, 3).astype(np.float32)
    if rng.random() < 0.5:  # saturation / hue
        hsv = cv2.cvtColor(np.clip(x, 0, 1), cv2.COLOR_RGB2HSV)
        r = rng.random()
        sat = rng.uniform(0.0, 0.4) if r < 0.2 else rng.uniform(0.6, 1.4)  # 20%: nearly grey (PLA parts, real room)
        hsv[..., 1] = np.clip(hsv[..., 1] * sat, 0, 1)
        if rng.random() < 0.3:
            hsv[..., 0] = (hsv[..., 0] + rng.uniform(-12, 12)) % 360
        x = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    if rng.random() < 0.8:  # exposure, contrast, gamma
        x = x * math.exp(rng.uniform(math.log(0.55), math.log(1.6)))
        c = rng.uniform(0.65, 1.4)
        x = (x - x.mean()) * c + x.mean()
        x = np.clip(x, 0, 1) ** math.exp(rng.uniform(math.log(0.6), math.log(1.6)))
    if rng.random() < 0.5:  # lighting gradient / vignette
        ang = rng.uniform(0, 2 * math.pi)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        ramp = ((xx / W - 0.5) * math.cos(ang) + (yy / H - 0.5) * math.sin(ang))
        x = x * (1 + ramp * rng.uniform(0.2, 0.9))[..., None]
        if rng.random() < 0.5:
            r2 = ((xx / W - 0.5) ** 2 + (yy / H - 0.5) ** 2)
            x = x * (1 - rng.uniform(0.1, 0.5) * r2 * 2)[..., None]
    x = np.clip(x, 0, 1)
    r = rng.random()
    if r < 0.3:
        k = rng.choice([3, 5, 7])
        x = cv2.GaussianBlur(x, (k, k), rng.uniform(0.4, 1.8))
    elif r < 0.42:  # motion blur
        k = rng.choice([5, 7, 9])
        ker = np.zeros((k, k), np.float32)
        ker[k // 2, :] = 1 / k
        m = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), rng.uniform(0, 180), 1)
        ker = cv2.warpAffine(ker, m, (k, k))
        x = cv2.filter2D(x, -1, ker / max(float(ker.sum()), 1e-6))
    elif r < 0.55:  # low resolution then back up
        f = rng.uniform(0.4, 0.8)
        x = cv2.resize(cv2.resize(x, (int(W * f), int(H * f)), interpolation=cv2.INTER_AREA), (W, H))
    if rng.random() < 0.6:
        sig = rng.uniform(0.005, 0.04)
        x = x + nrng.normal(0, sig, x.shape).astype(np.float32) * (0.5 + x)  # signal-dependent-ish noise
    x = (np.clip(x, 0, 1) * 255).astype(np.uint8)
    if rng.random() < 0.7:
        ok, buf = cv2.imencode(".jpg", x[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, rng.randint(25, 95)])
        x = cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1]
    return np.ascontiguousarray(x)


# ---------------------------------------------------------------------------------------------- dataset
class PerceptionData(torch.utils.data.Dataset):
    def __init__(self, samples: list[Path], train: bool, cams=CAMS, seed: int = 0, aug_strength: float = 1.0, aug: str = "v1") -> None:
        self.aug = aug
        self.items = [(s, c) for s in samples for c in cams]
        self.train, self.seed, self.strength = train, seed, aug_strength

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        sdir, cam = self.items[i]
        rng = random.Random(hash((self.seed, i, torch.initial_seed())) if self.train else i)
        nrng = np.random.default_rng(rng.getrandbits(32))
        img = cv2.imread(str(sdir / f"{cam}.jpg"), cv2.IMREAD_COLOR)[..., ::-1]
        seg = cv2.imread(str(sdir / f"{cam}_seg.png"), cv2.IMREAD_UNCHANGED)
        lab = json.loads((sdir / "labels.json").read_text())
        M = None
        if self.train:
            if rng.random() < 0.85:
                M = random_affine(rng, self.strength)
                fill = tuple(int(v) for v in nrng.integers(60, 200, 3))
                img = cv2.warpAffine(np.ascontiguousarray(img), M, (W, H), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=fill)
                seg = cv2.warpAffine(seg, M, (W, H), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            cut = []
            for _ in range(rng.choice([0, 0, 0, 1, 2, 3]) if rng.random() < 0.4 else 0):
                w, h = int(W * rng.uniform(0.03, 0.15)), int(H * rng.uniform(0.03, 0.2))
                x0, y0 = rng.randrange(0, W - w), rng.randrange(0, H - h)
                cut.append((x0, y0, x0 + w, y0 + h))
            img = np.ascontiguousarray(img)
            for x0, y0, x1, y1 in cut:
                img[y0:y1, x0:x1] = nrng.integers(0, 255, 3) if rng.random() < 0.5 else nrng.integers(0, 255, (y1 - y0, x1 - x0, 3))
                seg[y0:y1, x0:x1] = 0
            if rng.random() < 0.6:  # real parts are grey/white PLA: recolour part pixels (not the fixture, not the robot)
                pm = seg >= 3
                x = img.astype(np.float32)
                lum = (x @ np.array([0.3, 0.59, 0.11], np.float32))[..., None]
                grey = np.repeat(lum, 3, 2) * nrng.uniform(0.85, 1.15, 3).astype(np.float32) * rng.uniform(0.8, 1.25)
                a = rng.uniform(0.5, 1.0) if rng.random() < 0.8 else rng.uniform(0, 0.4)
                x = np.where(pm[..., None], a * grey + (1 - a) * x, x)
                img = np.ascontiguousarray(np.clip(x, 0, 255).astype(np.uint8))
            if self.aug == "v2":  # widened with the measured sim-to-real gap (docs/REAL_CHECK.md): pale fixture, brighter, side-cam contrast
                x = img.astype(np.float32)
                if rng.random() < 0.6:  # desaturate / whiten the fixture (real median saturation 69-130 vs sim 160-180 of 255)
                    fm = (seg == 2)[..., None]
                    lum = (x @ np.array([0.3, 0.59, 0.11], np.float32))[..., None]
                    a = rng.uniform(0.2, 0.75)
                    tgt = lum * np.array([1, 1, 1], np.float32) + rng.uniform(0, 50)  # greyer and lighter
                    x = np.where(fm, a * tgt + (1 - a) * x, x)
                if rng.random() < 0.4:  # whole-image desaturation
                    lum = (x @ np.array([0.3, 0.59, 0.11], np.float32))[..., None]
                    a = rng.uniform(0.15, 0.7)
                    x = a * lum + (1 - a) * x
                if rng.random() < 0.6:  # real frames are brighter (+0..+36 luma) and, on the side cameras, higher contrast
                    x = x + rng.uniform(0, 40)
                    if cam != "wrist" or rng.random() < 0.3:
                        c = rng.uniform(1.0, 1.9)
                        x = (x - x.mean()) * c + x.mean()
                img = np.ascontiguousarray(np.clip(x, 0, 255).astype(np.uint8))
            if self.aug == "v2" and rng.random() < 0.1:
                pass  # a clean (photometrically untouched) view stays in the mix
            else:
                img = photometric(img, rng, nrng)
        else:
            cut = []
            img = np.ascontiguousarray(img)
        target = self.build_target(lab, cam, seg, M, cut)
        t = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        return t, target

    @staticmethod
    def build_target(lab: dict, cam: str, seg: np.ndarray, M, cut) -> dict:
        boxes, labels, masks, kps, poses, ids = [], [], [], [], [], []
        per = lab["cameras"][cam]["instances"]
        for ins in lab["instances"]:
            e = per[str(ins["id"])]
            m = seg == ins["id"]
            n = int(m.sum())
            if n < MIN_PIXELS:
                continue
            ys, xs = np.nonzero(m)
            boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
            labels.append(det.CLASS_ID[ins["class"]])
            masks.append(m)
            poses.append(det.POSE_ID.get(ins.get("pose_label"), -1))
            k = np.zeros((len(det.KEYPOINTS), 3), np.float32)
            for name, (u, v, vis) in (e.get("keypoints") or {}).items():
                if vis < 0 or name not in det.KP_ID:
                    continue
                if M is not None:
                    u, v = M @ np.array([u - 0.5, v - 0.5, 1.0]) + 0.5
                if not (0 <= u < W and 0 <= v < H) or any(x0 <= u < x1 and y0 <= v < y1 for x0, y0, x1, y1 in cut):
                    continue
                k[det.KP_ID[name]] = (u, v, 1.0)
            kps.append(k)
            ids.append(ins["id"])
        f = lambda a, shape, dt: (torch.as_tensor(np.array(a), dtype=dt) if len(a) else torch.zeros(shape, dtype=dt))  # noqa: E731
        return {"boxes": f(boxes, (0, 4), torch.float32), "labels": f(labels, (0,), torch.int64),
                "masks": f(masks, (0, H, W), torch.uint8), "keypoints": f(kps, (0, len(det.KEYPOINTS), 3), torch.float32),
                "poses": f(poses, (0,), torch.int64), "ids": f(ids, (0,), torch.int64)}


def collate(b):
    return [x[0] for x in b], [x[1] for x in b]
