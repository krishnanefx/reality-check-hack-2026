"""Write a contact sheet of augmented training images with labels drawn (sanity check for the data pipeline)."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402


def draw(img, t):
    im = (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8).copy()
    for b, l, m, k in zip(t["boxes"], t["labels"], t["masks"], t["keypoints"]):
        c = tuple(int(v) for v in np.random.default_rng(int(l)).integers(80, 255, 3))
        im[m.numpy() > 0] = (0.6 * im[m.numpy() > 0] + 0.4 * np.array(c)).astype(np.uint8)
        x0, y0, x1, y1 = (int(v) for v in b)
        cv2.rectangle(im, (x0, y0), (x1, y1), c, 1)
        cv2.putText(im, D.det.CLASSES[int(l)][:9], (x0, max(y0 - 2, 8)), 0, 0.35, c, 1)
        for u, v, f in k.numpy():
            if f > 0:
                cv2.circle(im, (int(u), int(v)), 2, (255, 255, 0), -1)
    return im


if __name__ == "__main__":
    root, out, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
    ds = D.PerceptionData(D.list_samples(root), train=True)
    ims = [draw(*ds[i * 7 % len(ds)]) for i in range(n)]
    rows = [np.concatenate(ims[i:i + 2], 1) for i in range(0, n - 1, 2)]
    cv2.imwrite(out, np.concatenate(rows, 0)[..., ::-1])
