"""Train the perception net. Single GPU, bf16 autocast, SGD + cosine, EMA weights, resumable.

    python train.py --train DIR [DIR ...] --out OUT --epochs 4 --bs 16 [--limit N] [--device cpu]
Writes OUT/ckpt.pt (resume), OUT/perception/{model.safetensors,config.json} (EMA weights, the deliverable).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402

det = D.det
LICENCES = {"architecture": "torchvision Mask R-CNN ResNet-50-FPN v2 (BSD-3-Clause)", "init_weights": "torchvision MaskRCNN_ResNet50_FPN_V2 COCO_V1 (BSD-3-Clause; trained on COCO train2017); fine-tuned on our own simulator renders", "keypoint_and_pose_heads": "trained from scratch on our own simulator renders"}


class EMA:
    def __init__(self, model, decay=0.9995):
        self.m = copy.deepcopy(model).eval()
        for p in self.m.parameters():
            p.requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, model, it):
        d = min(self.decay, (1 + it) / (10 + it))
        for e, p in zip(self.m.state_dict().values(), model.state_dict().values()):
            if e.dtype.is_floating_point:
                e.mul_(d).add_(p.detach(), alpha=1 - d)
            else:
                e.copy_(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=4)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="use only the first N samples (debug)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--min-size", type=int, default=540)
    ap.add_argument("--max-size", type=int, default=960)
    ap.add_argument("--aug", default="v1")
    ap.add_argument("--no-coco", action="store_true")
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--max-iters", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    samples = [s for d in args.train for s in D.list_samples(d, args.limit or None)]
    ds = D.PerceptionData(samples, train=True, aug=args.aug)
    n_iter = args.max_iters or int(args.epochs * len(ds) / args.bs)
    print(f"{len(samples)} samples, {len(ds)} images, {n_iter} iterations of bs {args.bs}", flush=True)
    dev = torch.device(args.device)
    net = det.PerceptionNet({"min_size": args.min_size, "max_size": args.max_size}, coco_init=not args.no_coco).to(dev)
    ema = EMA(net)
    params = [p for p in net.parameters() if p.requires_grad]
    decay, no_decay = [p for p in params if p.ndim > 1], [p for p in params if p.ndim <= 1]
    opt = torch.optim.SGD([{"params": decay, "weight_decay": 1e-4}, {"params": no_decay, "weight_decay": 0}],
                          lr=args.lr, momentum=0.9)
    warm = min(500, n_iter // 10)
    lr_at = lambda it: args.lr * (min(1.0, (it + 1) / warm) if it < warm else 0.5 * (1 + math.cos(math.pi * (it - warm) / max(1, n_iter - warm))) * 0.98 + 0.02)  # noqa: E731
    it0 = 0
    ck = out / "ckpt.pt"
    if ck.exists():
        s = torch.load(ck, map_location=dev)
        net.load_state_dict(s["net"])
        ema.m.load_state_dict(s["ema"])
        opt.load_state_dict(s["opt"])
        it0 = s["it"]
        print(f"resumed at iteration {it0}", flush=True)

    def save(it):
        torch.save({"net": net.state_dict(), "ema": ema.m.state_dict(), "opt": opt.state_dict(), "it": it}, ck.with_suffix(".tmp"))
        os.replace(ck.with_suffix(".tmp"), ck)
        det.export_weights(ema.m, out / "perception", {"train": {"iters": it, "bs": args.bs, "samples": len(samples)}, "licences": LICENCES})

    gen = torch.Generator().manual_seed(1234 + it0)
    sampler = torch.utils.data.RandomSampler(ds, replacement=True, num_samples=(n_iter - it0) * args.bs, generator=gen)
    dl = torch.utils.data.DataLoader(ds, batch_size=args.bs, sampler=sampler, num_workers=args.workers, collate_fn=D.collate,
                                     persistent_workers=args.workers > 0, prefetch_factor=4 if args.workers else None, drop_last=True)
    net.train()
    t0, run = time.time(), {}
    for i, (imgs, tgts) in enumerate(dl):
        it = it0 + i
        for g in opt.param_groups:
            g["lr"] = lr_at(it)
        imgs = [x.to(dev, non_blocking=True) for x in imgs]
        tgts = [{k: v.to(dev, non_blocking=True) for k, v in t.items()} for t in tgts]
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            losses = net(imgs, tgts)
        loss = sum(losses.values())
        if not torch.isfinite(loss):
            print(f"non-finite loss at {it}: { {k: float(v) for k, v in losses.items()} }; skipping", flush=True)
            opt.zero_grad(set_to_none=True)
            continue
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 10.0)
        opt.step()
        ema.update(net, it)
        for k, v in losses.items():
            run[k] = 0.98 * run.get(k, float(v)) + 0.02 * float(v)
        if it % 50 == 0:
            el = time.time() - t0
            print(f"it {it}/{n_iter} lr {lr_at(it):.4f} loss {sum(run.values()):.3f} "
                  + " ".join(f"{k[5:]}={v:.3f}" for k, v in run.items()) + f" | {(i + 1) * args.bs / el:.1f} img/s", flush=True)
        if (it + 1) % args.save_every == 0:
            save(it + 1)
    save(n_iter)
    print("done", flush=True)


if __name__ == "__main__":
    main()
