"""Learned perception: three RGB camera images -> per-camera instances (class, mask, box, keypoints, pose label).

One network for all cameras: torchvision Mask R-CNN (ResNet-50-FPN v2) with an added keypoint branch (a shared set
of 22 keypoint slots; a class only uses its own) and a pose-label head on the instance boxes. This file holds the
network definition (used by train/perception/ too), the label vocabulary, and the `Detector` that loads a weights
folder and runs it. Only torch, torchvision, numpy and safetensors (all in the judged image) are used, and nothing
is downloaded: the folder holds every weight.

    det = Detector("/weights/perception")          # folder with model.safetensors + config.json
    out = det({"wrist": rgb0, "left": rgb1, "right": rgb2})   # RGB uint8 (H, W, 3) arrays
    out["wrist"][0] -> {"class": "bolt_m24x70", "score": 0.97, "bbox": [x0, y0, x1, y1], "mask": bool (H, W),
                        "keypoints": {"head": (u, v, conf), ...}, "pose_label": "lying", "pose_score": 0.9,
                        "class_scores": {"bolt_m24x70": 0.97, "bolt_m30x100": 0.2}}

Keypoint `conf` is the heatmap peak logit squashed with a sigmoid: monotone in how sure the head is, but not a
calibrated probability. Keypoints that the instance hides behind another object are still predicted (the head is
trained on them too); they are simply less accurate.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision.models.detection import maskrcnn_resnet50_fpn_v2
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.keypoint_rcnn import KeypointRCNNHeads, KeypointRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchvision.ops import MultiScaleRoIAlign, boxes as box_ops

PARTS = ["bolt_m16x50", "bolt_m24x70", "bolt_m30x100",
         "nut_m12", "nut_m16", "nut_m20", "nut_m24", "nut_m30", "nut_m36",
         "washer_m12", "washer_m16", "washer_m20", "washer_m33"]
CLASSES = ["__background__"] + PARTS + ["fixture", "robot"]  # label ids 0..15
CLASS_ID = {c: i for i, c in enumerate(CLASSES)}
POSES = ["lying", "standing", "leaning", "inverted", "flat", "on_edge"]
POSE_ID = {p: i for i, p in enumerate(POSES)}
KEYPOINTS = ["head", "under_head", "tip", "centre", "face_a", "face_b", "flat",
             "block_top0", "block_top1", "block_top2", "block_top3",
             "tray_top0", "tray_top1", "tray_top2", "tray_top3",
             "seat_tray", "seat_bore_m16", "seat_bore_m24", "seat_bore_m30",
             "seat_hex_m24", "seat_hex_m30", "seat_hex_m36"]
KP_ID = {k: i for i, k in enumerate(KEYPOINTS)}
KP_OF_CLASS = {"bolt": ["head", "under_head", "tip", "centre"],
               "nut": ["centre", "face_a", "face_b", "flat"],
               "washer": ["centre", "face_a", "face_b"],
               "fixture": KEYPOINTS[7:]}


def class_keypoints(cls: str) -> list[str]:
    return KP_OF_CLASS["fixture" if cls == "fixture" else cls.split("_")[0]] if cls != "robot" else []


DEFAULT_CFG = {"min_size": 540, "max_size": 960, "anchor_sizes": [16, 32, 64, 128, 256],
               "score_thresh": 0.3, "nms_agnostic_iou": 0.6, "max_dets": 60}


# ---------------------------------------------------------------------------------------------- network
class PerceptionNet(nn.Module):
    """Mask R-CNN + keypoint branch + pose head. Training: net(images, targets) -> loss dict; eval: -> detections."""

    def __init__(self, cfg: dict | None = None, coco_init: bool = False) -> None:
        super().__init__()
        cfg = {**DEFAULT_CFG, **(cfg or {})}
        self.cfg = cfg
        kw = dict(min_size=cfg["min_size"], max_size=cfg["max_size"], box_detections_per_img=cfg["max_dets"],
                  box_score_thresh=0.05, box_nms_thresh=0.5, rpn_pre_nms_top_n_test=1000, rpn_post_nms_top_n_test=500)
        if coco_init:  # training only: needs the torchvision COCO weights (downloaded once, then exported with the rest)
            from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights
            det = maskrcnn_resnet50_fpn_v2(weights=MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1, **kw)
        else:
            det = maskrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None, **kw)
        # Smaller anchors: parts are tiny (a far M12 nut is ~10 px at 640x360).
        det.rpn.anchor_generator = AnchorGenerator(tuple((s,) for s in cfg["anchor_sizes"]),
                                                   ((0.5, 1.0, 2.0),) * len(cfg["anchor_sizes"]))
        rh = det.roi_heads
        rh.box_predictor = FastRCNNPredictor(1024, len(CLASSES))
        rh.mask_predictor = MaskRCNNPredictor(256, 256, len(CLASSES))
        rh.keypoint_roi_pool = MultiScaleRoIAlign(["0", "1", "2", "3"], 14, 2)
        rh.keypoint_head = KeypointRCNNHeads(256, (512,) * 8)
        rh.keypoint_predictor = KeypointRCNNPredictor(512, len(KEYPOINTS))
        self.det = det
        self.pose_pool = MultiScaleRoIAlign(["0", "1", "2", "3"], 7, 2)
        self.pose_head = nn.Sequential(nn.Flatten(), nn.Linear(256 * 49, 512), nn.ReLU(True), nn.Dropout(0.1),
                                       nn.Linear(512, 256), nn.ReLU(True), nn.Linear(256, len(POSES)))

    def forward(self, images: list[torch.Tensor], targets: list[dict] | None = None):
        det = self.det
        orig = [im.shape[-2:] for im in images]
        il, targets = det.transform(images, targets)
        feats = det.backbone(il.tensors)
        props, rpn_losses = det.rpn(il, feats, targets)
        dets, roi_losses = det.roi_heads(feats, props, il.image_sizes, targets)
        if self.training:
            boxes, poses = [], []
            for t in targets:
                b = t["boxes"]
                wh = (b[:, 2:] - b[:, :2]).clamp(min=1)
                b = b + (torch.rand_like(b) - 0.5) * torch.cat([wh, wh], 1) * 0.2  # jittered GT boxes
                boxes.append(b)
                poses.append(t["poses"])
            pose_t = torch.cat(poses)
            keep = pose_t >= 0
            if keep.any():
                logits = self.pose_head(self.pose_pool(feats, boxes, il.image_sizes))
                pose_loss = F.cross_entropy(logits[keep].float(), pose_t[keep])
            else:
                pose_loss = sum(p.sum() * 0 for p in self.pose_head.parameters())
            return {**rpn_losses, **roi_losses, "loss_pose": 0.5 * pose_loss}
        boxes = [d["boxes"] for d in dets]
        if sum(len(b) for b in boxes):
            logits = self.pose_head(self.pose_pool(feats, boxes, il.image_sizes)).float().softmax(-1)
            for d, p in zip(dets, logits.split([len(b) for b in boxes])):
                d["pose_probs"] = p
        else:
            for d in dets:
                d["pose_probs"] = torch.zeros(0, len(POSES), device=d["boxes"].device)
        return det.transform.postprocess(dets, il.image_sizes, orig)


# ---------------------------------------------------------------------------------------------- inference
class Detector:
    """Loads `<dir>/model.safetensors` + `<dir>/config.json` and runs the three cameras as one batch."""

    def __init__(self, weights_dir: str | Path, device: str | None = None, score_thresh: float | None = None,
                 half: bool = True) -> None:
        from safetensors.torch import load_file

        d = Path(weights_dir)
        cfg = json.loads((d / "config.json").read_text())
        self.cfg = {**DEFAULT_CFG, **cfg.get("net", {})}
        if score_thresh is not None:
            self.cfg["score_thresh"] = score_thresh
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.net = PerceptionNet(self.cfg, coco_init=False)
        missing = self.net.load_state_dict(load_file(str(d / "model.safetensors")), strict=True)
        del missing
        self.net.to(self.device).eval()
        self.half = half and self.device.type == "cuda"
        self.net.det.roi_heads.score_thresh = min(self.cfg["score_thresh"], 0.3)

    @torch.inference_mode()
    def __call__(self, images: dict[str, np.ndarray]) -> dict[str, list[dict]]:
        cams = list(images)
        ts = [torch.from_numpy(np.ascontiguousarray(images[c])).to(self.device).permute(2, 0, 1).float() / 255
              for c in cams]
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.half):
            raw = self.net(ts)
        return {c: self._decode(r, images[c].shape[:2]) for c, r in zip(cams, raw)}

    def _decode(self, r: dict, hw) -> list[dict]:
        sc = r["scores"].float()
        keep = sc >= self.cfg["score_thresh"]
        keep &= r["labels"] != CLASS_ID["robot"]
        idx = torch.nonzero(keep)[:, 0]
        if len(idx) == 0:
            return []
        boxes, labels, scores = r["boxes"][idx].float(), r["labels"][idx], sc[idx]
        # The box head makes one detection per (object, class); keep the best class per object and remember the rest.
        order = scores.argsort(descending=True)
        boxes, labels, scores, idx = boxes[order], labels[order], scores[order], idx[order]
        iou = box_ops.box_iou(boxes, boxes)
        alive = torch.ones(len(idx), dtype=torch.bool, device=idx.device)
        out = []
        for i in range(len(idx)):
            if not alive[i]:
                continue
            group = alive & (iou[i] > self.cfg["nms_agnostic_iou"])
            alts = {}
            for j in torch.nonzero(group)[:, 0].tolist():
                alts[CLASSES[int(labels[j])]] = max(alts.get(CLASSES[int(labels[j])], 0.0), float(scores[j]))
            alive &= ~group
            k = int(idx[i])
            cls = CLASSES[int(labels[i])]
            mask = (r["masks"][k, 0] > 0.5).cpu().numpy()
            kp = {}
            for name in class_keypoints(cls):
                s = KP_ID[name]
                u, v, _ = r["keypoints"][k, s].float().tolist()
                kp[name] = (u, v, float(torch.sigmoid(r["keypoints_scores"][k, s].float() / 2 - 2)))
            pp = r["pose_probs"][k]
            pose = None
            if cls != "fixture":
                allowed = [POSE_ID[p] for p in (("lying", "standing", "leaning", "inverted") if cls.startswith("bolt")
                                                else ("flat", "on_edge"))]
                sub = pp[allowed]
                pose, pose_score = POSES[allowed[int(sub.argmax())]], float(sub.max() / sub.sum().clamp(min=1e-6))
            else:
                pose_score = 0.0
            out.append({"class": cls, "score": float(scores[i]), "bbox": [float(x) for x in boxes[i].tolist()],
                        "mask": mask, "keypoints": kp, "pose_label": pose, "pose_score": pose_score,
                        "class_scores": dict(sorted(alts.items(), key=lambda kv: -kv[1]))})
        return out


def export_weights(net: PerceptionNet, out_dir: str | Path, extra: dict | None = None) -> None:
    """Write the weights folder: model.safetensors + config.json (no pretrained download needed to load it)."""
    from safetensors.torch import save_file

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()}
    save_file(sd, str(out / "model.safetensors"))
    cfg = {"net": net.cfg, "classes": CLASSES, "poses": POSES, "keypoints": KEYPOINTS,
           "keypoints_of_class": KP_OF_CLASS, **(extra or {})}
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
