"""Camera observations to a stable SceneState for the scripted controller."""
from __future__ import annotations

import base64
from dataclasses import dataclass
from typing import Mapping, Protocol

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from . import controller, geometry, instruction
from .scene import PartState, SceneState

CAMERAS = ("wrist", "left", "right")


@dataclass
class CameraFrame:
    images: Mapping[str, np.ndarray]  # RGB, same dimensions/calibration as the policy cameras
    joints: np.ndarray | None  # absent for goal pictures


class Detector(Protocol):
    def detect(self, frame: CameraFrame) -> Mapping[str, list[geometry.Detection]]:
        """Return image-space detections by camera, never world poses or simulator IDs."""
        ...


class ImageDetectorAdapter:
    """Adapt policy.detector's RGB-to-instance API to the geometry detector protocol."""

    def __init__(self, detector) -> None:
        self.detector = detector

    def detect(self, frame: CameraFrame) -> Mapping[str, list[geometry.Detection]]:
        images = dict(frame.images)
        if frame.joints is None:
            images.pop("wrist", None)
        return {camera: [
            geometry.Detection(d["class"], d["keypoints"], d.get("pose_label") or "", d["score"], d.get("mask"))
            for d in instances
        ] for camera, instances in self.detector(images).items()}


def _wire_frame(images: Mapping[str, str], q: np.ndarray | None) -> CameraFrame:
    rgb = {}
    for camera, payload in images.items():
        if camera == "wrist" and q is None:
            continue
        encoded = np.frombuffer(base64.b64decode(payload), np.uint8)
        bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"could not decode {camera} JPEG")
        rgb[camera] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return CameraFrame(rgb, q)


class CameraObservationSource:
    """An episode-local SceneState source for the schema-v3 /act observation."""

    def __init__(self, model, tip: int, detector: Detector) -> None:
        self.scene = CameraScene(model, detector)
        self.kin = controller.Kinematics(model, tip)

    def __call__(self, obs: dict) -> SceneState:
        q = np.asarray(obs["proprio"]["joint_pos"], float)
        live = _wire_frame(obs["images"], q)
        if self.scene.current is None:
            return self.scene.start(live, obs["instruction"], _wire_frame(obs["goal"], None))
        return self.scene.update(live, int(obs["step"]), self.kin.fk(q))


class CameraScene:
    def __init__(self, arm_model, detector: Detector, sigma: float = 2., min_conf: float = .2) -> None:
        self.arm_model, self.detector, self.sigma, self.min_conf = arm_model, detector, sigma, min_conf
        self.current: SceneState | None = None
        self.plan: instruction.TaskPlan | None = None
        self.side_cameras = {}
        self.wrist = geometry.WristCameraModel(arm_model)
        self.hand_anchor: tuple | None = None

    def _estimate(self, frame: CameraFrame):
        detections = self.detector.detect(frame)
        est = geometry.Estimator(self.arm_model)
        if frame.joints is not None:
            est.add_wrist(detections.get("wrist", []), frame.joints, self.sigma)
            for name in CAMERAS[1:]:
                est.add_side(name, detections.get(name, []), self.sigma)
        else:
            for name, cam in self.side_cameras.items():
                est.add_view(geometry.View(name, cam, detections.get(name, []), True, 1.5 * self.sigma))
        result = est.estimate()
        return result, est.scene_state(result, min_conf=self.min_conf)

    def start(self, frame: CameraFrame, text: str, goal: CameraFrame | None = None) -> SceneState:
        if frame.joints is None:
            raise ValueError("start frame needs observed joints for wrist calibration")
        estimate, scene = self._estimate(frame)
        self.side_cameras = {name: estimate.cams[i] for i, name in enumerate(CAMERAS) if name != "wrist"}
        goal_parts = None
        if goal is not None:
            _, goal_scene = self._estimate(goal)
            goal_parts = list(goal_scene.parts.values())
        self.plan = instruction.understand(text, list(scene.parts.values()), scene.seats, goal_parts=goal_parts)
        scene.goals = self.plan.goals
        self.current = scene
        self.hand_anchor = None
        return scene

    def update(self, frame: CameraFrame, step: int, hand: tuple | None = None) -> SceneState:
        if self.current is None:
            raise RuntimeError("start an episode before updating its scene")
        if frame.joints is None:
            raise ValueError("live frame needs observed joints for wrist calibration")
        scene = self.current
        detections = self.detector.detect(frame)
        cams = {"wrist": self.wrist.at(frame.joints), **self.side_cameras}
        tracked = list(scene.parts.values())
        # Use the last observed pose for stationary parts. The hand-relative pose is only a
        # search prior, and must be supported by pixel observations to update a part.
        seeds = [(p.pos, p.R) for p in tracked]
        if hand is not None and self.hand_anchor is not None:
            old_pos, old_R, name = self.hand_anchor
            pos, R = hand
            i = next(i for i, p in enumerate(tracked) if p.name == name)
            turn = R @ old_R.T
            seeds[i] = (pos + turn @ (tracked[i].pos - old_pos), turn @ tracked[i].R)
        views = [[] for _ in tracked]
        for name, cam in cams.items():
            dets = [d for d in detections.get(name, []) if d.cls in geometry.KIT and d.conf >= .3]
            if not tracked or not dets:
                continue
            costs = np.full((len(tracked), len(dets)), 1e3)
            for i, (p, (pos, R)) in enumerate(zip(tracked, seeds)):
                body = geometry.bolt_body_points(p.spec) if p.spec.shape == "bolt" else geometry.nut_body_points(p.spec)
                for j, d in enumerate(dets):
                    if geometry.KIT[d.cls].shape != p.spec.shape:
                        continue
                    common = ["centre"] if "centre" in d.kps else [k for k in d.kps if k in body and k != "flat"]
                    if not common:
                        continue
                    uv = np.array([d.kps[k][:2] for k in common])
                    errors = []
                    for pp, rr in ((p.pos, p.R), (pos, R)):
                        uv_pred = cam.project(np.array([pp + rr @ body[k] for k in common]))
                        errors.append(np.linalg.norm(uv - uv_pred, axis=1).mean())
                    costs[i, j] = min(errors) + (8 if p.spec.part_id != d.cls else 0)
            for i, j in zip(*linear_sum_assignment(costs)):
                if costs[i, j] < 55.:
                    views[i].append((cam, dets[j], self.sigma * (1. if name == "wrist" else 1.5)))
        parts = dict(scene.parts)
        observed = set()
        for p, seed, obs in zip(tracked, seeds, views):
            fit = geometry.update_part(p, seed, obs)
            if fit is not None:
                parts[p.name] = PartState(p.name, p.spec, fit.pos, fit.R)
                observed.add(p.name)
        if hand is not None:
            near = [p for p in parts.values() if p.name in observed and np.linalg.norm(p.pos - hand[0]) < .085]
            if near:
                name = min(near, key=lambda p: np.linalg.norm(p.pos - hand[0])).name
                self.hand_anchor = (*hand, name)
            elif self.hand_anchor is not None and self.hand_anchor[2] in observed:
                self.hand_anchor = None
        self.current = SceneState(parts, scene.seats, scene.goals, step, {**scene.extra, "observed": sorted(observed)})
        return self.current
