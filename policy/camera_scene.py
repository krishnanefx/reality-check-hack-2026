"""Camera observations to a stable SceneState for the scripted controller."""
from __future__ import annotations

import base64
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from typing import Mapping, Protocol

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from . import controller, geometry, instruction
from .scene import PartState, SceneState

CAMERAS = ("wrist", "left", "right")
START_RETRY_FRAMES = 3
SCOPE_RETRY_FRAMES = 8
REACQUIRE_AFTER_STEPS = 8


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
            return self.scene.start(live, obs["instruction"], _wire_frame(obs["goal"], None), step=int(obs["step"]))
        return self.scene.update(live, int(obs["step"]), self.kin.fk(q))

    def commit_plan(self, part: str | None = None) -> None:
        self.scene.commit_plan(part)

    def finish_goal(self) -> None:
        self.scene.finish_goal()


class CameraScene:
    def __init__(self, arm_model, detector: Detector, sigma: float = 2., min_conf: float = .2) -> None:
        self.arm_model, self.detector, self.sigma, self.min_conf = arm_model, detector, sigma, min_conf
        self.current: SceneState | None = None
        self.plan: instruction.TaskPlan | None = None
        self.side_cameras = {}
        self.wrist = geometry.WristCameraModel(arm_model)
        self.hand_anchor: tuple | None = None
        self.last_seen: dict[str, int] = {}
        self.plan_committed = False
        self.active_part: str | None = None

    def _estimate(self, detections, joints):
        est = geometry.Estimator(self.arm_model)
        if joints is not None:
            est.add_wrist(detections.get("wrist", []), joints, self.sigma)
            for name in CAMERAS[1:]:
                est.add_side(name, detections.get(name, []), self.sigma)
        else:
            for name, cam in self.side_cameras.items():
                est.add_view(geometry.View(name, cam, detections.get(name, []), True, 1.5 * self.sigma))
        result = est.estimate()
        return result, est.scene_state(result, min_conf=self.min_conf)

    def _set_side_cameras(self, estimate) -> None:
        self.side_cameras = {name: estimate.cams[i] for i, name in enumerate(CAMERAS) if name != "wrist"}

    def _plan(self, scene: SceneState) -> None:
        self.plan = instruction.understand(self.text, list(scene.parts.values()), scene.seats,
                                          goal_parts=self.goal_parts, partial_scene=True)
        scene.extra["scope_open"] = bool(self.plan.scope_kinds) and not self.plan_committed
        scene.extra["plan_ordered"] = self.plan.ordered
        scene.goals = [] if self.plan.ordered and self.plan.missing_parts else self.plan.goals
        scene.extra["plan_pending"] = not self.plan_committed and (not scene.goals or self.plan.missing_parts)

    def _opening_deadline(self, scene: SceneState) -> None:
        if scene.extra["scope_open"] and self.plan.missing_parts:
            frames = SCOPE_RETRY_FRAMES
        elif not scene.goals or self.plan.missing_parts or not scene.extra["fixture_ok"] or self.plan.scope_scan:
            frames = START_RETRY_FRAMES
        else:
            frames = 0
        remaining = frames - self.opening_frames
        scene.extra["retry_until"] = scene.step + remaining if remaining > 0 else 0

    def _fit_goal(self) -> None:
        if self.goal_detections is not None:
            _, goal = self._estimate(self.goal_detections, None)
            self.goal_parts = list(goal.parts.values())

    def commit_plan(self, part: str | None = None) -> None:
        if self.current is not None and self.current.extra["plan_pending"]:
            self.active_part = part
            return
        self.plan_committed = True
        if self.current is not None:
            self.current.extra["scope_open"] = False

    def finish_goal(self) -> None:
        self.active_part = None

    def start(self, frame: CameraFrame, text: str, goal: CameraFrame | None = None, *, step: int = 0) -> SceneState:
        if frame.joints is None:
            raise ValueError("start frame needs observed joints for wrist calibration")
        estimate, scene = self._estimate(self.detector.detect(frame), frame.joints)
        self._set_side_cameras(estimate)
        self.text = text
        self.opening_frames = 0
        self.plan_committed = False
        self.active_part = None
        self.goal_detections = None if goal is None else self.detector.detect(goal)
        self.goal_parts = None
        self._fit_goal()
        scene.step = step
        scene.extra["scope_confirm_until"] = step + START_RETRY_FRAMES
        self._plan(scene)
        self._opening_deadline(scene)
        self.current = scene
        self.hand_anchor = None
        self.last_seen = {name: step for name in scene.parts}
        return scene

    def _scope_evidence(self, scene: SceneState, detections, kinds: frozenset[str]) -> bool:
        by_shape = Counter(p.spec.shape for p in scene.parts.values())
        known = {p.spec.part_id for p in scene.parts.values()}
        excess, novel = Counter(), Counter()
        for ds in detections.values():
            classes = [d.cls for d in ds if d.cls in geometry.KIT and d.conf >= .3 and d.kps
                       and ("any" in kinds or geometry.KIT[d.cls].shape in kinds)]
            counts = Counter(geometry.KIT[cls].shape for cls in classes)
            excess.update({shape for shape, count in counts.items() if count > by_shape[shape]})
            novel.update(set(classes) - known)
        return any(count >= 2 for count in (*excess.values(), *novel.values()))

    def _refresh_initial_scene(self, scene: SceneState, detections, joints, step: int,
                               opening: bool, discover: frozenset[str]) -> SceneState:
        estimate, latest = self._estimate(detections, joints)
        upgraded = (estimate.wrist_fixture_ok and not scene.extra["wrist_fixture_ok"]
                    or estimate.fixture_ok and not scene.extra["fixture_ok"])
        if upgraded:
            self._set_side_cameras(estimate)
            self._fit_goal()
            scene = SceneState(dict(scene.parts), latest.seats, scene.goals, scene.step,
                               {**scene.extra, **{k: latest.extra[k] for k in
                                  ("fixture_ok", "wrist_fixture_ok", "fixture_inliers", "side")}})
        if not (opening or discover):
            return scene
        parts = dict(scene.parts)
        confidence = dict(scene.extra["conf"])
        multiview = {p.name for p in estimate.parts if p.n_views >= 2}
        for p in latest.parts.values():
            if not opening and (p.name not in multiview or
                                not ({"any", p.spec.shape} & discover)):
                continue
            near = [old for old in parts.values() if old.spec.shape == p.spec.shape
                    and np.linalg.norm(old.pos - p.pos) < .04]
            if near:
                prev = min(near, key=lambda old: np.linalg.norm(old.pos - p.pos))
                if (prev.name == self.active_part or p.spec == prev.spec
                        or latest.extra["conf"][p.name] <= confidence.get(prev.name, 0.)):
                    continue
                del parts[prev.name]
                confidence.pop(prev.name, None)
            k = 0
            while (name := f"{p.spec.part_id}#{k}") in self.last_seen:
                k += 1
            parts[name] = PartState(name, p.spec, p.pos, p.R)
            confidence[name] = latest.extra["conf"][p.name]
            self.last_seen[name] = step
        scene = SceneState(parts, scene.seats, scene.goals, scene.step, {**scene.extra, "conf": confidence})
        if upgraded or parts.keys() != self.current.parts.keys():
            self._plan(scene)
        return scene

    def _reacquire(self, part: PartState, views) -> geometry.PartFit | None:
        # Seed the fit from the intersection of two independently observed centre rays.
        def centre_ray(view):
            cam, d, _ = view
            ray = cam.rays(np.array([d.kps["centre"][:2]]))[0]
            return ray / np.linalg.norm(ray)

        fits = []
        for a, b in combinations(views, 2):
            ca, da, _ = a
            cb, db, _ = b
            if ca is cb:
                continue
            ra, rb = centre_ray(a), centre_ray(b)
            if np.linalg.norm(np.cross(ra, rb)) < .15:
                continue
            depths = np.linalg.lstsq(np.column_stack((ra, -rb)), cb.pos - ca.pos, rcond=None)[0]
            pa, pb = ca.pos + depths[0] * ra, cb.pos + depths[1] * rb
            pos = (pa + pb) / 2
            if min(depths) <= 0 or np.linalg.norm(pa - pb) > .025 or not -.01 <= pos[2] <= .7:
                continue
            pair = [a, b]
            for cam, options in self._group_views(views).items():
                if cam in (id(ca), id(cb)):
                    continue
                supporting = [v for v in options if geometry.ray_point_distance(v[0], v[1].kps["centre"][:2], pos) < .018]
                if len(supporting) == 1:
                    pair.extend(supporting)
            fit = geometry.update_part(part, (pos, part.R), pair)
            if (fit is not None and fit.n_obs >= 4 and fit.n_views >= 2 and fit.rms_px < 4.
                    and np.linalg.norm(fit.pos - pos) < .04):
                fits.append(fit)
        if not fits:
            return None
        best = min(fits, key=lambda f: (-f.n_views, f.cost / f.n_obs))
        if any(f.n_views == best.n_views and np.linalg.norm(f.pos - best.pos) > .05 for f in fits):
            return None  # ambiguous identity; wait for another observation
        return best

    @staticmethod
    def _group_views(views):
        grouped = {}
        for view in views:
            grouped.setdefault(id(view[0]), []).append(view)
        return grouped

    def update(self, frame: CameraFrame, step: int, hand: tuple | None = None) -> SceneState:
        if self.current is None:
            raise RuntimeError("start an episode before updating its scene")
        if frame.joints is None:
            raise ValueError("live frame needs observed joints for wrist calibration")
        scene = self.current
        detections = self.detector.detect(frame)
        fx_views = {name for name, ds in detections.items() if any(d.cls == "fixture" for d in ds)}
        opening = scene.step < scene.extra["retry_until"]
        kinds = frozenset({"any"}) if scene.extra["plan_pending"] else (
            self.plan.scope_kinds if scene.extra["scope_open"] else frozenset())
        discover = kinds if kinds and not opening and self._scope_evidence(scene, detections, kinds) else frozenset()
        if (opening or discover
                or (not scene.extra["wrist_fixture_ok"]
                    and ("wrist" in fx_views or (not scene.extra["fixture_ok"] and {"left", "right"} <= fx_views)))):
            scene = self._refresh_initial_scene(scene, detections, frame.joints, step, opening, discover)
        cams = {"wrist": self.wrist.at(frame.joints), **self.side_cameras}
        tracked = list(scene.parts.values())
        # Use the last observed pose for stationary parts. The hand-relative pose is only a
        # search prior, and must be supported by pixel observations to update a part.
        seeds = [(p.pos, p.R) for p in tracked]
        if hand is not None and self.hand_anchor is not None:
            old_pos, old_R, name = self.hand_anchor
            pos, R = hand
            i = next((i for i, p in enumerate(tracked) if p.name == name), None)
            if i is not None:
                turn = R @ old_R.T
                seeds[i] = (pos + turn @ (tracked[i].pos - old_pos), turn @ tracked[i].R)
            else:
                self.hand_anchor = None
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
        used = set()
        for p, seed, obs in zip(tracked, seeds, views):
            fit = geometry.update_part(p, seed, obs)
            if fit is not None:
                parts[p.name] = PartState(p.name, p.spec, fit.pos, fit.R)
                observed.add(p.name)
                used.update(id(d) for _, d, _ in obs)
        for p in tracked:
            if p.name in observed or step - self.last_seen[p.name] < REACQUIRE_AFTER_STEPS:
                continue
            if any(other.name != p.name and other.spec == p.spec and other.name not in observed for other in tracked):
                continue  # two missing same-class parts cannot be identified by geometry alone
            candidates = [(cam, d, self.sigma * (1. if name == "wrist" else 1.5))
                          for name, cam in cams.items() for d in detections.get(name, [])
                          if d.cls == p.spec.part_id and d.conf >= .3 and
                          d.kps.get("centre", (0, 0, 0))[2] >= .4 and id(d) not in used]
            fit = self._reacquire(p, candidates)
            if fit is not None:
                parts[p.name] = PartState(p.name, p.spec, fit.pos, fit.R)
                observed.add(p.name)
        for name in observed:
            self.last_seen[name] = step
        if hand is not None:
            near = [p for p in parts.values() if p.name in observed and np.linalg.norm(p.pos - hand[0]) < .085]
            if near:
                name = min(near, key=lambda p: np.linalg.norm(p.pos - hand[0])).name
                self.hand_anchor = (*hand, name)
            elif self.hand_anchor is not None and self.hand_anchor[2] in observed:
                self.hand_anchor = None
        self.current = SceneState(parts, scene.seats, scene.goals, step, {**scene.extra, "observed": sorted(observed)})
        self.opening_frames += 1
        self._opening_deadline(self.current)
        return self.current
