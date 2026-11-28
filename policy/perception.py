"""Perception: camera images + joint state -> SceneState, so the controller can run without the true state.

v0 uses the wrist camera only. Its pose is exact: it is bolted to the arm, so forward kinematics on the
arm model gives it (the tripod cameras carry ±1.5 cm / ±1.5° jitter). Every part and the fixture sit on
the known table plane (z = 0), so one pixel plus a height gives a world point.

- Fixture: the cyan pixels. Fit (x, y, yaw) so the projected silhouette of the fixture's two boxes (block
  and tray) matches the cyan mask. Every seat follows from the fixture spec (`fixture_v3.json`).
- Parts: the bright, unsaturated blobs off the fixture, projected onto the table. Size and shape give the
  kit part; the principal axis gives the yaw.

Pure numpy + OpenCV + mujoco (all in the judged image).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import mujoco
import numpy as np

from .fixture_geom import BLOCK, NOMINAL_XY, NOMINAL_YAW, TRAY, FixturePose, fixture_points, seats_for  # noqa: F401
from .scene import PartSpec

W, H = 640, 360

# Kit parts (metres), from the engine's kit: shape, across_flats, thickness, hole, outer_diameter, diameter,
# length, head_height.
KIT = {
    "bolt_m16x50": PartSpec("bolt_m16x50", "bolt", 0.024, 0, 0, 0, 0.016, 0.05, 0.01),
    "bolt_m24x70": PartSpec("bolt_m24x70", "bolt", 0.036, 0, 0, 0, 0.024, 0.07, 0.015),
    "bolt_m30x100": PartSpec("bolt_m30x100", "bolt", 0.046, 0, 0, 0, 0.03, 0.1, 0.0187),
    "nut_m12": PartSpec("nut_m12", "nut", 0.018, 0.0108, 0.012),
    "nut_m16": PartSpec("nut_m16", "nut", 0.024, 0.0148, 0.016),
    "nut_m20": PartSpec("nut_m20", "nut", 0.03, 0.018, 0.02),
    "nut_m24": PartSpec("nut_m24", "nut", 0.036, 0.0215, 0.024),
    "nut_m30": PartSpec("nut_m30", "nut", 0.046, 0.0256, 0.03),
    "nut_m36": PartSpec("nut_m36", "nut", 0.055, 0.031, 0.036),
    "washer_m12": PartSpec("washer_m12", "washer", 0, 0.0025, 0.013, 0.024),
    "washer_m16": PartSpec("washer_m16", "washer", 0, 0.003, 0.017, 0.03),
    "washer_m20": PartSpec("washer_m20", "washer", 0, 0.003, 0.021, 0.037),
    "washer_m33": PartSpec("washer_m33", "washer", 0, 0.005, 0.034, 0.06),
}


# ---------------------------------------------------------------------------------------------- camera
@dataclass
class Camera:
    pos: np.ndarray  # world
    R: np.ndarray  # columns: camera x (right), y (up), z (backward; it looks along -z), world frame
    fovy: float  # degrees

    @property
    def f(self) -> float:
        return 0.5 * H / math.tan(math.radians(self.fovy) / 2)

    def project(self, pts: np.ndarray) -> np.ndarray:
        """World points (N, 3) -> pixel coords (N, 2), u right, v down (pixel centres at +0.5)."""
        c = (np.asarray(pts, float) - self.pos) @ self.R  # camera frame
        z = -c[:, 2]
        return np.stack([W / 2 + self.f * c[:, 0] / z, H / 2 - self.f * c[:, 1] / z], axis=1)

    def rays(self, uv: np.ndarray) -> np.ndarray:
        """Pixel coords (N, 2) -> world ray directions (N, 3), not normalised."""
        uv = np.asarray(uv, float)
        d = np.stack([(uv[:, 0] - W / 2) / self.f, -(uv[:, 1] - H / 2) / self.f, -np.ones(len(uv))], axis=1)
        return d @ self.R.T

    def to_plane(self, uv: np.ndarray, z: float | np.ndarray) -> np.ndarray:
        """Pixels -> world points on the horizontal plane(s) at height z."""
        d = self.rays(uv)
        t = (np.asarray(z, float) - self.pos[2]) / d[:, 2]
        return self.pos + d * t[:, None]


class WristCameraModel:
    """The wrist camera's pose from the joint angles, on the policy's arm model (arm.mjb)."""

    def __init__(self, model: mujoco.MjModel) -> None:
        self.m = model
        self.d = mujoco.MjData(model)
        self.cam = model.camera("wrist").id

    def at(self, q) -> Camera:
        self.d.qpos[:6] = np.asarray(q, float)[:6]
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_camlight(self.m, self.d)  # cam_xpos / cam_xmat
        return Camera(self.d.cam_xpos[self.cam].copy(), self.d.cam_xmat[self.cam].reshape(3, 3).copy(),
                      float(self.m.cam_fovy[self.cam]))


def fit_flat_nut_yaw(img: np.ndarray, cam: Camera, centre: np.ndarray, part: PartSpec) -> float | None:
    """Match the projected straight sides of a flat nut in a close-up RGB image."""
    z = centre[2] + part.thickness * np.array([0.2, 0.35, 0.5])
    yaw = np.arange(60)
    scores = _nut_rim_scores(img, cam, centre[:2], part, z, np.radians(yaw))
    if scores is None:
        return None
    scores = scores.max(axis=0)
    best = int(scores.argmax())
    distant = np.minimum(abs(yaw - best), 60 - abs(yaw - best)) >= 7
    if scores[best] < 0.60 or scores[best] - scores[distant].max() < 0.025:
        return None
    return float(np.radians(yaw[best]))


def observe_nut_bottom(img: np.ndarray, cam: Camera, xy, part: PartSpec,
                       floor: float, rim: float) -> float | None:
    """Estimate a flat nut's bottom from the visible upper hex rim; reject ambiguous or occluded rims."""
    bottom = np.linspace(floor, rim + 0.006, math.ceil((rim + 0.006 - floor) / 0.001) + 1)
    scores = _nut_rim_scores(img, cam, xy, part, bottom + part.thickness, np.radians(np.arange(0, 60, 3)))
    if scores is None:
        return None
    scores = scores.max(axis=1)
    best = int(scores.argmax())
    distant = abs(bottom - bottom[best]) >= 0.002
    if scores[best] < 0.75 or scores[best] - scores[distant].max() < 0.05:
        return None
    return float(bottom[best])


def _nut_rim_scores(img, cam, centre_xy, part, z, yaw) -> np.ndarray | None:
    radius = part.across_flats / math.sqrt(3)
    corner = np.radians(np.arange(30, 360, 60))
    theta = yaw[:, None] + corner
    unit = np.stack([np.cos(theta), np.sin(theta)], axis=-1)
    t = np.linspace(0.22, 0.78, 9)[None, None, :, None]
    edge_points = unit[:, :, None] * (1 - t) + np.roll(unit, -1, axis=1)[:, :, None] * t
    dx, dy = np.meshgrid([-0.002, 0, 0.002], [-0.002, 0, 0.002])
    xy = np.asarray(centre_xy) + np.stack([dx.ravel(), dy.ravel()], axis=-1)
    world = np.empty((len(z), len(xy), len(yaw), 6, t.shape[2], 3))
    world[..., :2] = xy[None, :, None, None, None] + radius * edge_points
    world[..., 2] = z[:, None, None, None, None]
    points = world.reshape(-1, 3)
    if ((points - cam.pos) @ cam.R[:, 2]).max() >= 0:
        return None
    uv = cam.project(points)
    lo = np.floor(uv.min(axis=0)).astype(int) - 5
    hi = np.ceil(uv.max(axis=0)).astype(int) + 6
    if np.any(lo < 0) or np.any(hi > [W, H]) or min(hi - lo) < 30:
        return None
    gray = cv2.cvtColor(img[lo[1]:hi[1], lo[0]:hi[0]], cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 25, 65)
    if not edges.any():
        return None
    distance = cv2.distanceTransform(255 - edges, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    u, v = np.rint(uv - lo - 0.5).astype(int).T
    # A hex must have support on several sides, not just one coincident table or gripper edge.
    support = np.exp(-0.5 * (distance[v, u].reshape(world.shape[:-1]) / 0.9) ** 2).mean(axis=-1)
    return np.sort(support, axis=-1)[..., 1:].mean(axis=-1).max(axis=1)


# ---------------------------------------------------------------------------------------------- fixture
def cyan_mask(img: np.ndarray) -> np.ndarray:
    """RGB uint8 -> bool mask of the fixture's cyan PLA."""
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    return (h >= 80) & (h <= 105) & (s >= 90) & (v >= 60)


def silhouette(cam: Camera, pose: FixturePose, scale: float = 1.0) -> np.ndarray:
    out = np.zeros((int(H * scale), int(W * scale)), np.uint8)
    for box in (BLOCK, TRAY):
        uv = cam.project(fixture_points(pose, box)) * scale
        hull = cv2.convexHull(uv.astype(np.float32))
        cv2.fillConvexPoly(out, np.round(hull).astype(np.int32), 1)
    return out.astype(bool)


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    u = np.count_nonzero(a | b)
    return np.count_nonzero(a & b) / u if u else 0.0


def fit_fixture(img: np.ndarray, cam: Camera) -> tuple[FixturePose, float]:
    """Fixture pose from one wrist image: coarse yaw grid, then a local search on silhouette IoU.
    Returns the pose and its IoU (low IoU = not trusted)."""
    mask_full = cyan_mask(img)
    if np.count_nonzero(mask_full) < 200:
        return FixturePose(*NOMINAL_XY, NOMINAL_YAW), 0.0
    scale = 0.5
    mask = cv2.resize(mask_full.astype(np.uint8), (int(W * scale), int(H * scale)),
                      interpolation=cv2.INTER_NEAREST).astype(bool)
    # Initial xy: the cyan centroid on the plane halfway up the block.
    vs, us = np.nonzero(mask_full)
    c = cam.to_plane(np.array([[us.mean() + 0.5, vs.mean() + 0.5]]), 0.06)[0]
    best = (-1.0, None)
    for dyaw in np.radians(np.arange(-30, 31, 3)):
        p = FixturePose(c[0], c[1], NOMINAL_YAW + dyaw)
        s = _iou(silhouette(cam, p, scale), mask)
        if s > best[0]:
            best = (s, p)
    # Coordinate descent with shrinking steps.
    s0, p = best
    steps = [0.01, 0.01, math.radians(2.0)]
    for _ in range(6):
        improved = True
        while improved:
            improved = False
            for i in range(3):
                for sign in (1, -1):
                    v = [p.x, p.y, p.yaw]
                    v[i] += sign * steps[i]
                    q = FixturePose(*v)
                    s = _iou(silhouette(cam, q, scale), mask)
                    if s > s0 + 1e-6:
                        s0, p, improved = s, q, True
        steps = [st / 2 for st in steps]
        if steps[0] < 0.0012:
            scale = 1.0
            mask = mask_full
            s0 = _iou(silhouette(cam, p, scale), mask)
    return p, s0
