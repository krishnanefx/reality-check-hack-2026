"""Pinhole camera maths for MuJoCo cameras: world point -> pixel, and pixel -> world ray / plane hit.

A MuJoCo camera looks along its -z axis, with +x right and +y up in the image. `fovy` is the vertical
field of view in degrees. Pure numpy, so it runs in the judged image.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class Camera:
    pos: np.ndarray  # world position (3,)
    R: np.ndarray    # world rotation (3, 3); columns = camera x (right), y (up), z (backward)
    fovy: float      # degrees
    width: int = 640
    height: int = 360

    @property
    def f(self) -> float:
        return 0.5 * self.height / math.tan(math.radians(self.fovy) / 2)

    def project(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World points (N, 3) -> pixels (N, 2) (u right, v down) and depth along the view (N,)."""
        pc = (np.atleast_2d(pts) - self.pos) @ self.R  # camera frame
        depth = -pc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = 0.5 * self.width + self.f * pc[:, 0] / depth
            v = 0.5 * self.height - self.f * pc[:, 1] / depth
        return np.stack([u, v], axis=1), depth

    def ray(self, uv) -> np.ndarray:
        """Unit world direction through pixel (u, v)."""
        u, v = float(uv[0]), float(uv[1])
        d = self.R @ np.array([(u - 0.5 * self.width) / self.f, -(v - 0.5 * self.height) / self.f, -1.0])
        return d / np.linalg.norm(d)

    def hit_z(self, uv, z: float) -> np.ndarray:
        """Where the ray through pixel (u, v) meets the horizontal plane at height z."""
        d = self.ray(uv)
        t = (z - self.pos[2]) / d[2]
        return self.pos + t * d


def mujoco_camera(model, data, name: str, width: int = 640, height: int = 360) -> Camera:
    cid = model.camera(name).id
    return Camera(data.cam_xpos[cid].copy(), data.cam_xmat[cid].reshape(3, 3).copy(),
                  float(model.cam_fovy[cid]), width, height)
