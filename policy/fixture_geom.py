"""Fixture geometry shared by the policy and the dataset tools: the spec, its pose, its seats.

Pure numpy (no OpenCV, no simulator), so the engine's own venv can import it too.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .scene import Seat

MM = 0.001
SPEC = json.loads((Path(__file__).with_name("fixture_v3.json")).read_text())
NOMINAL_XY = (0.594, 0.009)
NOMINAL_YAW = -math.pi / 2


@dataclass
class FixturePose:
    x: float
    y: float
    yaw: float

    def to_world(self, local) -> np.ndarray:
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        local = np.atleast_2d(np.asarray(local, float))
        return np.stack([self.x + c * local[:, 0] - s * local[:, 1], self.y + s * local[:, 0] + c * local[:, 1]],
                        axis=1)


def _box(x, y, z) -> np.ndarray:
    return np.array([[a, b, c] for a in x for b in y for c in z], float) * MM


BLOCK = _box(SPEC["block"]["x"], SPEC["block"]["y"], (0.0, SPEC["block"]["top_z"]))
_fx, _fy = 0.5 * SPEC["footprint"][0], 0.5 * SPEC["footprint"][1]
TRAY = _box((-_fx, SPEC["block"]["x"][0]), (-_fy, _fy), (0.0, SPEC["tray"]["wall_top_z"]))


def fixture_points(pose: FixturePose, box: np.ndarray) -> np.ndarray:
    xy = pose.to_world(box[:, :2])
    return np.column_stack([xy, box[:, 2]])


def seats_for(pose: FixturePose) -> dict[str, Seat]:
    """The fixture's seats in world metres for `pose` (as the engine's fixture.seats_for)."""
    top = SPEC["block"]["top_z"] * MM

    def wxy(local_mm) -> tuple[float, float]:
        x, y = pose.to_world((local_mm[0] * MM, local_mm[1] * MM))[0]
        return (float(x), float(y))

    tray = SPEC["tray"]
    half = (0.5 * (tray["inner_x"][1] - tray["inner_x"][0]) * MM, 0.5 * (tray["inner_y"][1] - tray["inner_y"][0]) * MM)
    seats = {"tray": Seat("tray", "tray", wxy([0.5 * sum(tray["inner_x"]), 0.5 * sum(tray["inner_y"])]),
                          tray["floor_z"] * MM, tray["wall_top_z"] * MM, pose.yaw, half=half)}
    for b in SPEC["bores"]:
        seats[b["id"]] = Seat(b["id"], "hole_vertical", wxy(b["xy"]), b["floor_z"] * MM, top, pose.yaw,
                              diameter=b["diameter"] * MM, chamfer=b["mouth_chamfer"] * MM)
    for p in SPEC["hex_pockets"]:
        seats[p["id"]] = Seat(p["id"], "hex_pocket", wxy(p["xy"]), p["floor_z"] * MM, top, pose.yaw,
                              chamfer=p["mouth_chamfer"] * MM, across_flats=p["across_flats"] * MM,
                              flat_normal_yaw=math.pi / 2 + pose.yaw)
    return seats
