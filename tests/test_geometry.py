"""Synthetic checks of policy/geometry.py (no dataset, no simulator): `python tests/test_geometry.py`."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from policy import geometry as G  # noqa: E402
from policy.perception import KIT, Camera  # noqa: E402


def overhead(x: float, y: float, h: float = 0.5) -> Camera:
    return Camera(np.array([x, y, h]), np.eye(3), 61.1)


def test_fixture_fit_with_outliers() -> None:
    pose = [0.62, 0.03, -1.4]
    views = []
    for cx, cy in ((0.55, 0.0), (0.65, 0.05)):
        cam = overhead(cx, cy)
        names = list(G.FIXTURE_LOCAL)
        pts = G._fx_world(pose, np.array([G.FIXTURE_LOCAL[n] for n in names]))
        uv = cam.project(pts)
        kps = {n: (float(u), float(v), 0.9) for n, (u, v) in zip(names, uv)}
        kps[names[2]] = (kps[names[2]][0] + 70.0, kps[names[2]][1] - 40.0, 0.9)  # one wild outlier
        views.append(G.View("wrist", cam, [G.Detection("fixture", kps)], True))
    fit = G.fit_fixture(views)
    assert fit.ok
    assert math.hypot(fit.pose.x - pose[0], fit.pose.y - pose[1]) < 5e-4
    assert abs(G.wrap(fit.pose.yaw - pose[2])) < math.radians(0.1)


def _dets(spec, pos, R, cam, noise, rng, label):
    body = G.bolt_body_points(spec) if spec.shape == "bolt" else G.nut_body_points(spec)
    names = list(body)
    uv = cam.project(np.array([pos + R @ body[n] for n in names]))
    if "flat" in body:  # the detector may pick any of the six flats
        k = rng.integers(0, 6)
        f = G.rz(k * math.pi / 3) @ body["flat"]
        uv[names.index("flat")] = cam.project((pos + R @ f)[None])[0]
    kps = {n: (float(u + rng.normal(0, noise)), float(v + rng.normal(0, noise)), 0.9) for n, (u, v) in zip(names, uv)}
    return G.Detection(spec.part_id, kps, label)


def test_flat_nut_and_standing_bolt() -> None:
    rng = np.random.default_rng(1)
    est = G.Estimator()
    nut, bolt = KIT["nut_m24"], KIT["bolt_m16x50"]
    npos, nR = np.array([0.5, 0.1, 0.5 * nut.thickness]), G.rz(0.3)
    bpos, bR = np.array([0.7, -0.1, 0.5 * (bolt.length + bolt.head_height)]), G.STAND_R
    for cx, cy in ((0.55, 0.0), (0.65, 0.05), (0.6, -0.05)):
        cam = overhead(cx, cy, 0.35)
        est.add_view(G.View("wrist", cam, [_dets(nut, npos, nR, cam, 0.7, rng, "flat"),
                                           _dets(bolt, bpos, bR, cam, 0.7, rng, "standing")], True, 1.0))
    out = est.estimate()
    byc = {p.spec.part_id: p for p in out.parts}
    assert set(byc) == {"nut_m24", "bolt_m16x50"}
    assert np.linalg.norm(byc["nut_m24"].pos[:2] - npos[:2]) < 1.5e-3
    d = G.wrap(6 * (math.atan2(byc["nut_m24"].R[1, 0], byc["nut_m24"].R[0, 0]) - 0.3)) / 6
    assert abs(math.degrees(d)) < 3.0
    assert byc["bolt_m16x50"].label == "standing"
    assert np.linalg.norm(byc["bolt_m16x50"].pos[:2] - bpos[:2]) < 1.5e-3
    assert byc["bolt_m16x50"].R[2, 0] < -0.99


if __name__ == "__main__":
    test_fixture_fit_with_outliers()
    test_flat_nut_and_standing_bolt()
    print("ok")
