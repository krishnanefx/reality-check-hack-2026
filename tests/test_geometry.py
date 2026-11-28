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


def look_at(pos, target, fovy: float = 61.1) -> Camera:
    pos, target = np.asarray(pos, float), np.asarray(target, float)
    zb = pos - target
    zb /= np.linalg.norm(zb)
    x = np.cross([0, 0, 1.0], zb)
    x /= np.linalg.norm(x)
    return Camera(pos, np.column_stack([x, np.cross(zb, x), zb]), fovy)


def _fixture_kps(cam: Camera, pose, conf: float = 0.9) -> dict:
    names = list(G.FIXTURE_LOCAL)
    uv = cam.project(G._fx_world(pose, np.array([G.FIXTURE_LOCAL[n] for n in names])))
    return {n: (float(u), float(v), conf) for n, (u, v) in zip(names, uv)}


# ---- regression tests for the reviewer-confirmed bugs
def test_side_only_fixture_is_not_ok() -> None:
    pose = [0.62, 0.03, -1.4]
    sides = [G.View("left", overhead(0.55, 0.0), [G.Detection("fixture", _fixture_kps(overhead(0.55, 0.0), pose))], False),
             G.View("right", overhead(0.65, 0.05), [G.Detection("fixture", _fixture_kps(overhead(0.65, 0.05), pose))], False)]
    fit = G.fit_fixture(sides)
    assert not fit.ok and not fit.exact
    est = G.Estimator()
    for v in sides:
        est.add_view(v)
    out = est.estimate()
    assert not out.fixture_ok and out.side_info == {}  # no side-camera calibration against an unanchored fixture
    # the same views as exact (wrist) views: ok
    ex = [G.View("wrist", v.cam, v.dets, True) for v in sides]
    assert G.fit_fixture(ex).ok
    assert G.fit_fixture(ex[:1]).ok  # one view with >= 6 inliers is enough
    # a single exact view with too few inliers, or a noisy fit, is not ok
    few = G.Detection("fixture", dict(list(_fixture_kps(ex[0].cam, pose).items())[:5]))
    assert not G.fit_fixture([G.View("wrist", ex[0].cam, [few], True)]).ok
    rng = np.random.default_rng(0)
    kps = {k: (u + rng.normal(0, 5.0), v + rng.normal(0, 5.0), c) for k, (u, v, c) in _fixture_kps(ex[0].cam, pose).items()}
    noisy = G.fit_fixture([G.View("wrist", ex[0].cam, [G.Detection("fixture", kps)], True)])
    assert noisy.ok == (noisy.rms_px <= G.FIX_MAX_RMS_PX and noisy.n_inliers >= 6)


def test_leaning_bolt_head_down() -> None:
    spec = KIT["bolt_m30x100"]
    for az in (0.3, 1.5, 2.7, 4.0):  # wrist-like oblique views of a bolt standing on its head, leaning 5 deg
        for tilt in (0.0, 1.0):
            t = math.radians(5.0)
            tip_dir = np.array([math.sin(t) * math.cos(tilt), math.sin(t) * math.sin(tilt), math.cos(t)])
            a = -tip_dir  # body +x: shank tip -> head
            R = G._bolt_R(math.atan2(a[1], a[0]), math.asin(a[2]))
            pos = np.array([0.6, 0.0, 0.0])
            pos[2] = -(pos + G.contact_vertices(spec)["head"] @ R.T)[:, 2].min()  # the head's lowest corner on the table
            body = G.bolt_body_points(spec)
            cam = look_at([0.6 + 0.3 * math.cos(az), 0.3 * math.sin(az), 0.35], [0.6, 0.0, 0.05])
            kps = {k: (*cam.project((pos + R @ p)[None])[0], 0.9) for k, p in body.items()}
            f = G.fit_part(spec, "leaning", [(cam, kps, 1.0)])
            ang = math.degrees(math.acos(float(np.clip(f.R[:, 0] @ R[:, 0], -1, 1))))
            assert ang < 15, (az, tilt, ang)  # not the head/tip-swapped root (axis error ~130 deg)
            assert f.R[2, 0] < 0  # head below the tip
            assert np.isfinite(f.axis_std_deg)


def test_nut_contact_hexagon_flats_at_zero() -> None:
    nut = KIT["nut_m24"]
    ring = G.contact_vertices(nut)["all"]
    flat = G.nut_body_points(nut)["flat"][0]  # distance of the flat keypoint: flats at 0 deg
    assert abs(ring[:, 0].max() - flat) < 1e-9
    assert abs(np.hypot(ring[:, 0], ring[:, 1]).max() - nut.across_flats / math.sqrt(3)) < 1e-9
    # on edge with a flat down the lowest contact vertex is half the across-flats below the centre (not the corner radius)
    pos, R = G._pose_from(nut, "edge", np.array([0.5, 0.0, 0.1, 0.0, math.pi / 6]))
    assert abs((pos + ring @ R.T)[:, 2].min() - (0.1 - 0.5 * nut.across_flats)) < 1e-9


def test_fixture_fit_survives_nan_and_degenerate_input() -> None:
    cam = overhead(0.6, 0.0)
    kps = _fixture_kps(cam, [0.62, 0.03, 0.2])
    bad = dict(kps)
    for k in list(bad)[:4]:
        bad[k] = (float("nan"), float("nan"), 0.9)
    bad[list(bad)[5]] = (100.0, float("inf"), 0.9)
    fit = G.fit_fixture([G.View("wrist", cam, [G.Detection("fixture", bad)], True)])
    assert fit.pose is not None and math.isfinite(fit.pose.x)
    est = G.Estimator()
    est.add_view(G.View("wrist", cam, [G.Detection("fixture", bad), G.Detection("nut_m24", {"centre": (float("nan"), 5.0, 0.9)})], True))
    out = est.estimate()  # must not raise
    assert math.isfinite(out.fixture.x)
    # no keypoint pair >= 5 cm apart: nominal pose, not ok, no TypeError
    saved = G.FIXTURE_LOCAL
    try:
        G.FIXTURE_LOCAL = {"a": np.array([0.0, 0.0, 0.0]), "b": np.array([0.01, 0.0, 0.0]), "c": np.array([0.0, 0.01, 0.0])}
        kp3 = {k: (320.0 + 5 * i, 180.0, 0.9) for i, k in enumerate("abc")}
        fit = G.fit_fixture([G.View("wrist", cam, [G.Detection("fixture", kp3)], True)])
    finally:
        G.FIXTURE_LOCAL = saved
    assert not fit.ok and (fit.pose.x, fit.pose.y) == G.NOMINAL_XY


def test_small_guards() -> None:
    cam = overhead(0.6, 0.0)
    assert np.all(np.isfinite(G._proj(cam, np.array([[0.6, 0.0, 1.0], [0.6, 0.0, 0.5]]))))  # behind / at the camera
    horizontal = Camera(np.array([0.0, 0.0, 0.3]), G.RX90.T.copy(), 61.1)  # looks along +y: the centre ray is horizontal
    assert G._plane_hit(horizontal, [320.0, 180.0], 0.0) is None
    assert G._plane_hit(cam, [320.0, 180.0], 0.0) is not None
    assert G._plane_hit(cam, [float("nan"), 3.0], 0.0) is None
    nut = KIT["nut_m24"]
    rng = np.random.default_rng(2)
    est = G.Estimator()
    npos, nR = np.array([0.5, 0.1, 0.5 * nut.thickness]), G.rz(0.3)
    c = overhead(0.55, 0.0, 0.35)
    est.add_view(G.View("wrist", c, [_dets(nut, npos, nR, c, 0.5, rng, "flat")], True, 1.0))
    p = est.estimate().parts[0]
    assert not math.isnan(p.yaw_std_deg) and not math.isnan(p.axis_std_deg)


def test_part_names_stable_across_estimates() -> None:
    nut = KIT["nut_m24"]
    rng = np.random.default_rng(3)
    est = G.Estimator()
    c = overhead(0.55, 0.0, 0.35)
    npos = [np.array([0.5, 0.1, 0.5 * nut.thickness]), np.array([0.45, -0.1, 0.5 * nut.thickness])]
    est.add_view(G.View("wrist", c, [_dets(nut, p, G.rz(0.3), c, 0.5, rng, "flat") for p in npos], True, 1.0))
    first = {p.name: p.pos[:2].copy() for p in est.estimate().parts}
    c2 = overhead(0.5, 0.05, 0.3)
    est.add_view(G.View("wrist", c2, [_dets(nut, p, G.rz(0.3), c2, 0.5, rng, "flat") for p in npos], True, 1.0))
    second = {p.name: p.pos[:2] for p in est.estimate().parts}
    assert set(first) == set(second) and len(first) == 2
    for k in first:
        assert np.linalg.norm(first[k] - second[k]) < 0.01


if __name__ == "__main__":
    for _name, _fn in list(globals().items()):
        if _name.startswith("test_"):
            _fn()
    print("ok")
