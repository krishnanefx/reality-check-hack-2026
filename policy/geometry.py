"""2D detections -> 3D scene: fixture pose, part poses, side-camera self-calibration, SceneState.

Input: per camera image a list of `Detection` (class, keypoints {name: (u, v, conf)}, pose label). Cameras:
the wrist camera's pose is exact (forward kinematics on arm.mjb, `perception.WristCameraModel`); the two tripod
cameras start from their nominal pose (`cell_cameras.json`) and are re-estimated per episode from the fixture
(whose pose the wrist views fix), so their rays become usable for triangulation.

Pipeline (`Estimator.estimate`):
  1. fixture (x, y, yaw): RANSAC over keypoint pairs on the known 3D model (wrist rays meet the table plane /
     the known heights), then robust least squares on the reprojection error in all exact views.
  2. side cameras: 6-DOF jitter (world dpos, local drot) by robust PnP on the fixture keypoints.
  3. parts: detections of one physical part are associated across views (3D ray-to-point distance), the class
     and pose label are voted, then the pose is fitted by robust least squares on the keypoints' reprojection
     error in every view plus contact priors (a lying bolt's head and shank touch the table, a flat nut sits on
     it, a standing bolt is vertical on its head, ...). Nut flats are matched modulo 60 degrees.
  4. SceneState with parts named "<part_id>#<k>", the seats from the fitted fixture, per-part confidence.

Pure numpy + scipy + mujoco (all in the judged image).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares, linear_sum_assignment

from .fixture_geom import BLOCK, TRAY, FixturePose, NOMINAL_XY, NOMINAL_YAW, seats_for
from .perception import H, KIT, W, Camera, WristCameraModel
from .scene import Goal, PartSpec, PartState, SceneState

CELL = json.loads((Path(__file__).with_name("cell_cameras.json")).read_text())
MIN_KP_CONF = 0.2


# ---------------------------------------------------------------------------------------------- small maths
def rot(w) -> np.ndarray:
    w = np.asarray(w, float)
    a = float(np.linalg.norm(w))
    if a < 1e-12:
        return np.eye(3)
    k = w / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


RX90 = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.0]])


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def side_nominal(name: str) -> Camera:
    c = CELL["cameras"][name]
    xy = np.array(c["xyaxes"], float)
    x, y = xy[:3], xy[3:]
    return Camera(np.array(c["pos"], float), np.column_stack([x, y, np.cross(x, y)]), float(c["fovy"]))


def jitter_camera(nom: Camera, dpos, drot) -> Camera:
    """The engine's jitter: dpos in the world, drot a rotation vector in the camera's own frame."""
    return Camera(nom.pos + np.asarray(dpos, float), nom.R @ rot(drot), nom.fovy)


MIN_DEPTH = 1e-3  # m: points at or behind the camera plane are projected as if this far in front (huge, finite residual)
MIN_RAY_DZ = 1e-6  # |ray z| below this is parallel to a horizontal plane


def _proj(cam: Camera, pts: np.ndarray) -> np.ndarray:
    """`Camera.project` with the depth clamped to MIN_DEPTH, so a point behind the camera cannot flip sign or divide by 0."""
    pts = np.asarray(pts, float)
    c = (pts - cam.pos) @ cam.R
    z = np.maximum(-c[:, 2], MIN_DEPTH)
    f = cam.f
    return np.stack([W / 2 + f * c[:, 0] / z, H / 2 - f * c[:, 1] / z], axis=1)


def _plane_hit(cam: Camera, uv, z: float) -> np.ndarray | None:
    """The point where the ray of pixel `uv` meets the horizontal plane at height z; None if the ray is parallel to the
    plane, points away from it, or the input is not finite."""
    uv = np.asarray(uv, float).reshape(1, 2)
    if not np.all(np.isfinite(uv)):
        return None
    d = cam.rays(uv)[0]
    if abs(d[2]) < MIN_RAY_DZ * np.linalg.norm(d):
        return None
    t = (z - cam.pos[2]) / d[2]
    if not np.isfinite(t) or t <= 0:
        return None
    return cam.pos + d * t


def ray_point_distance(cam: Camera, uv, p: np.ndarray) -> float:
    d = cam.rays(np.array([uv], float))[0]
    n = np.linalg.norm(d)
    if not np.isfinite(n) or n < 1e-12:
        return float("inf")
    d = d / n
    v = p - cam.pos
    return float(np.linalg.norm(v - d * (v @ d)))


# ---------------------------------------------------------------------------------------------- inputs
@dataclass
class Detection:
    cls: str  # kit part_id, or "fixture"
    kps: dict  # name -> (u, v, conf)
    pose_label: str = ""
    conf: float = 1.0
    mask: np.ndarray | None = None  # optional, unused by the keypoint pipeline


@dataclass
class View:
    name: str  # "wrist", "left", "right"
    cam: Camera  # exact for the wrist, nominal for the sides (the estimator replaces it)
    dets: list
    exact: bool = False
    sigma: float = 2.0  # pixel noise assumed for this view

    def __post_init__(self):
        self.base_cam = self.cam
        self.calibrated = bool(self.exact)  # a side view becomes calibrated when Estimator accepts its camera fit


@dataclass
class Track:
    shape: str
    members: list = field(default_factory=list)  # (view index, Detection)
    point: np.ndarray | None = None  # rough world position
    key: int = 0


# ---------------------------------------------------------------------------------------------- fixture
def _fixture_local() -> dict:
    local = {}
    for tag, box in (("block", BLOCK), ("tray", TRAY)):
        top = box[box[:, 2] == box[:, 2].max()]
        for i, p in enumerate(top):
            local[f"{tag}_top{i}"] = p.copy()
    for k, s in seats_for(FixturePose(0.0, 0.0, 0.0)).items():
        local[f"seat_{k}"] = np.array([s.xy[0], s.xy[1], s.floor_z if s.kind == "tray" else s.top_z])
    return local


FIXTURE_LOCAL = _fixture_local()


def _fx_world(p, local: np.ndarray) -> np.ndarray:
    c, s = math.cos(p[2]), math.sin(p[2])
    return np.stack([p[0] + c * local[:, 0] - s * local[:, 1], p[1] + s * local[:, 0] + c * local[:, 1], local[:, 2]], 1)


FIX_MAX_RMS_PX = 6.0  # inlier rms above this: the fixture fit is not trusted
FIX_MIN_INLIERS = 4
FIX_MIN_INLIERS_ONE_VIEW = 6  # a fit supported by a single view needs this many inliers


@dataclass
class FixtureFit:
    pose: FixturePose
    n_inliers: int
    rms_px: float
    ok: bool  # True only for a fit from exact (wrist) views with enough inliers, a bounded rms, and 2 views or >= 6 inliers
    exact: bool = False  # every view the fit used has an exact (FK) camera; False: a nominal-side-camera fit, never ok
    n_views: int = 0  # views that contribute inliers
    reason: str = ""  # why ok is False


def _nominal_fixture(reason: str, exact: bool = False) -> FixtureFit:
    return FixtureFit(FixturePose(*NOMINAL_XY, NOMINAL_YAW), 0, 0.0, False, exact, 0, reason)


def fit_fixture(views: list, thr_px: float = 7.0, rng_seed: int = 0) -> FixtureFit:
    """Fixture pose from the keypoints of the given views. `ok` needs exact (wrist) views: a fit from the jittered nominal
    side cameras alone is ~25 mm off (p90 65 mm), so it is returned for information with ok=False and never anchors anything.
    Non-finite keypoints are dropped; with too little data the nominal pose comes back with ok=False."""
    exact = bool(views) and all(v.exact for v in views)
    obs = []  # (view idx, local xyz, uv, weight)
    for vi, v in enumerate(views):
        fx = [d for d in v.dets if d.cls == "fixture" and np.isfinite(d.conf)]
        if not fx:
            continue
        d = max(fx, key=lambda d: d.conf)
        for k, (u, w, c) in d.kps.items():
            if k in FIXTURE_LOCAL and np.isfinite(u) and np.isfinite(w) and np.isfinite(c) and c >= MIN_KP_CONF:
                obs.append((vi, FIXTURE_LOCAL[k], np.array([u, w], float), math.sqrt(c) / v.sigma))
    if len(obs) < 3:
        return _nominal_fixture("fewer than 3 fixture keypoints", exact)
    cams = [v.cam for v in views]
    keep_o = []
    plane_l = []
    for o in obs:  # world xy of each keypoint if the view is right about its height; drop rays that miss the plane
        pt = _plane_hit(cams[o[0]], o[2], o[1][2])
        if pt is not None:
            keep_o.append(o)
            plane_l.append(pt[:2])
    obs = keep_o
    if len(obs) < 3:
        return _nominal_fixture("fixture rays do not meet the table", exact)
    plane = np.array(plane_l)
    L = np.array([o[1] for o in obs])
    UV = np.array([o[2] for o in obs])
    Wt = np.array([o[3] for o in obs])
    VI = np.array([o[0] for o in obs])

    def reproj(p, idx=None) -> np.ndarray:
        pts = _fx_world(p, L)
        err = np.zeros(len(obs))
        for vi in set(VI.tolist()):
            m = VI == vi
            err[m] = np.linalg.norm(_proj(cams[vi], pts[m]) - UV[m], axis=1)
        return err

    rng = np.random.default_rng(rng_seed)
    n = len(obs)
    best, best_p = -1.0, None
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n) if np.linalg.norm(L[i, :2] - L[j, :2]) > 0.05]
    if len(pairs) > 400:
        pairs = [pairs[k] for k in rng.choice(len(pairs), 400, replace=False)]
    for i, j in pairs:
        dl, dw = L[j, :2] - L[i, :2], plane[j] - plane[i]
        yaw = math.atan2(dw[1], dw[0]) - math.atan2(dl[1], dl[0])
        c, s = math.cos(yaw), math.sin(yaw)
        x = plane[i][0] - (c * L[i, 0] - s * L[i, 1])
        y = plane[i][1] - (s * L[i, 0] + c * L[i, 1])
        p = np.array([x, y, yaw])
        e = reproj(p)
        score = float(np.sum(Wt * 0 + np.exp(-(e / thr_px) ** 2)))
        if np.isfinite(score) and score > best:
            best, best_p = score, p
    if best_p is None:  # no keypoint pair far enough apart (or only non-finite hypotheses)
        return _nominal_fixture("no usable keypoint pair", exact)
    p = best_p
    for _ in range(2):
        e = reproj(p)
        keep = e < 2.5 * thr_px

        def res(q):
            pts = _fx_world(q, L[keep])
            out = []
            for vi in set(VI[keep].tolist()):
                m = VI[keep] == vi
                out.append(((_proj(cams[vi], pts[m]) - UV[keep][m]) * Wt[keep][m][:, None]).ravel())
            return np.concatenate(out)

        if keep.sum() < 3:
            break
        try:
            r = least_squares(res, p, loss="soft_l1", f_scale=2.0)
        except Exception:  # noqa: BLE001
            break
        if np.all(np.isfinite(r.x)):
            p = r.x
    e = reproj(p)
    inl = e < thr_px
    n_in = int(inl.sum())
    rms = float(np.sqrt(np.mean(e[inl] ** 2))) if inl.any() else 99.0
    nv = len(set(VI[inl].tolist()))
    reason = ""
    if not exact:
        reason = "no exact (wrist) view: side-only fit"
    elif n_in < FIX_MIN_INLIERS:
        reason = "too few inliers"
    elif nv < 2 and n_in < FIX_MIN_INLIERS_ONE_VIEW:
        reason = "one view with too few inliers"
    elif not rms <= FIX_MAX_RMS_PX:
        reason = "rms too high"
    return FixtureFit(FixturePose(float(p[0]), float(p[1]), wrap(float(p[2]))), n_in, rms, not reason, exact, nv, reason)


# ---------------------------------------------------------------------------------------------- side camera
SIDE_MAX_RMS_PX = 5.0  # a side-camera fit must reach this inlier rms ...
SIDE_MIN_INLIERS = 6  # ... with at least this many inliers, else the camera stays nominal and is down-weighted
UNCAL_SIGMA_SCALE = 3.0  # pixel sigma multiplier for the rays of an uncalibrated (nominal, jittered) side camera


def calibrate_side(nom: Camera, pts3d: np.ndarray, uv: np.ndarray, w: np.ndarray,
                   pos_sigma: float = 0.06, rot_sigma_deg: float = 4.5) -> tuple[Camera, float, int]:
    """Robust PnP of a jittered tripod camera from known world points. Returns camera, rms px (inliers), n."""
    pts3d, uv, w = np.asarray(pts3d, float), np.asarray(uv, float), np.asarray(w, float)

    def cam_of(q):
        return jitter_camera(nom, q[:3], q[3:])

    def res(q):
        r = (_proj(cam_of(q), pts3d) - uv) * w[:, None]
        pri = np.concatenate([q[:3] / pos_sigma, q[3:] / math.radians(rot_sigma_deg)])
        return np.concatenate([r.ravel(), pri])

    q = np.zeros(6)
    for _ in range(2):
        q = least_squares(res, q, loss="soft_l1", f_scale=2.0).x
    e = np.linalg.norm(_proj(cam_of(q), pts3d) - uv, axis=1)
    inl = e < 8.0
    rms = float(np.sqrt(np.mean(e[inl] ** 2))) if inl.any() else 99.0
    return cam_of(q), rms, int(inl.sum())


# ---------------------------------------------------------------------------------------------- part models
def _ring(r: float, x: float, n: int = 8) -> np.ndarray:
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return np.stack([np.full(n, x), r * np.cos(a), r * np.sin(a)], 1)


def bolt_body_points(s: PartSpec) -> dict:
    return {"head": np.array([s.head_local_x, 0, 0.0]), "under_head": np.array([s.under_head_x, 0, 0.0]),
            "tip": np.array([s.tip_x, 0, 0.0]), "centre": np.zeros(3)}


def nut_body_points(s: PartSpec) -> dict:
    t = s.thickness if s.shape == "nut" else s.thickness
    d = {"centre": np.zeros(3), "face_a": np.array([0, 0, 0.5 * t]), "face_b": np.array([0, 0, -0.5 * t])}
    if s.shape == "nut":
        d["flat"] = np.array([0.5 * s.across_flats, 0, 0.0])
    return d


def _bolt_R(phi: float, theta: float) -> np.ndarray:
    a = np.array([math.cos(theta) * math.cos(phi), math.cos(theta) * math.sin(phi), math.sin(theta)])
    yb = np.cross([0, 0, 1.0], a)
    n = np.linalg.norm(yb)
    yb = yb / n if n > 1e-6 else np.array([0, 1.0, 0])
    return np.column_stack([a, yb, np.cross(a, yb)])


STAND_R = np.array([[0, 0, 1.0], [0, 1, 0], [-1, 0, 0]])  # body +x (head) points down


def contact_vertices(s: PartSpec) -> dict:
    """Body-frame vertex groups that touch the table: name -> (N, 3)."""
    if s.shape == "bolt":
        head = np.vstack(part_components(s)[0])  # the hex head's 12 corners (corner radius af / sqrt 3)
        shank = np.vstack([_ring(0.5 * s.diameter, s.tip_x), _ring(0.5 * s.diameter, s.under_head_x)])
        return {"head": head, "shank": shank}
    if s.shape == "nut":
        r = s.across_flats / math.sqrt(3)
        a = math.pi / 6 + np.arange(6) * math.pi / 3  # flats at 0 deg (as in part_components and the flat keypoint), corners at 30 + k 60
        ring = np.stack([r * np.cos(a), r * np.sin(a)], 1)
        return {"all": np.vstack([np.c_[ring, np.full(6, 0.5 * s.thickness)], np.c_[ring, np.full(6, -0.5 * s.thickness)]])}
    r = 0.5 * s.outer_diameter
    return {"all": np.vstack([_ring(r, 0.5 * s.thickness)[:, [1, 2, 0]], _ring(r, -0.5 * s.thickness)[:, [1, 2, 0]]])}


MODES = {"bolt": {"standing": "stand", "lying": "free", "leaning": "free", "inverted": "free"},
         "nut": {"flat": "flat", "on_edge": "edge"}, "washer": {"flat": "flat", "on_edge": "edge"}}
LABELS = {"bolt": ("lying", "standing", "leaning", "inverted"), "nut": ("flat", "on_edge"), "washer": ("flat", "on_edge")}
DEFAULT_LABEL = {"bolt": "lying", "nut": "flat", "washer": "flat"}


def _rx(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _pose_from(spec: PartSpec, mode: str, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    t = spec.thickness
    if spec.shape == "bolt":
        if mode == "stand":
            roll = p[2] if len(p) > 2 else 0.0
            return np.array([p[0], p[1], 0.5 * (spec.length + spec.head_height)]), STAND_R @ _rx(roll)
        roll = p[5] if len(p) > 5 else 0.0
        return p[:3].copy(), _bolt_R(p[3], p[4]) @ _rx(roll)
    if mode == "flat":
        yaw = p[2] if spec.shape == "nut" else 0.0
        return np.array([p[0], p[1], 0.5 * t]), rz(yaw)
    if spec.shape == "nut":
        return p[:3].copy(), rz(p[3]) @ RX90 @ rz(p[4])
    return p[:3].copy(), rz(p[3]) @ RX90


def _flat_candidates(af: float) -> np.ndarray:
    a = np.arange(6) * math.pi / 3
    return np.stack([0.5 * af * np.cos(a), 0.5 * af * np.sin(a), np.zeros(6)], 1)


# ---------------------------------------------------------------------------------------------- silhouettes
def part_components(spec: PartSpec) -> list:
    """Convex components of the part's CAD (analytic: the engine's meshes are these primitives), body frame."""
    if spec.shape == "bolt":
        r = spec.across_flats / math.sqrt(3)
        a = np.arange(6) * math.pi / 3
        hx = [spec.under_head_x, spec.under_head_x + spec.head_height]
        head = np.array([[x, r * math.cos(t), r * math.sin(t)] for x in hx for t in a])
        shank = np.vstack([_ring(0.5 * spec.diameter, spec.tip_x, 12), _ring(0.5 * spec.diameter, spec.under_head_x, 12)])
        return [head, shank]
    if spec.shape == "nut":
        r = spec.across_flats / math.sqrt(3)
        a = math.pi / 6 + np.arange(6) * math.pi / 3
        return [np.array([[r * math.cos(t), r * math.sin(t), z] for z in (-0.5 * spec.thickness, 0.5 * spec.thickness) for t in a])]
    r = 0.5 * spec.outer_diameter
    ring = _ring(r, 0.0, 24)[:, [1, 2, 0]]
    return [np.vstack([ring + [0, 0, 0.5 * spec.thickness], ring - [0, 0, 0.5 * spec.thickness]])]


@dataclass
class MaskObs:
    sdm: np.ndarray  # signed distance to the mask boundary (px, + outside), on an ROI
    x0: int
    y0: int
    contour: np.ndarray  # (N, 2) boundary samples, image coords
    sigma: float = 1.5


def make_mask_obs(mask: np.ndarray, pad: int = 30, sigma: float = 1.5) -> MaskObs | None:
    m = np.asarray(mask, bool)
    ys, xs = np.nonzero(m)
    if len(xs) < 30:
        return None
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + 1 + pad, m.shape[1])
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + 1 + pad, m.shape[0])
    roi = m[y0:y1, x0:x1].astype(np.uint8)
    dout = cv2.distanceTransform(1 - roi, cv2.DIST_L2, 5)
    din = cv2.distanceTransform(roi, cv2.DIST_L2, 5)
    sdm = np.where(roi > 0, -(din - 0.5), dout - 0.5).astype(np.float32)
    cs, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=len).reshape(-1, 2).astype(np.float64)
    c = c[:: max(1, len(c) // 40)] + 0.5 + [x0, y0]
    return MaskObs(sdm, int(x0), int(y0), c, sigma)


def _hull_ccw(uv: np.ndarray) -> np.ndarray:
    h = cv2.convexHull(uv.astype(np.float32)).reshape(-1, 2).astype(np.float64)
    area = 0.5 * np.sum(h[:, 0] * np.roll(h[:, 1], -1) - np.roll(h[:, 0], -1) * h[:, 1])
    return h if area > 0 else h[::-1]


def _signed_in(poly: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Signed distance (px) of points to a convex CCW polygon, + inside (exact inside, edge-limited outside)."""
    a, b = poly, np.roll(poly, -1, 0)
    e = b - a
    n = np.linalg.norm(e, axis=1) + 1e-9
    d = (e[:, 0][None, :] * (pts[:, 1][:, None] - a[:, 1][None, :]) - e[:, 1][None, :] * (pts[:, 0][:, None] - a[:, 0][None, :])) / n[None, :]
    return d.min(axis=1)


def mask_residual(cam: Camera, mo: MaskObs, pos: np.ndarray, R: np.ndarray, comps: list) -> np.ndarray:
    polys = [_hull_ccw(_proj(cam, pos + c @ R.T)) for c in comps]
    t = (np.arange(4) / 4.0)[None, :, None]
    samples = []
    for i, poly in enumerate(polys):
        sm = (poly[:, None, :] * (1 - t) + np.roll(poly, -1, 0)[:, None, :] * t).reshape(-1, 2)
        for j, o in enumerate(polys):
            if j != i and len(sm):
                sm = sm[_signed_in(o, sm) < 0.5]
        samples.append(sm)
    sm = np.vstack(samples)
    if len(sm) == 0:
        return np.full(8, 20.0)
    mx = (sm[:, 0] - 0.5 - mo.x0).astype(np.float32).reshape(-1, 1)
    my = (sm[:, 1] - 0.5 - mo.y0).astype(np.float32).reshape(-1, 1)
    r1 = cv2.remap(mo.sdm, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()
    r2 = np.max([_signed_in(poly, mo.contour) for poly in polys], axis=0)
    return np.concatenate([r1, r2]) / mo.sigma


@dataclass
class PartFit:
    spec: PartSpec
    label: str
    pos: np.ndarray
    R: np.ndarray
    cost: float
    rms_px: float
    n_obs: int
    xy_std_mm: float
    n_views: int
    p: np.ndarray | None = None
    yaw_std_deg: float = float("inf")  # inf: yaw not estimated (only a flat nut's yaw is)
    axis_std_deg: float = float("inf")  # free bolts: axis direction std; >= 90 when ambiguous; 0 standing; inf nut/washer
    ambiguous: bool = False  # a second solution with an axis > AMBIG_ANGLE_DEG away fits almost as well
    alt_gap: float = float("inf")  # cost of that second solution minus the best cost


AMBIG_ANGLE_DEG = 60.0
AMBIG_GAP_ABS = 3.0
AMBIG_GAP_REL = 0.3


def fit_part(spec: PartSpec, label: str, vobs: list, sigma_prior_contact: float = 0.002, mobs: list | None = None,
             init: np.ndarray | None = None) -> PartFit | None:
    """vobs: [(Camera, {kp: (u, v, w)}, sigma)]. Robust LS over the label's pose manifold with contact priors."""
    mode = MODES[spec.shape][label]
    body = bolt_body_points(spec) if spec.shape == "bolt" else nut_body_points(spec)
    vobs = [(c, {k: v for k, v in kp.items() if k in body and v[2] >= MIN_KP_CONF}, s) for c, kp, s in vobs]
    vobs = [v for v in vobs if v[1]]
    nobs = sum(len(v[1]) for v in vobs)
    if nobs == 0:
        return None
    cv = contact_vertices(spec)
    comps = part_components(spec) if mobs else None
    flat_c = _flat_candidates(spec.across_flats) if spec.shape == "nut" else None

    def res(p):
        pos, R = _pose_from(spec, mode, p)
        out = []
        for cam, kp, sig in vobs:
            names = [k for k in kp if k != "flat" and not (spec.shape != "bolt" and k in ("face_a", "face_b"))]
            if names:
                pts = pos + np.array([body[k] for k in names]) @ R.T
                uv = np.array([kp[k][:2] for k in names])
                w = np.array([math.sqrt(kp[k][2]) for k in names]) / sig
                out.append(((_proj(cam, pts) - uv) * w[:, None]).ravel())
            if spec.shape != "bolt":
                fk = [k for k in ("face_a", "face_b") if k in kp]
                if fk:  # the nut/washer faces are symmetric: take the better of the two assignments
                    pa = _proj(cam, pos + np.array([body["face_a"], body["face_b"]]) @ R.T)
                    uvf = np.array([kp[k][:2] for k in fk])
                    wf = np.array([math.sqrt(kp[k][2]) for k in fk]) / sig
                    r1 = (pa[[0 if k == "face_a" else 1 for k in fk]] - uvf) * wf[:, None]
                    r2 = (pa[[1 if k == "face_a" else 0 for k in fk]] - uvf) * wf[:, None]
                    out.append((r1 if (r1 ** 2).sum() <= (r2 ** 2).sum() else r2).ravel())
            if "flat" in kp:
                cand = _proj(cam, pos + flat_c @ R.T)
                uvk = np.array(kp["flat"][:2])
                j = int(np.argmin(np.sum((cand - uvk) ** 2, 1)))
                out.append((cand[j] - uvk) * math.sqrt(kp["flat"][2]) / sig)
        if mode in ("free", "edge"):
            if spec.shape == "bolt":
                zh = (pos + cv["head"] @ R.T)[:, 2].min()
                zs = (pos + cv["shank"] @ R.T)[:, 2].min()
                if label == "lying":
                    out.append(np.array([zh / sigma_prior_contact, zs / sigma_prior_contact]))
                elif label == "leaning":
                    # support prior: a leaning bolt stands on its head (a hex edge on the table) with the shank tip up against
                    # the fixture face, so the head contact is on the table and the tip is not below it. Without this the
                    # head/tip-swapped root fits a single wrist view just as well.
                    out.append(np.array([zh / sigma_prior_contact, min(zs, 0.0) / 0.0015]))
                else:
                    zm = min(zh, zs)
                    out.append(np.array([min(zm, 0.0) / 0.0015, zm / 0.03]))
            else:
                zm = (pos + cv["all"] @ R.T)[:, 2].min()
                out.append(np.array([zm / sigma_prior_contact]))
        if mobs:
            for cam, mo in mobs:
                out.append(mask_residual(cam, mo, pos, R, comps))
        return np.concatenate(out)

    inits = [init] if init is not None else _inits(spec, mode, label, vobs, body)
    best = None
    sols = []  # (cost, x) of every converged start, to detect a second, different explanation of the data
    for p0 in inits:
        try:
            r = least_squares(res, p0, loss="soft_l1", f_scale=2.0, max_nfev=60 if init is None else 30)
        except Exception:  # noqa: BLE001
            continue
        if np.isfinite(r.cost):
            sols.append((float(r.cost), r.x))
        if best is None or r.cost < best.cost:
            best = r
    if best is None:
        return None
    pos, R = _pose_from(spec, mode, best.x)
    # reprojection rms (px) over the inlier keypoints
    errs = []
    for cam, kp, sig in vobs:
        for k, v in kp.items():
            if k == "flat":
                cand = _proj(cam, pos + flat_c @ R.T)
                errs.append(float(np.min(np.linalg.norm(cand - np.array(v[:2]), axis=1))))
            elif k in body:
                q = body[k] if (spec.shape == "bolt" or k not in ("face_a", "face_b")) else body[k]
                e = np.linalg.norm(_proj(cam, (pos + R @ q)[None])[0] - np.array(v[:2]))
                if spec.shape != "bolt" and k in ("face_a", "face_b"):
                    o = body["face_b" if k == "face_a" else "face_a"]
                    e = min(e, np.linalg.norm(_proj(cam, (pos + R @ o)[None])[0] - np.array(v[:2])))
                errs.append(float(e))
    errs = np.array(errs)
    inl = errs[errs < 8.0]
    rms = float(np.sqrt(np.mean(inl ** 2))) if len(inl) else 99.0
    axis_std, ambiguous, gap = float("inf"), False, float("inf")
    if spec.shape == "bolt":
        axis_std = 0.0 if mode == "stand" else float("inf")
        if mode == "free":
            a_best = _bolt_R(best.x[3], best.x[4])[:, 0]
            alts = [c for c, x in sols if float(_bolt_R(x[3], x[4])[:, 0] @ a_best) < math.cos(math.radians(AMBIG_ANGLE_DEG))]
            if alts:
                gap = min(alts) - float(best.cost)
                ambiguous = bool(gap < AMBIG_GAP_ABS + AMBIG_GAP_REL * float(best.cost))
    try:
        cov = np.linalg.inv(best.jac.T @ best.jac + 1e-9 * np.eye(len(best.x)))
        if spec.shape == "bolt" and mode == "free":
            axis_std = math.degrees(math.sqrt(max(cov[4, 4] + math.cos(best.x[4]) ** 2 * cov[3, 3], 0.0)))
            if ambiguous:
                axis_std = max(axis_std, 90.0)
        xy_std = float(math.sqrt(max(cov[0, 0] + cov[1, 1], 0.0))) * 1000
        yaw_std = (math.degrees(math.sqrt(max(cov[2, 2], 0.0))) if (spec.shape == "nut" and mode == "flat") else float("inf"))
    except np.linalg.LinAlgError:
        xy_std, yaw_std = 99.0, float("inf")
        if ambiguous:
            axis_std = 90.0
    return PartFit(spec, label, pos, R, float(best.cost), rms, len(errs), xy_std, len(vobs), best.x, yaw_std,
                   axis_std, ambiguous, gap)


def _plane_pt(cam: Camera, uv, z: float) -> np.ndarray:
    """Ray-plane point for initialisation: a ray parallel to the plane or pointing away is clamped to 3 m along the ray."""
    pt = _plane_hit(cam, uv, z)
    if pt is not None:
        return pt
    d = cam.rays(np.nan_to_num(np.array([uv], float)))[0]
    return cam.pos + d / max(np.linalg.norm(d), 1e-9) * 3.0


def _inits(spec: PartSpec, mode: str, label: str, vobs: list, body: dict) -> list:
    # the best (most keypoints) view, exact cameras first via the caller's ordering
    cam, kp, _ = max(vobs, key=lambda v: len(v[1]))
    uvs = {k: v[:2] for k, v in kp.items()}
    out = []
    if spec.shape == "bolt":
        L = spec.length + 0.5 * spec.head_height
        if mode == "stand":
            zs = {"head": 0.5 * spec.head_height, "under_head": spec.head_height, "tip": spec.length + spec.head_height,
                  "centre": 0.5 * (spec.length + spec.head_height)}
            pts = [_plane_pt(cam, uvs[k], zs[k]) for k in uvs if k in zs]
            xy = np.mean(pts, axis=0)[:2]
            return [np.array([xy[0], xy[1]])]
        # free bolts: tip on the table (z = shank radius), head along its ray at the bolt's length
        r = 0.5 * spec.diameter
        zh = 0.5 * spec.across_flats
        if label == "leaning" and "head" in uvs:
            # support prior: the head sits on the table, the shank leans up from it, so of the two ray-sphere roots for the
            # tip only the one above the head is physical.
            hd = _plane_pt(cam, uvs["head"], zh)
            span = span_h(spec)
            cands = []
            if "tip" in uvs:
                d = cam.rays(np.array([uvs["tip"]], float))[0]
                d = d / np.linalg.norm(d)
                oc = cam.pos - hd
                b = oc @ d
                disc = b * b - (oc @ oc - span * span)
                if disc > 0:
                    for sgn in (-1, 1):
                        t = -b + math.sqrt(disc) * sgn
                        if t > 0:
                            tp = cam.pos + d * t
                            if tp[2] > hd[2]:
                                cands.append(tp)
            cands = sorted(cands, key=lambda q: -q[2])[:2] or [hd + np.array([0.0, 0.0, span])]
            for tp in cands:
                out.append(_free_p(tp, (hd - tp) / np.linalg.norm(hd - tp), spec))
        if "tip" in uvs:
            tip = _plane_pt(cam, uvs["tip"], r)
            if "head" in uvs:
                d = cam.rays(np.array([uvs["head"]], float))[0]
                d = d / np.linalg.norm(d)
                oc = cam.pos - tip
                span = spec.head_local_x - spec.tip_x
                b = oc @ d
                disc = b * b - (oc @ oc - span * span)
                ts = [-b + math.sqrt(disc) * s for s in (-1, 1)] if disc > 0 else [-b]
                for t in ts:
                    if t > 0:
                        hd = cam.pos + d * t
                        a = (hd - tip) / span
                        out.append(_free_p(tip, a, spec))
                if disc <= 0:
                    hd = _plane_pt(cam, uvs["head"], zh)
                    a = (hd - tip) / max(np.linalg.norm(hd - tip), 1e-6)
                    out.append(_free_p(tip, a, spec))
            else:
                for phi in np.arange(0, 2 * math.pi, math.pi / 4):
                    out.append(_free_p(tip, np.array([math.cos(phi), math.sin(phi), 0.0]), spec))
        elif "head" in uvs:
            hd = _plane_pt(cam, uvs["head"], zh)
            for phi in np.arange(0, 2 * math.pi, math.pi / 4):
                a = np.array([math.cos(phi), math.sin(phi), 0.0])
                out.append(_free_p(hd - a * span_h(spec), a, spec))
        else:
            c = _plane_pt(cam, next(iter(uvs.values())), 0.5 * (zh + r))
            for phi in np.arange(0, 2 * math.pi, math.pi / 4):
                out.append(np.array([c[0], c[1], c[2], phi, 0.0]))
        return out or [np.array([0.6, 0.0, 0.02, 0.0, 0.0])]
    # nuts and washers
    t = spec.thickness
    zc = 0.5 * t if mode == "flat" else (0.5 * spec.across_flats if spec.shape == "nut" else 0.5 * spec.outer_diameter)
    ck = "centre" if "centre" in uvs else next(iter(uvs))
    c = _plane_pt(cam, uvs[ck], zc)
    yaws = [0.0]
    if spec.shape == "nut" and "flat" in uvs and "centre" in uvs:
        f = _plane_pt(cam, uvs["flat"], zc)
        yaws = [math.atan2(f[1] - c[1], f[0] - c[0])]
    if mode == "flat":
        return [np.array([c[0], c[1], yaws[0]])] if spec.shape == "nut" else [np.array([c[0], c[1]])]
    if spec.shape == "washer":
        return [np.array([c[0], c[1], zc, y, 0.0]) for y in np.arange(0, math.pi, math.pi / 6)]
    return [np.array([c[0], c[1], zc, y, s]) for y in np.arange(0, math.pi, math.pi / 6) for s in (0.0, math.pi / 6, math.pi / 3, math.pi / 2)][::2]


def span_h(spec: PartSpec) -> float:
    return spec.head_local_x - spec.tip_x


def _free_p(tip: np.ndarray, a: np.ndarray, spec: PartSpec) -> np.ndarray:
    a = a / np.linalg.norm(a)
    centre = tip + a * (-spec.tip_x)
    return np.array([centre[0], centre[1], centre[2], math.atan2(a[1], a[0]), math.asin(float(np.clip(a[2], -1, 1)))])


# ---------------------------------------------------------------------------------------------- estimator
def _clean_dets(dets: list) -> list:
    """Drop non-finite keypoints (and detections left with none or with a non-finite confidence)."""
    out = []
    for d in dets:
        if not np.isfinite(d.conf):
            continue
        kps = {k: tuple(v) for k, v in d.kps.items() if len(v) >= 3 and all(np.isfinite(x) for x in v[:3])}
        if not kps:
            continue
        out.append(d if len(kps) == len(d.kps) else Detection(d.cls, kps, d.pose_label, d.conf, d.mask))
    return out


def size_of(spec: PartSpec) -> float:
    return spec.length + spec.head_height if spec.shape == "bolt" else (spec.across_flats if spec.shape == "nut" else spec.outer_diameter)


def prior_centre_z(spec: PartSpec, label: str) -> float:
    if spec.shape == "bolt":
        if label == "standing":
            return 0.5 * (spec.length + spec.head_height)
        return {"lying": 0.5 * (0.5 * spec.across_flats + 0.5 * spec.diameter) + 0.004,
                "leaning": 0.35 * spec.length}.get(label, 0.3 * spec.length)
    if label == "flat":
        return 0.5 * spec.thickness
    return 0.5 * (spec.across_flats if spec.shape == "nut" else spec.outer_diameter)


@dataclass
class PartEstimate:
    name: str
    spec: PartSpec
    pos: np.ndarray
    R: np.ndarray
    label: str
    conf: float
    n_views: int
    rms_px: float
    xy_std_mm: float
    cls_votes: dict
    views: tuple = ()
    yaw_std_deg: float = float("inf")
    axis_std_deg: float = float("inf")
    ambiguous: bool = False


@dataclass
class Estimate:
    fixture: FixturePose
    fixture_ok: bool
    fixture_inliers: int
    parts: list
    cams: dict  # view index -> Camera used
    side_info: dict
    fixture_rms_px: float = 0.0
    fixture_reason: str = ""  # why fixture_ok is False ("" when it is True)


class Estimator:
    """Collects views, then `estimate()` returns the fixture, calibrated side cameras and part poses."""

    def __init__(self, arm_model=None, min_det_conf: float = 0.3, side_sigma_scale: float = 1.5) -> None:
        self.wcm = WristCameraModel(arm_model) if arm_model is not None else None
        self.views: list[View] = []
        self.min_det_conf = min_det_conf
        self.side_sigma_scale = side_sigma_scale
        self.name_counter: dict = {}
        self.refine_with_parts = True
        self.use_masks = False
        self.min_single_conf = 0.55
        self.mask_sigma = 1.5
        self.mask_gate_px = 4.0

    # --------------------------------------------------------------- inputs
    def add_wrist(self, dets: list, q, sigma: float = 2.0) -> None:
        self.views.append(View("wrist", self.wcm.at(q), dets, True, sigma))

    def add_side(self, name: str, dets: list, sigma: float = 2.0) -> None:
        self.views.append(View(name, side_nominal(name), dets, False, sigma * self.side_sigma_scale))

    def add_view(self, view: View) -> None:
        self.views.append(view)

    # --------------------------------------------------------------- main
    def estimate(self) -> Estimate:
        views = self.views
        for v in views:
            v.dets = _clean_dets(v.dets)
            if not v.exact:
                v.cam = v.base_cam
            v.calibrated = bool(v.exact)
        exact = [v for v in views if v.exact]
        fx = fit_fixture(exact if exact else views)  # no exact view -> a side-only fit with ok=False
        side_info = {}
        self._calibrate_sides(fx, side_info)
        parts = self._parts(fx)
        if self.refine_with_parts and parts:
            self._calibrate_sides(fx, side_info, anchors=parts)
            parts = self._parts(fx)
        return Estimate(fx.pose, fx.ok, fx.n_inliers, parts, {i: v.cam for i, v in enumerate(views)}, side_info, fx.rms_px, fx.reason)

    def _calibrate_sides(self, fx: FixtureFit, info: dict, anchors: list | None = None) -> None:
        for name in ("left", "right"):
            vs = [v for v in self.views if v.name == name and not v.exact]
            if not vs:
                continue
            pts, uv, w = [], [], []
            # one calibration per camera name (the tripod does not move), pooled over its views
            for v in vs:
                if fx.ok:  # only a fixture fitted from exact views is a reference; one best detection per view
                    fxd = [d for d in v.dets if d.cls == "fixture"]
                    if fxd:
                        d = max(fxd, key=lambda d: d.conf)
                        for k, (u, vv, c) in d.kps.items():
                            if k in FIXTURE_LOCAL and c >= MIN_KP_CONF:
                                pts.append(_fx_world([fx.pose.x, fx.pose.y, fx.pose.yaw], FIXTURE_LOCAL[k][None])[0])
                                uv.append([u, vv])
                                w.append(math.sqrt(c) / 2.0)
                if anchors:
                    for d in v.dets:
                        if d.cls == "fixture":
                            continue
                        for pe in anchors:
                            if pe.cls_best != d.cls or pe.n_exact < 1 or pe.rms_px > 4 or pe.label not in ("flat", "lying", "standing"):
                                continue
                            body = bolt_body_points(pe.spec) if pe.spec.shape == "bolt" else nut_body_points(pe.spec)
                            c3 = pe.pos
                            if ray_point_distance(v.cam, [np.mean([k[0] for k in d.kps.values()]), np.mean([k[1] for k in d.kps.values()])], c3) > 0.03:
                                continue
                            for k, (u, vv, c) in d.kps.items():
                                if k in body and k != "flat" and c >= MIN_KP_CONF and not (pe.spec.shape != "bolt" and k.startswith("face")):
                                    pts.append(pe.pos + pe.R @ body[k])
                                    uv.append([u, vv])
                                    w.append(0.7 * math.sqrt(c) / 2.0)
            if len(pts) >= 4:
                cam, rms, n = calibrate_side(side_nominal(name), np.array(pts), np.array(uv), np.array(w))
                accepted = bool(n >= SIDE_MIN_INLIERS and rms <= SIDE_MAX_RMS_PX)
                if accepted:
                    for v in vs:
                        v.cam = cam
                        v.calibrated = True
                info[name] = {"rms_px": rms, "n": n, "accepted": accepted}

    def _sigma(self, v: View) -> float:
        """Pixel sigma of a view's keypoints; a side camera that is not calibrated (no exact reference, or a rejected fit)
        is only the nominal pose plus an unknown jitter, so its rays count for less."""
        return v.sigma if v.calibrated else v.sigma * UNCAL_SIGMA_SCALE

    # ---------------------------------------------------------------- parts
    def _rough_point(self, v: View, d: Detection, spec: PartSpec) -> np.ndarray | None:
        uvs = [k[:2] for k in d.kps.values() if k[2] >= MIN_KP_CONF]
        if not uvs:
            return None
        uv = np.mean(uvs, axis=0)
        z = prior_centre_z(spec, d.pose_label or DEFAULT_LABEL[spec.shape])
        return _plane_hit(v.cam, uv, z)

    def _parts(self, fx: FixtureFit) -> list:
        dets = []  # (view idx, det, spec)
        for vi, v in enumerate(self.views):
            for d in v.dets:
                if d.cls in KIT and d.conf * (np.mean([k[2] for k in d.kps.values()]) if d.kps else 0) >= self.min_det_conf * 0.5 and d.conf >= self.min_det_conf:
                    dets.append((vi, d, KIT[d.cls]))
        order = sorted(range(len(dets)), key=lambda i: (not self.views[dets[i][0]].exact, dets[i][0]))
        # per-view NMS + association by order: exact views first
        tracks: list[Track] = []
        by_view: dict = {}
        for i in order:
            by_view.setdefault(dets[i][0], []).append(dets[i])
        for vi in sorted(by_view, key=lambda k: (not self.views[k].exact, k)):
            v = self.views[vi]
            items = []
            for _, d, spec in by_view[vi]:
                p = self._rough_point(v, d, spec)
                if p is not None:
                    items.append((d, spec, p))
            items.sort(key=lambda t: -t[0].conf)
            kept = []  # same-view NMS: the same shape within 0.35 size is one object
            for d, spec, p in items:
                if any(spec.shape == s2.shape and np.linalg.norm(p[:2] - p2[:2]) < 0.35 * min(size_of(spec), size_of(s2)) for d2, s2, p2 in kept):
                    continue
                kept.append((d, spec, p))
            if tracks and kept:
                cost = np.full((len(kept), len(tracks)), 1e3)
                for a, (d, spec, p) in enumerate(kept):
                    for b, t in enumerate(tracks):
                        if t.shape != spec.shape or any(m[0] == vi for m in t.members):
                            continue
                        uv = np.mean([k[:2] for k in d.kps.values() if k[2] >= MIN_KP_CONF] or [[0, 0]], axis=0)
                        dist = ray_point_distance(v.cam, uv, t.point)
                        gate = 0.025 + 0.6 * size_of(spec) if not v.exact else 0.02 + 0.45 * size_of(spec)
                        if dist < gate:
                            cost[a, b] = dist
                ra, cb = linear_sum_assignment(cost)
                used = set()
                for a, b in zip(ra, cb):
                    if cost[a, b] < 1e2:
                        d, spec, p = kept[a]
                        tracks[b].members.append((vi, d))
                        n = len(tracks[b].members)
                        if v.exact:
                            tracks[b].point = tracks[b].point + (p - tracks[b].point) / n
                        used.add(a)
                kept = [k for a, k in enumerate(kept) if a not in used]
            for d, spec, p in kept:
                tracks.append(Track(spec.shape, [(vi, d)], p, len(tracks)))
        out = []
        for t in tracks:
            pe = self._fit_track(t)
            if pe is not None:
                out.append(pe)
        self._name_parts(out)
        return out

    NAME_MATCH_M = 0.03  # a part within this distance (xy) of one named in the previous estimate() keeps its name

    def _name_parts(self, out: list) -> None:
        """Names are "<part_id>#<k>". Within one Estimator they are stable across estimate() calls: a part of the same class
        within NAME_MATCH_M of a previously named one keeps that name; new parts take the smallest free index (ordered by
        position, so the first estimate is deterministic). Names are NOT stable across Estimators."""
        prev = getattr(self, "_named", [])
        out.sort(key=lambda p: (p.spec.part_id, p.pos[0], p.pos[1]))
        used: set = set()
        for cls in sorted({p.spec.part_id for p in out}):
            cur = [p for p in out if p.spec.part_id == cls]
            old = [q for q in prev if q[0] == cls]
            if cur and old:
                cost = np.array([[np.linalg.norm(p.pos[:2] - q[2]) for q in old] for p in cur])
                cost[cost > self.NAME_MATCH_M] = 1e3
                for a, b in zip(*linear_sum_assignment(cost)):
                    if cost[a, b] < 1e2:
                        cur[a].name = old[b][1]
                        used.add(old[b][1])
            k = 0
            for p in cur:
                if not p.name:
                    while f"{cls}#{k}" in used:
                        k += 1
                    p.name = f"{cls}#{k}"
                    used.add(p.name)
        out.sort(key=lambda p: (p.spec.part_id, p.name))
        self._named = [(p.spec.part_id, p.name, p.pos[:2].copy()) for p in out]

    def _fit_track(self, t: Track) -> PartEstimate | None:
        votes: dict = {}
        lab_votes: dict = {}
        for vi, d in t.members:
            kc = np.mean([k[2] for k in d.kps.values()]) if d.kps else 0.0
            votes[d.cls] = votes.get(d.cls, 0.0) + d.conf * kc
            if d.pose_label:
                lab_votes[d.pose_label] = lab_votes.get(d.pose_label, 0.0) + d.conf * kc
        classes = sorted(votes, key=lambda c: -votes[c])
        shape = t.shape
        labels = sorted((l for l in lab_votes if l in LABELS[shape]), key=lambda l: -lab_votes[l])
        if not labels:
            labels = [DEFAULT_LABEL[shape]]
        for l in LABELS[shape]:
            if l not in labels:
                labels.append(l)
        vobs = []
        n_exact = 0
        for vi, d in sorted(t.members, key=lambda m: not self.views[m[0]].exact):
            v = self.views[vi]
            vobs.append((v.cam, d.kps, self._sigma(v)))
            n_exact += v.exact
        best = None
        tried = 0
        total_kc = sum(votes.values())
        for ci, cls in enumerate(classes[:2]):
            spec = KIT[cls]
            for li, lab in enumerate(labels):
                if tried >= 1 and li >= 1 and best is not None and best[0].rms_px < 3.0 and best[0].cost / max(best[0].n_obs, 1) < 6:
                    break  # the first label explains the data
                f = fit_part(spec, lab, vobs)
                tried += 1
                if f is None:
                    continue
                n = max(f.n_obs, 1)
                score = f.cost / n + (0.0 if li == 0 else 1.0) + (0.0 if ci == 0 else 1.5 * (1.0 - votes[cls] / total_kc))
                if best is None or score < best[1]:
                    best = (f, score, cls)
        if best is None:
            return None
        f, score, cls = best
        if self.use_masks:
            f = self._refine_masks(t, f) or f
        kc = np.mean([np.mean([k[2] for k in d.kps.values()]) for _, d in t.members if d.kps])
        conf = float(np.clip(kc * min(1.0, f.n_obs / 6) * math.exp(-(f.rms_px / 6) ** 2) * (1.0 if f.label == labels[0] else 0.7), 0, 1))
        pe = PartEstimate("", f.spec, f.pos, f.R, f.label, conf, f.n_views, f.rms_px, f.xy_std_mm, votes,
                          tuple(sorted({self.views[vi].name for vi, _ in t.members})))
        pe.cls_best = cls
        pe.yaw_std_deg = f.yaw_std_deg
        pe.axis_std_deg = f.axis_std_deg
        pe.ambiguous = f.ambiguous
        pe.n_exact = n_exact
        pe.n_members = len(t.members)
        member_views = {vi for vi, _ in t.members}
        expected = 0
        for vi, v in enumerate(self.views):
            if vi in member_views:
                continue
            uv = _proj(v.cam, pe.pos[None])[0]
            front = (pe.pos - v.cam.pos) @ (-v.cam.R[:, 2]) > 0.05
            if front and 15 < uv[0] < 625 and 15 < uv[1] < 345:
                expected += 1
        pe.expected = expected
        det_conf = float(np.mean([d.conf * np.mean([k[2] for k in d.kps.values()]) for _, d in t.members if d.kps]))
        pe.det_conf = det_conf
        if pe.n_members == 1 and expected >= 2 and det_conf < self.min_single_conf:
            return None  # a weak sighting that two or more other views should confirm but do not
        pe.conf = float(pe.conf * (1.0 if expected == 0 else min(1.0, (pe.n_members + 0.5) / (pe.n_members + expected))))
        return pe

    def _refine_masks(self, t: Track, f: PartFit) -> PartFit | None:
        """Add the silhouette term (render-and-compare on the CAD hulls) to the keypoint fit, starting from it."""
        mobs, vobs = [], []
        comps = part_components(f.spec)
        for vi, d in t.members:
            v = self.views[vi]
            if d.mask is None:
                continue
            mo = make_mask_obs(d.mask, sigma=self.mask_sigma * (1.0 if v.exact else 1.5))
            if mo is None:
                continue
            r = mask_residual(v.cam, mo, f.pos, f.R, comps)
            n1 = len(r) - len(mo.contour)
            if np.mean(np.abs(r[:n1])) * mo.sigma > self.mask_gate_px:
                continue  # the silhouette disagrees with the keypoint pose: occluded or merged mask, skip it
            mobs.append((v.cam, mo))
        if not mobs:
            return None
        base = f.p
        if f.spec.shape == "bolt":
            starts = [np.append(base, e) for e in (0.0, math.pi / 6)]
        else:
            starts = [base]
        vobs = [(self.views[vi].cam, d.kps, self._sigma(self.views[vi])) for vi, d in t.members]
        best = None
        for p0 in starts:
            g = fit_part(f.spec, f.label, vobs, mobs=mobs, init=p0)
            if g is not None and (best is None or g.cost < best.cost):
                best = g
        if best is None:
            return None
        if np.linalg.norm(best.pos[:2] - f.pos[:2]) > 0.02:
            return None  # a refinement that moves the part by more than 2 cm is a bad match, keep the keypoints
        best.n_obs, best.rms_px = f.n_obs, f.rms_px
        return best

    # ---------------------------------------------------------------- output
    def scene_state(self, est: Estimate, goals: list | None = None, min_conf: float = 0.0) -> SceneState:
        parts = {p.name: PartState(p.name, p.spec, p.pos.copy(), p.R.copy()) for p in est.parts if p.conf >= min_conf}
        seats = seats_for(est.fixture)
        sc = SceneState(parts, seats, goals or [])
        sc.extra = {"conf": {p.name: p.conf for p in est.parts if p.conf >= min_conf},
                    "labels": {p.name: p.label for p in est.parts if p.conf >= min_conf},
                    "xy_std_mm": {p.name: p.xy_std_mm for p in est.parts if p.conf >= min_conf},
                    "yaw_std_deg": {p.name: p.yaw_std_deg for p in est.parts if p.conf >= min_conf},
                    "axis_std_deg": {p.name: p.axis_std_deg for p in est.parts if p.conf >= min_conf},
                    "ambiguous": {p.name: p.ambiguous for p in est.parts if p.conf >= min_conf},
                    "fixture_ok": est.fixture_ok, "fixture_inliers": est.fixture_inliers, "side": est.side_info}
        return sc
