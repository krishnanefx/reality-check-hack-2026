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
from .perception import KIT, Camera, WristCameraModel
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


def ray_point_distance(cam: Camera, uv, p: np.ndarray) -> float:
    d = cam.rays(np.array([uv], float))[0]
    d = d / np.linalg.norm(d)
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


@dataclass
class FixtureFit:
    pose: FixturePose
    n_inliers: int
    rms_px: float
    ok: bool


def fit_fixture(views: list, thr_px: float = 7.0, rng_seed: int = 0) -> FixtureFit:
    """Fixture pose from the keypoints of the given (exact-camera) views."""
    obs = []  # (view idx, local xyz, uv, weight)
    for vi, v in enumerate(views):
        fx = [d for d in v.dets if d.cls == "fixture"]
        if not fx:
            continue
        d = max(fx, key=lambda d: d.conf)
        for k, (u, w, c) in d.kps.items():
            if k in FIXTURE_LOCAL and c >= MIN_KP_CONF:
                obs.append((vi, FIXTURE_LOCAL[k], np.array([u, w]), math.sqrt(c) / v.sigma))
    if len(obs) < 3:
        return FixtureFit(FixturePose(*NOMINAL_XY, NOMINAL_YAW), 0, 0.0, False)
    L = np.array([o[1] for o in obs])
    UV = np.array([o[2] for o in obs])
    Wt = np.array([o[3] for o in obs])
    VI = np.array([o[0] for o in obs])
    cams = [v.cam for v in views]
    plane = np.zeros((len(obs), 2))
    for i, o in enumerate(obs):  # world xy of each keypoint if the view is right about its height
        plane[i] = cams[o[0]].to_plane(UV[i:i + 1], L[i, 2])[0][:2]

    def reproj(p, idx=None) -> np.ndarray:
        pts = _fx_world(p, L)
        err = np.zeros(len(obs))
        for vi in set(VI.tolist()):
            m = VI == vi
            err[m] = np.linalg.norm(cams[vi].project(pts[m]) - UV[m], axis=1)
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
        if score > best:
            best, best_p = score, p
    if best_p is None:
        return FixtureFit(FixturePose(*NOMINAL_XY, NOMINAL_YAW), 0, 0.0, False)
    p = best_p
    for _ in range(2):
        e = reproj(p)
        keep = e < 2.5 * thr_px

        def res(q):
            pts = _fx_world(q, L[keep])
            out = []
            for vi in set(VI[keep].tolist()):
                m = VI[keep] == vi
                out.append(((cams[vi].project(pts[m]) - UV[keep][m]) * Wt[keep][m][:, None]).ravel())
            return np.concatenate(out)

        if keep.sum() < 3:
            break
        r = least_squares(res, p, loss="soft_l1", f_scale=2.0)
        p = r.x
    e = reproj(p)
    inl = e < thr_px
    rms = float(np.sqrt(np.mean(e[inl] ** 2))) if inl.any() else 99.0
    return FixtureFit(FixturePose(float(p[0]), float(p[1]), wrap(float(p[2]))), int(inl.sum()), rms, bool(inl.sum() >= 4))


# ---------------------------------------------------------------------------------------------- side camera
def calibrate_side(nom: Camera, pts3d: np.ndarray, uv: np.ndarray, w: np.ndarray,
                   pos_sigma: float = 0.06, rot_sigma_deg: float = 4.5) -> tuple[Camera, float, int]:
    """Robust PnP of a jittered tripod camera from known world points. Returns camera, rms px (inliers), n."""
    pts3d, uv, w = np.asarray(pts3d, float), np.asarray(uv, float), np.asarray(w, float)

    def cam_of(q):
        return jitter_camera(nom, q[:3], q[3:])

    def res(q):
        r = (cam_of(q).project(pts3d) - uv) * w[:, None]
        pri = np.concatenate([q[:3] / pos_sigma, q[3:] / math.radians(rot_sigma_deg)])
        return np.concatenate([r.ravel(), pri])

    q = np.zeros(6)
    for _ in range(2):
        q = least_squares(res, q, loss="soft_l1", f_scale=2.0).x
    e = np.linalg.norm(cam_of(q).project(pts3d) - uv, axis=1)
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
        rho = 0.5 * s.across_flats * 1.07
        head = np.vstack([_ring(rho, s.under_head_x), _ring(rho, s.under_head_x + s.head_height)])
        shank = np.vstack([_ring(0.5 * s.diameter, s.tip_x), _ring(0.5 * s.diameter, s.under_head_x)])
        return {"head": head, "shank": shank}
    if s.shape == "nut":
        r = s.across_flats / math.sqrt(3)
        a = np.linspace(0, 2 * math.pi, 6, endpoint=False)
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
    if mode == "raised_flat":
        return p[:3].copy(), rz(p[3] if spec.shape == "nut" else 0.0)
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
    polys = [_hull_ccw(cam.project(pos + c @ R.T)) for c in comps]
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
    yaw_std_deg: float = float("nan")


def fit_part(spec: PartSpec, label: str, vobs: list, sigma_prior_contact: float = 0.002, mobs: list | None = None,
             init: np.ndarray | None = None, *, on_table: bool = True) -> PartFit | None:
    """vobs: [(Camera, {kp: (u, v, w)}, sigma)]. Robust LS over the label's pose manifold with contact priors."""
    mode = MODES[spec.shape][label]
    if not on_table:
        mode = "free" if spec.shape == "bolt" else "raised_flat" if label == "flat" else "edge"
    body = bolt_body_points(spec) if spec.shape == "bolt" else nut_body_points(spec)
    vobs = [(c, {k: v for k, v in kp.items() if k in body and v[2] >= MIN_KP_CONF}, s) for c, kp, s in vobs]
    vobs = [v for v in vobs if v[1]]
    nobs = sum(len(v[1]) for v in vobs)
    if nobs == 0:
        return None
    cv = contact_vertices(spec)
    comps = part_components(spec) if mobs else None
    flat_c = _flat_candidates(spec.across_flats) if spec.shape == "nut" else None
    face_body = np.array([body["face_a"], body["face_b"]]) if spec.shape != "bolt" else None
    prepared = []
    for cam, kp, sig in vobs:
        names = [k for k in kp if k != "flat" and (face_body is None or k not in ("face_a", "face_b"))]
        main = (np.array([body[k] for k in names]), np.array([kp[k][:2] for k in names]),
                np.array([math.sqrt(kp[k][2]) for k in names]) / sig) if names else None
        fk = [k for k in ("face_a", "face_b") if k in kp] if face_body is not None else []
        faces = (np.array([0 if k == "face_a" else 1 for k in fk]), np.array([kp[k][:2] for k in fk]),
                 np.array([math.sqrt(kp[k][2]) for k in fk]) / sig) if fk else None
        flat = (np.array(kp["flat"][:2]), math.sqrt(kp["flat"][2]), sig) if "flat" in kp else None
        prepared.append((cam, main, faces, flat))

    def res(p):
        pos, R = _pose_from(spec, mode, p)
        out = []
        for cam, main, faces, flat in prepared:
            if main is not None:
                local, uv, w = main
                pts = pos + local @ R.T
                out.append(((cam.project(pts) - uv) * w[:, None]).ravel())
            if faces is not None:
                i, uvf, wf = faces
                pa = cam.project(pos + face_body @ R.T)
                r1 = (pa[i] - uvf) * wf[:, None]
                r2 = (pa[1 - i] - uvf) * wf[:, None]
                out.append((r1 if (r1 ** 2).sum() <= (r2 ** 2).sum() else r2).ravel())
            if flat is not None:
                uvk, sqrt_conf, sig = flat
                cand = cam.project(pos + flat_c @ R.T)
                j = int(np.argmin(np.sum((cand - uvk) ** 2, 1)))
                out.append((cand[j] - uvk) * sqrt_conf / sig)
        if on_table and mode in ("free", "edge"):
            if spec.shape == "bolt":
                zh = (pos + cv["head"] @ R.T)[:, 2].min()
                zs = (pos + cv["shank"] @ R.T)[:, 2].min()
                if label == "lying":
                    out.append(np.array([zh / sigma_prior_contact, zs / sigma_prior_contact]))
                else:
                    zm = min(zh, zs)
                    out.append(np.array([min(zm, 0.0) / 0.0015, zm / 0.03]))
            else:
                zm = (pos + cv["all"] @ R.T)[:, 2].min()
                out.append(np.array([zm / sigma_prior_contact]))
        if mobs:
            for cam, mo in mobs:
                out.append(mask_residual(cam, mo, pos, R, comps))
        if not on_table and init is not None:
            out.append((p[:3] - init[:3]) / 0.08)
        return np.concatenate(out)

    inits = [init] if init is not None else _inits(spec, mode, label, vobs, body)
    best = None
    for p0 in inits:
        try:
            r = least_squares(res, p0, loss="soft_l1", f_scale=2.0, max_nfev=60 if init is None else 30)
        except Exception:  # noqa: BLE001
            continue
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
                cand = cam.project(pos + flat_c @ R.T)
                errs.append(float(np.min(np.linalg.norm(cand - np.array(v[:2]), axis=1))))
            elif k in body:
                q = body[k] if (spec.shape == "bolt" or k not in ("face_a", "face_b")) else body[k]
                e = np.linalg.norm(cam.project((pos + R @ q)[None])[0] - np.array(v[:2]))
                if spec.shape != "bolt" and k in ("face_a", "face_b"):
                    o = body["face_b" if k == "face_a" else "face_a"]
                    e = min(e, np.linalg.norm(cam.project((pos + R @ o)[None])[0] - np.array(v[:2])))
                errs.append(float(e))
    errs = np.array(errs)
    inl = errs[errs < 8.0]
    rms = float(np.sqrt(np.mean(inl ** 2))) if len(inl) else 99.0
    try:
        cov = np.linalg.inv(best.jac.T @ best.jac + 1e-9 * np.eye(len(best.x)))
        xy_std = float(math.sqrt(max(cov[0, 0] + cov[1, 1], 0.0))) * 1000
        yaw_std = (math.degrees(math.sqrt(max(cov[2, 2], 0.0))) if (spec.shape == "nut" and mode == "flat") else float("nan"))
    except np.linalg.LinAlgError:
        xy_std, yaw_std = 99.0, float("nan")
    return PartFit(spec, label, pos, R, float(best.cost), rms, len(errs), xy_std, len(vobs), best.x, yaw_std)


def _plane_pt(cam: Camera, uv, z: float) -> np.ndarray:
    return cam.to_plane(np.array([uv], float), z)[0]


def update_part(part: PartState, seed: tuple[np.ndarray, np.ndarray], views: list) -> PartFit | None:
    """Refit a tracked part without forcing contact with the table when the arm lifts it."""
    if len(views) < 2:
        return None
    pos, R = seed
    spec = part.spec
    vobs = [(cam, d.kps, sig) for cam, d, sig in views]
    if spec.shape == "bolt":
        a = R[:, 0]
        init = np.r_[pos, math.atan2(a[1], a[0]), math.asin(float(np.clip(a[2], -1, 1)))]
        options = [("lying", init)]
    else:
        options = [("flat", np.r_[pos, math.atan2(R[1, 0], R[0, 0])])]
        if any(d.pose_label == "on_edge" for _, d, _ in views):
            edge_yaw = math.atan2(R[0, 2], -R[1, 2])
            options.extend(("on_edge", np.r_[pos, yaw, 0.]) for yaw in (edge_yaw, edge_yaw + math.pi / 2))
    fits = [fit_part(spec, label, vobs, init=init, on_table=False) for label, init in options]
    valid = [f for f in fits if f is not None and f.rms_px < 6. and f.cost / f.n_obs < 9.
             and -.01 <= f.pos[2] <= .7 and np.linalg.norm(f.pos - pos) < .16]
    return min(valid, key=lambda f: f.cost) if valid else None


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
    yaw_std_deg: float = float("nan")


@dataclass
class Estimate:
    fixture: FixturePose
    fixture_ok: bool
    fixture_inliers: int
    parts: list
    cams: dict  # view index -> Camera used
    side_info: dict
    wrist_fixture_ok: bool = False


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
        exact = [v for v in views if v.exact]
        for v in views:
            if not v.exact:
                v.cam = v.base_cam
        fx = fit_fixture(exact if exact else views)
        wrist_ok = fx.ok and any(v.name == "wrist" for v in exact)
        if not fx.ok:
            sides = [v for v in views if not v.exact]
            if len(sides) >= 2:
                side_fit = fit_fixture(sides)
                if side_fit.ok and all(self._supports_fixture(v, side_fit.pose) for v in sides):
                    fx = side_fit
        side_info = {}
        self._calibrate_sides(fx, side_info)
        parts = self._parts(fx)
        if self.refine_with_parts and parts:
            self._calibrate_sides(fx, side_info, anchors=parts)
            parts = self._parts(fx)
        return Estimate(fx.pose, fx.ok, fx.n_inliers, parts, {i: v.cam for i, v in enumerate(views)}, side_info, wrist_ok)

    @staticmethod
    def _supports_fixture(view: View, pose: FixturePose) -> bool:
        detections = [d for d in view.dets if d.cls == "fixture"]
        if not detections:
            return False
        d = max(detections, key=lambda d: d.conf)
        keys = [k for k, kp in d.kps.items() if k in FIXTURE_LOCAL and kp[2] >= MIN_KP_CONF]
        if len(keys) < 3:
            return False
        xyz = _fx_world([pose.x, pose.y, pose.yaw], np.array([FIXTURE_LOCAL[k] for k in keys]))
        errors = np.linalg.norm(view.cam.project(xyz) - np.array([d.kps[k][:2] for k in keys]), axis=1)
        return np.count_nonzero(errors < 7.) >= 3

    def _calibrate_sides(self, fx: FixtureFit, info: dict, anchors: list | None = None) -> None:
        for name in ("left", "right"):
            vs = [v for v in self.views if v.name == name and not v.exact]
            if not vs:
                continue
            pts, uv, w = [], [], []
            # one calibration per camera name (the tripod does not move), pooled over its views
            for v in vs:
                for d in v.dets:
                    if d.cls == "fixture" and fx.ok:
                        for k, (u, vv, c) in d.kps.items():
                            if k in FIXTURE_LOCAL and c >= MIN_KP_CONF:
                                pts.append(_fx_world([fx.pose.x, fx.pose.y, fx.pose.yaw], FIXTURE_LOCAL[k][None])[0])
                                uv.append([u, vv])
                                w.append(math.sqrt(c) / 2.0)
                    elif anchors:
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
                for v in vs:
                    v.cam = cam
                info[name] = {"rms_px": rms, "n": n}

    # ---------------------------------------------------------------- parts
    def _rough_point(self, v: View, d: Detection, spec: PartSpec) -> np.ndarray | None:
        uvs = [k[:2] for k in d.kps.values() if k[2] >= MIN_KP_CONF]
        if not uvs:
            return None
        uv = np.mean(uvs, axis=0)
        z = prior_centre_z(spec, d.pose_label or DEFAULT_LABEL[spec.shape])
        return _plane_pt(v.cam, uv, z)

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
        # stable names: by class then position
        out.sort(key=lambda p: (p.spec.part_id, p.pos[0], p.pos[1]))
        cnt: dict = {}
        for p in out:
            k = cnt.get(p.spec.part_id, 0)
            cnt[p.spec.part_id] = k + 1
            p.name = f"{p.spec.part_id}#{k}"
        return out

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
            vobs.append((v.cam, d.kps, v.sigma))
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
                score = f.cost / n + (0.0 if li == 0 else 1.0) + (0.0 if ci == 0 else 1.5 * votes[cls] / total_kc)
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
        pe.n_exact = n_exact
        pe.n_members = len(t.members)
        member_views = {vi for vi, _ in t.members}
        expected = 0
        for vi, v in enumerate(self.views):
            if vi in member_views:
                continue
            uv = v.cam.project(pe.pos[None])[0]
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
        vobs = [(self.views[vi].cam, d.kps, self.views[vi].sigma) for vi, d in t.members]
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
                    "fixture_ok": est.fixture_ok, "fixture_inliers": est.fixture_inliers,
                    "wrist_fixture_ok": est.wrist_fixture_ok, "side": est.side_info}
        return sc
