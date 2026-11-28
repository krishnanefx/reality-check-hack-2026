"""Measure fixture consistency on the real camera images without changing the policy."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import differential_evolution, minimize
from scipy.spatial.transform import Rotation

from tools.real_check.extract_real import CAMS
from policy.fixture_geom import FixturePose, NOMINAL_XY, NOMINAL_YAW, seats_for
from policy.perception import Camera, WristCameraModel, cyan_mask, fit_fixture, silhouette

CAL = json.loads((Path(__file__).resolve().parents[2] / "policy/cell_cameras.json").read_text())
NOMINAL = FixturePose(*NOMINAL_XY, NOMINAL_YAW)
SIDE_CROPS = {"left": (175, 160, 450, 342), "right": (215, 105, 430, 290)}
BOUNDS = [(-100, 100)] * 3 + [(-12, 12)] * 3  # mm, degrees
PAD_CHECKS = {
    "left": (60, {"left": (386, 82), "right": (511, 60)}, (167, 0, 553, 340)),
    "right": (79, {"left": (360, 111), "right": (448, 106)}, (205, 0, 512, 320)),
}


def summary(values):
    a = np.asarray(values)
    return dict(zip(("min", "p05", "p25", "median", "p75", "p95", "max"),
                    np.percentile(a, [0, 5, 25, 50, 75, 95, 100], axis=0).tolist()))


def rgb(path):
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"))


def iou(a, b):
    union = np.count_nonzero(a | b)
    return np.count_nonzero(a & b) / union if union else 0.0


def side_camera(name):
    record = CAL["cameras"][name]
    x, y = np.asarray(record["xyaxes"]).reshape(2, 3)
    x = x / np.linalg.norm(x)
    z = np.cross(x, y)
    z = z / np.linalg.norm(z)
    return Camera(np.asarray(record["pos"]), np.column_stack((x, np.cross(z, x), z)), record["fovy"])


def corrected(cam, delta):
    shift, angle = np.asarray(delta).reshape(2, 3)
    return Camera(cam.pos + shift / 1000, Rotation.from_rotvec(angle, degrees=True).as_matrix() @ cam.R, cam.fovy)


def roi_slices(cam):
    x0, y0, x1, y1 = SIDE_CROPS[cam]
    return np.s_[y0:y1, x0:x1]


def roi_mask(mask, cam):
    roi = roi_slices(cam)
    out = np.zeros_like(mask)
    out[roi] = mask[roi]
    return out


def fit_sides(real, arm, output):
    results = {}
    for name in CAMS[1:]:
        cam = side_camera(name)
        masks_raw = [cyan_mask(rgb(folder / f"{name}.jpg")) for folder, _ in real]
        roi = roi_slices(name)
        masks = [m[roi] for m in masks_raw]
        base = silhouette(cam, NOMINAL)
        pooled = np.mean(masks, axis=0)
        pooled_area = pooled.sum()

        def projected_roi(delta):
            return silhouette(corrected(cam, delta), NOMINAL)[roi]

        def overlap(delta):
            pred = projected_roi(delta)
            intersect = pooled[pred].sum()
            union = pooled_area + pred.sum() - intersect
            return -intersect / union if union else 0.0

        shared = differential_evolution(overlap, BOUNDS, rng=np.random.default_rng(54),
                                        maxiter=90, popsize=9, tol=0.003, polish=False).x
        shared_cam = corrected(cam, shared)
        shared_mask = silhouette(shared_cam, NOMINAL)
        individual, individual_iou = [], []
        for mask in masks:
            def objective(delta):
                return -iou(mask, projected_roi(delta))

            result = minimize(objective, shared, method="Powell", bounds=BOUNDS, options={"maxiter": 25})
            best = result.x if result.fun < objective(shared) else shared
            individual.append(best.tolist())
            individual_iou.append(-objective(best))
        results[name] = {
            "nominal_iou_full": summary([iou(base, m) for m in masks_raw]),
            "nominal_iou_roi": summary([iou(base[roi], m) for m in masks]),
            "shared_iou_roi": summary([iou(shared_mask[roi], m) for m in masks]),
            "shared_iou_full": summary([iou(shared_mask, m) for m in masks_raw]),
            "correction": shared.tolist(),
            "rotation_magnitude_deg": float(np.linalg.norm(shared[3:])),
            "individual_corrections": summary(individual),
            "individual_iou_roi": summary(individual_iou),
            "individual_near_bound": int(np.any(np.abs(individual) >= np.array(BOUNDS)[:, 1] - 0.1, axis=1).sum()),
            "episodes": [dict(episode_index=meta["episode_index"], correction=d, iou_roi=s)
                         for (_, meta), d, s in zip(real, individual, individual_iou)],
        }
        scores = np.array([iou(shared_mask[roi], m) for m in masks])
        for label, index in (("median", np.argmin(np.abs(scores - np.median(scores)))), ("worst", np.argmin(scores))):
            folder, meta = real[index]
            xyz = gripper_points(arm, meta) if arm else None
            mask = roi_mask(masks_raw[index], name)
            before = overlay(rgb(folder / f"{name}.jpg"), mask, cam, NOMINAL, xyz)
            after = overlay(rgb(folder / f"{name}.jpg"), mask, shared_cam, NOMINAL, xyz)
            write_pair(before, after, output / f"{name}_{label}.png",
                       (f"Episode {meta['episode_index']} | nominal IoU {iou(base[roi], masks[index]):.3f}",
                        f"Shared correction | IoU {scores[index]:.3f}"), SIDE_CROPS[name])
        if arm:
            ep, observed, crop = PAD_CHECKS[name]
            count_before, count_after = 0, 0
            for folder, meta in real:
                xyz = gripper_points(arm, meta)
                count_before += any_in_frame(cam, xyz)
                count_after += any_in_frame(shared_cam, xyz)
                if meta["episode_index"] == ep:
                    img = rgb(folder / f"{name}.jpg")
                    mask = roi_mask(cyan_mask(img), name)
                    pads = gripper_points(arm, meta, observed.keys())
                    obs_uv = np.asarray(list(observed.values()))
                    nominal_uv, corrected_uv = cam.project(pads), shared_cam.project(pads)
                    results[name]["pad_center_check"] = {
                        "episode_index": ep, "observed_px": obs_uv.tolist(),
                        "nominal_px": nominal_uv.tolist(), "corrected_px": corrected_uv.tolist(),
                        "nominal_errors_px": np.linalg.norm(obs_uv - nominal_uv, axis=1).tolist(),
                        "corrected_errors_px": np.linalg.norm(obs_uv - corrected_uv, axis=1).tolist(),
                    }
                    write_pair(overlay(img, mask, cam, NOMINAL, xyz, nominal_uv, obs_uv),
                               overlay(img, mask, shared_cam, NOMINAL, xyz, corrected_uv, obs_uv),
                               output / f"{name}_gripper.png",
                               (f"Episode {ep} | nominal gripper FK", "Shared correction | gripper FK"), crop)
            results[name]["frames_with_gripper_body_in_image"] = {"nominal": count_before, "corrected": count_after}
    return results


def gripper_points(model, meta, pad_names=None):
    data = mujoco.MjData(model)
    data.qpos[:6] = meta["joint_angles"]
    mujoco.mj_kinematics(model, data)
    if pad_names is not None:
        return np.asarray([data.geom_xpos[int(model.body(f"gripper/{side}_pad").geomadr[0])]
                           for side in pad_names])
    ids = [i for i in range(model.nbody)
           if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or "").startswith("gripper/")]
    if not ids:
        raise ValueError("No gripper/ bodies in supplied arm model")
    return data.xpos[ids].copy()


def any_in_frame(cam, xyz):
    front = ((xyz - cam.pos) @ cam.R)[:, 2] < -1e-5
    uv = cam.project(xyz[front])
    return int(np.any(((uv >= 0) & (uv < [640, 360])).all(axis=1)))


def overlay(img, mask, cam, pose, xyz=None, pad_uv=None, observed_uv=None):
    img = img.copy()
    img[mask] = (0.65 * img[mask] + 0.35 * np.array([255, 0, 255])).astype(np.uint8)
    contours, _ = cv2.findContours(silhouette(cam, pose).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, contours, -1, (255, 195, 0), 2)
    seats = [(s.xy[0], s.xy[1], s.floor_z if s.kind == "tray" else s.top_z) for s in seats_for(pose).values()]
    for points, color in ((seats, (255, 255, 255)), (xyz, (65, 255, 30))):
        if points is None:
            continue
        points = np.asarray(points)
        front = ((points - cam.pos) @ cam.R)[:, 2] < -1e-5
        for u, v in np.rint(cam.project(points[front])).astype(int):
            if 0 <= u < img.shape[1] and 0 <= v < img.shape[0]:
                cv2.circle(img, (u, v), 3, color, 1)
    if pad_uv is not None:
        for u, v in np.rint(pad_uv).astype(int):
            cv2.drawMarker(img, (u, v), (65, 255, 30), cv2.MARKER_CROSS, 12, 2)
        for u, v in observed_uv:
            cv2.drawMarker(img, (u, v), (255, 255, 255), cv2.MARKER_TILTED_CROSS, 12, 2)
    return Image.fromarray(img)


def write_pair(before, after, path, labels, crop=None):
    images = [im.crop(crop) if crop else im.resize((320, 180), Image.Resampling.LANCZOS) for im in (before, after)]
    w, h = images[0].size
    panel = Image.new("RGB", (2 * w, h + 22), "#181818")
    draw = ImageDraw.Draw(panel)
    for i, (im, label) in enumerate(zip(images, labels)):
        panel.paste(im, (i * w, 0))
        draw.text((i * w + 4, h + 4), label, fill="white")
    panel.save(path, optimize=True)


def fit_wrist(real, arm, output):
    model = WristCameraModel(arm)
    results = []
    for folder, meta in real:
        img = rgb(folder / "wrist.jpg")
        mask = cyan_mask(img)
        cam = model.at(meta["joint_angles"])
        pose, fit_iou = fit_fixture(img, cam)
        yaw = (np.degrees(pose.yaw - NOMINAL.yaw) + 180) % 360 - 180
        nominal_iou = iou(silhouette(cam, NOMINAL), mask)
        ep = meta["episode_index"]
        results.append(dict(episode_index=ep, offsets=[(pose.x - NOMINAL.x) * 1000, (pose.y - NOMINAL.y) * 1000, yaw],
                            nominal_iou=nominal_iou, fitted_iou=fit_iou))
        write_pair(overlay(img, mask, cam, NOMINAL), overlay(img, mask, cam, pose),
                   output / f"wrist_{ep:03d}.png",
                   (f"Episode {ep} | nominal IoU {nominal_iou:.3f}", f"Fixture fit | IoU {fit_iou:.3f}"))
    return dict(offsets=summary([x["offsets"] for x in results]),
                max_absolute_offsets=np.abs([x["offsets"] for x in results]).max(axis=0).tolist(),
                nominal_iou=summary([x["nominal_iou"] for x in results]),
                fitted_iou=summary([x["fitted_iou"] for x in results]),
                high_iou_frames=sum(e["fitted_iou"] >= 0.65 for e in results),
                high_iou_offsets=summary([e["offsets"] for e in results if e["fitted_iou"] >= 0.65])
                if any(e["fitted_iou"] >= 0.65 for e in results) else None, episodes=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", type=Path, default=Path("data/real"))
    parser.add_argument("--arm", type=Path, help="Calibrated arm.mjb exported by tools/export_arm.py")
    parser.add_argument("--out", type=Path, default=Path("data/real-check-geometry"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    real = [(p.parent, json.loads(p.read_text())) for p in sorted(args.real.glob("*_0000/meta.json"))]
    if not real:
        parser.error(f"No frame-0 metadata in {args.real}")
    arm = mujoco.MjModel.from_binary_path(str(args.arm)) if args.arm else None
    err = np.max(np.abs(np.asarray([meta["joint_angles"] for _, meta in real]) - CAL["home_q"]), axis=1)
    numbers = {"frame_0": len(real), "max_abs_joint_delta_from_home_rad": summary(err),
               "not_home_0p05_rad": int(np.count_nonzero(err > 0.05)),
               "side_cameras": fit_sides(real, arm, args.out),
               "wrist": fit_wrist(real, arm, args.out) if arm else None}
    (args.out / "geometry.json").write_text(json.dumps(numbers, indent=2) + "\n")
    for group in [*numbers["side_cameras"].values(), numbers["wrist"]]:
        if group:
            group.pop("episodes")
    print(json.dumps(numbers, indent=2))


if __name__ == "__main__":
    main()
