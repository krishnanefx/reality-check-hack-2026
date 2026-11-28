"""Compute per-camera image statistics, HSV histograms, and pilot augmentation bounds."""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import convolve
from scipy.spatial.distance import jensenshannon

from policy.perception import cyan_mask
from tools.real_check.extract_real import CAMS
from tools.real_check.geometry import rgb, summary, write_pair

# Hand-selected interior patches on two frame-0 scenes with different lighting.
# Coordinates are (x0, y0, x1, y1) in the original image, with exclusive ends.
REAL_PATCHES = {
    "000_0000": {
        "wrist": {"fixture": [(243, 64, 261, 145), (302, 57, 340, 76), (300, 117, 340, 138)]},
        "left": {"fixture": [(214, 222, 270, 271), (297, 212, 353, 243), (346, 285, 361, 296)],
                 "parts": [(313, 343, 330, 355)]},
        "right": {"fixture": [(273, 170, 300, 184), (322, 211, 339, 230), (291, 232, 319, 244)],
                  "parts": [(451, 227, 481, 237)]},
    },
    "085_0000": {
        "wrist": {"fixture": [(243, 64, 261, 145), (302, 57, 340, 76), (300, 117, 340, 138)]},
        "left": {"fixture": [(214, 222, 270, 271), (297, 212, 353, 243), (346, 285, 361, 296)],
                 "parts": [(150, 342, 161, 348)]},
        "right": {"fixture": [(273, 170, 300, 184), (322, 211, 339, 230), (291, 232, 319, 244)],
                  "parts": [(394, 279, 406, 283)]},
    },
}
WRIST_PART_PATCHES = {
    "000_0020": [(155, 14, 202, 22)],
    "000_0040": [(309, 95, 319, 105)],
    "000_0060": [(390, 111, 409, 121)],
    "030_0040": [(273, 120, 280, 126)],
    "045_0040": [(263, 118, 278, 125)],
    "085_0020": [(272, 28, 280, 34)],
    "085_0040": [(306, 157, 313, 168)],
}
STARTER_PATCHES = {
    "wrist": {"fixture": [(223, 55, 238, 85), (285, 59, 312, 70), (301, 109, 330, 121)],
              "parts": [(373, 106, 382, 116)]},
    "left": {"fixture": [(245, 203, 324, 219), (343, 202, 364, 231), (390, 254, 406, 264)]},
    "right": {"fixture": [(261, 155, 278, 164), (295, 229, 313, 236), (337, 187, 346, 195)],
              "parts": [(238, 170, 245, 179)]},
}
PAIR_CROPS = {"wrist": (140, 0, 500, 255), "left": (165, 146, 490, 360), "right": (170, 106, 517, 334)}
HSV_EDGES = [np.arange(0, 181, 10), np.arange(0, 257, 16), np.arange(0, 257, 16)]
NOISE_KERNEL = np.outer([1, -2, 1], [1, -2, 1])


def patch_mask(shape, boxes):
    mask = np.zeros(shape, dtype=bool)
    for x0, y0, x1, y1 in boxes:
        mask[y0:y1, x0:x1] = True
    return mask


def metrics(img):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    q05, q50, q95 = np.percentile(gray, [5, 50, 95])
    green = img[:, :, 1].mean()
    # On low-gradient pixels only, the high-pass MAD is less affected by edges and texture.
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    grad = dx * dx + dy * dy
    smooth = grad <= np.percentile(grad, 20)
    high_pass = convolve(gray, NOISE_KERNEL)
    vals = high_pass[1:-1, 1:-1][smooth[1:-1, 1:-1]]
    diffs_x = np.abs(np.diff(gray, axis=1))
    diffs_y = np.abs(np.diff(gray, axis=0))
    bx = np.arange(1, gray.shape[1]) % 8 == 0
    by = np.arange(1, gray.shape[0]) % 8 == 0
    boundary = (diffs_x[:, bx].mean() + diffs_y[by, :].mean()) / 2
    interior = (diffs_x[:, ~bx].mean() + diffs_y[~by, :].mean()) / 2
    return {
        "brightness_mean": float(gray.mean()), "brightness_sd": float(gray.std()),
        "midtone_fraction": float(np.clip((q50 - q05) / max(q95 - q05, 1), 0.01, 0.99)),
        "contrast_p95_p05": float(q95 - q05),
        "red_green": float(img[:, :, 0].mean() / max(green, 1)),
        "blue_green": float(img[:, :, 2].mean() / max(green, 1)),
        "laplacian_var": float(cv2.Laplacian(gray, cv2.CV_32F).var()),
        "noise_mad": float(np.median(np.abs(vals - np.median(vals))) / (6 * 0.67449)),
        "blockiness_ratio": float(boundary / max(interior, 1e-6)),
    }


def hsv_summary(hist, samples):
    pixels = np.concatenate(samples) if samples else np.empty((0, 3), dtype=np.uint8)
    if hist[0].sum() == 0:
        return None
    return dict(histogram_percent=[(100 * h / np.sum(h)).tolist() for h in hist],
                dominant_bin_start=[int(edges[h.argmax()]) for edges, h in zip(HSV_EDGES, hist)],
                annotated_hsv=summary(pixels) if len(pixels) else None,
                annotated_pixels=len(pixels))


def analyze(paths, name, annotations, sim_labels=False):
    table = []
    hsv_hist = {region: [np.zeros(len(edges) - 1, dtype=np.int64) for edges in HSV_EDGES]
                for region in ("all", "fixture", "parts")}
    patch_pixels = {"fixture": [], "parts": []}
    coverage = {}
    for folder in paths:
        img = rgb(folder / f"{name}.jpg")
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        table.append(metrics(img))
        regions = {"all": hsv.reshape(-1, 3)}
        if sim_labels:
            with Image.open(folder / f"{name}_seg.png") as ins:
                inst = np.asarray(ins)
            regions.update(fixture=hsv[inst == 2], parts=hsv[inst >= 3])
        else:
            for region, boxes in annotations.get(folder.name, {}).get(name, {}).items():
                mask = patch_mask(img.shape[:2], boxes)
                regions[region] = hsv[mask]
                if region == "fixture":
                    sat = regions[region][:, 1]
                    coverage[folder.name] = {
                        "policy": float(cyan_mask(img)[mask].mean()),
                        "hue_v_only": float(np.mean((regions[region][:, 0] >= 80) & (regions[region][:, 0] <= 105)
                                                    & (regions[region][:, 2] >= 60))),
                        "sat_below_90": float(np.mean(sat < 90)),
                    }
        for region, pixels in regions.items():
            for i, edges in enumerate(HSV_EDGES):
                hsv_hist[region][i] += np.bincount(pixels[:, i] // (edges[1] - edges[0]), minlength=len(edges) - 1)
            if region in patch_pixels:
                patch_pixels[region].append(pixels[::4] if sim_labels else pixels)
    return {
        "frames": len(table),
        "image_metrics": {key: summary([item[key] for item in table]) for key in table[0]},
        "hsv": {region: hsv_summary(hist, patch_pixels.get(region, [])) for region, hist in hsv_hist.items()},
        "fixture_threshold_coverage": coverage,
        "parts_visible_frames": len([x for x in patch_pixels["parts"] if len(x)]),
    }


def degradation_sweep(sim, cam):
    # Thin the sample deterministically so each setting uses the same underlying images.
    frames = [rgb(sim[i] / f"{cam}.jpg") for i in np.linspace(0, len(sim) - 1, min(12, len(sim)), dtype=int)]
    sigma_grid = np.arange(0, 2.25, 0.25)
    quality_grid = np.arange(50, 91, 5)
    sharpness = []
    for sigma in sigma_grid:
        sharpness.append(np.median([metrics(cv2.GaussianBlur(img, (0, 0), sigma) if sigma else img)["laplacian_var"]
                                    for img in frames]))
    blockiness = []
    for quality in quality_grid:
        values = []
        for img in frames:
            if quality == 90:
                values.append(metrics(img)["blockiness_ratio"])
            else:
                jpeg = io.BytesIO()
                Image.fromarray(img).save(jpeg, format="JPEG", quality=int(quality))
                with Image.open(jpeg) as compressed:
                    values.append(metrics(np.asarray(compressed))["blockiness_ratio"])
        blockiness.append(np.median(values))
    return dict(blur_sigma=sigma_grid.tolist(), laplacian_after_blur=[float(x) for x in sharpness],
                jpeg_quality=quality_grid.tolist(), blockiness_after_jpeg=[float(x) for x in blockiness])


def pilot_ranges(real, sim, sweeps):
    def bounds(low, high, neutral):
        return [min(float(low), neutral), max(float(high), neutral)]

    result = {}
    for cam in CAMS:
        r = real[cam]["image_metrics"]
        s = sim[cam]["image_metrics"]
        contrast = max(s["contrast_p95_p05"]["median"], 1)
        brightness = s["brightness_mean"]["median"]
        midtone = s["midtone_fraction"]["median"]
        result[cam] = {
            "brightness_add_8bit": bounds(r["brightness_mean"]["p05"] - brightness,
                                          r["brightness_mean"]["p95"] - brightness, 0),
            "contrast_factor": bounds(r["contrast_p95_p05"]["p05"] / contrast, r["contrast_p95_p05"]["p95"] / contrast, 1),
            "gamma": bounds(np.log(r["midtone_fraction"]["p95"]) / np.log(midtone),
                            np.log(r["midtone_fraction"]["p05"]) / np.log(midtone), 1),
        }
        base_noise = s["noise_mad"]["median"]
        result[cam]["noise_sigma_8bit"] = [0, float(np.sqrt(max(0, r["noise_mad"]["p95"] ** 2 - base_noise ** 2)))]
        sweep = sweeps[cam]
        result[cam]["blur_sigma_px"] = [
            0, float(np.interp(r["laplacian_var"]["p05"], sweep["laplacian_after_blur"][::-1], sweep["blur_sigma"][::-1]))
        ]
        nearest_qualities = [
            sweep["jpeg_quality"][int(np.argmin(np.abs(np.asarray(sweep["blockiness_after_jpeg"]) - target)))]
            for target in (r["blockiness_ratio"][pk] for pk in ("p05", "median", "p95"))
        ]
        result[cam]["jpeg_quality"] = [min(nearest_qualities), 90]
        r_patch = (real[cam]["hsv"]["fixture"] or {}).get("annotated_hsv")
        s_patch = (sim[cam]["hsv"]["fixture"] or {}).get("annotated_hsv")
        if r_patch and s_patch:
            hue, sat, _ = s_patch["median"]
            rlo, rhi = r_patch["p05"], r_patch["p95"]
            result[cam]["saturation_factor"] = bounds(rlo[1] / max(sat, 1), rhi[1] / max(sat, 1), 1)
            result[cam]["hue_shift_deg"] = bounds(2 * (rlo[0] - hue), 2 * (rhi[0] - hue), 0)
    return result


def hsv_distances(real, sim):
    return {
        region: [float(jensenshannon(r, s, base=2))
                 for r, s in zip(row["histogram_percent"], sim["hsv"][region]["histogram_percent"])]
        for region, row in real["hsv"].items() if row and sim["hsv"][region]
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", type=Path, default=Path("data/real"))
    parser.add_argument("--sim", type=Path, help="tools/gen_dataset.py output; default is one starter-kit triplet")
    parser.add_argument("--out", type=Path, default=Path("data/real-check-appearance"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    real = sorted(p.parent for p in args.real.glob("*/meta.json"))
    if not real:
        parser.error(f"No extracted frames in {args.real}")
    starter = Path(__file__).resolve().parents[2] / "scripts/sample_obs"
    sim = sorted(p.parent for p in args.sim.glob("*/labels.json")) if args.sim else [starter]
    if not sim:
        parser.error(f"No simulator labels.json files in {args.sim}")
    data = {"hsv_bin_edges": [e.tolist() for e in HSV_EDGES], "real": {}, "sim": {},
            "hsv_jensen_shannon_distance": {}, "pairs": []}
    annotations = {**REAL_PATCHES, **{ep: {"wrist": {"parts": boxes}} for ep, boxes in WRIST_PART_PATCHES.items()}}
    starts = [p for p in sim if p.name.endswith("__start")]
    pair_samples = starts or sim
    for name in CAMS:
        data["real"][name] = analyze(real, name, annotations)
        data["sim"][name] = analyze(sim, name, {starter.name: STARTER_PATCHES}, bool(args.sim))
        data["hsv_jensen_shannon_distance"][name] = hsv_distances(data["real"][name], data["sim"][name])
        for pair, ep in enumerate(REAL_PATCHES):
            render = pair_samples[min(pair, len(pair_samples) - 1)]
            if not (args.real / ep / f"{name}.jpg").is_file():
                continue
            path = args.out / f"pair_{name}_{pair + 1}.png"
            write_pair(Image.fromarray(rgb(render / f"{name}.jpg")), Image.fromarray(rgb(args.real / ep / f"{name}.jpg")),
                       path, (f"Sim | {'starter seed 0' if not args.sim else render.name[:35]}",
                              f"Real | episode {int(ep.split('_')[0])}, frame 0"), PAIR_CROPS[name])
            data["pairs"].append(path.name)
    for ep in REAL_PATCHES:
        path = args.real / ep / "wrist.jpg"
        if path.is_file():
            image = rgb(path)
            mask = (cyan_mask(image) * 255).astype(np.uint8)
            write_pair(Image.fromarray(image), Image.fromarray(mask),
                       args.out / f"wrist_mask_{ep}.png",
                       (f"Real | episode {int(ep.split('_')[0])}, frame 0", "Existing policy cyan mask"),
                       (185, 0, 405, 202))
    data["synthetic_degradation_sweeps"] = {name: degradation_sweep(sim, name) for name in CAMS}
    data["pilot_augmentation"] = pilot_ranges(data["real"], data["sim"], data["synthetic_degradation_sweeps"])
    (args.out / "appearance.json").write_text(json.dumps(data, indent=2) + "\n")
    for source in ("real", "sim"):
        for name, item in data[source].items():
            print(f"{source} {name}: {item['frames']} frames; median " +
                  ", ".join(f"{k} {stats['median']:.3f}" for k, stats in item["image_metrics"].items()))
    print(json.dumps(data["pilot_augmentation"], indent=2))


if __name__ == "__main__":
    main()
