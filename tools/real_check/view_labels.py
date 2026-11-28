"""Render real test-set annotations on frames produced by extract_real.py."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

CAMERAS = ("wrist", "left")
CORNER_LOOP = ("block_top0", "block_top1", "block_top3", "block_top2")


def draw_labels(image, labels):
    if tuple(labels["image_size"]) != image.size:
        raise ValueError(f"Image size differs from labels for {labels['image_key']}")
    overlay = image.convert("RGB")
    draw = ImageDraw.Draw(overlay)
    corners = labels["fixture"]["block_top_corners"]
    color = "#ffbc54" if labels["fixture"]["extent_unsure"] else "#62eeff"
    points = [tuple(corners[key]) for key in CORNER_LOOP]
    draw.line(points + points[:1], fill=color, width=2)
    for key, (x, y) in zip(CORNER_LOOP, points):
        draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=color)
        draw.text((x + 3, y), key[-1], fill=color, stroke_width=1, stroke_fill="black")
    for part in labels["parts"]:
        flags = []
        if part.get("ignore"):
            flags.append("ignore")
        if part["class_unsure"]:
            flags.append("?class")
        if part["extent_unsure"]:
            flags.append("?extent")
        color = "#ff7583" if part.get("ignore") else "#ffbc54" if flags else "#a2ff70"
        x0, y0, x1, y1 = part["bbox"]
        draw.rectangle((x0, y0, x1, y1), outline=color)
        x, y = part["center"]
        draw.line((x - 2, y, x + 2, y), fill=color)
        draw.line((x, y - 2, x, y + 2), fill=color)
        caption = " ".join([part["class"], *flags])
        caption_y = y0 - 13 if y0 >= 13 else y1 + 1
        draw.text((x0, caption_y), caption, fill=color, stroke_width=1, stroke_fill="black")
    return overlay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=Path("data/real_labels.json"))
    parser.add_argument("--frames", type=Path, default=Path("data/real"))
    parser.add_argument("--out", type=Path, default=Path("data/real-label-overlays"))
    parser.add_argument("--episode", type=int, action="append", help="Repeat to select multiple episodes")
    parser.add_argument("--camera", choices=CAMERAS, action="append", help="Default: both labeled cameras")
    args = parser.parse_args()
    records = json.loads(args.labels.read_text())["frames"]
    available = {record["episode_index"] for record in records}
    if args.episode and (missing := set(args.episode) - available):
        parser.error(f"No labels for episodes {', '.join(map(str, sorted(missing)))}")
    args.out.mkdir(parents=True, exist_ok=True)
    count = 0
    for record in records:
        if args.episode and record["episode_index"] not in args.episode:
            continue
        for camera in args.camera or CAMERAS:
            labels = record["images"][camera]
            path = Path(labels["image_key"])
            with Image.open(args.frames / path) as image:
                rendered = draw_labels(image, labels)
            rendered.save(args.out / f"{path.parent.name}_{camera}.png")
            count += 1
    print(f"Rendered {count} overlays to {args.out}")


if __name__ == "__main__":
    main()
