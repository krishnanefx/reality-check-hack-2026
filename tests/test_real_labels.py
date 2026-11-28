import json
from pathlib import Path

from PIL import Image
import pytest

from tools.real_check.view_labels import draw_labels


def test_real_label_overlays():
    path = Path(__file__).resolve().parents[1] / "data" / "real_labels.json"
    dataset = json.loads(path.read_text())
    assert "Never train or tune" in dataset["usage"]
    assert len(dataset["frames"]) == len({frame["episode_index"] for frame in dataset["frames"]}) == 40
    for frame in dataset["frames"]:
        assert frame["frame_index"] == 0
        assert set(frame["images"]) == {"wrist", "left"}
        for camera, record in frame["images"].items():
            width, height = record["image_size"]
            assert (width, height) == (640, 360)
            blank = Image.new("RGB", (width, height))
            overlay = draw_labels(blank, record)
            fixture = record["fixture"]
            corners = fixture["block_top_corners"]
            assert set(corners) == {f"block_top{i}" for i in range(4)}
            axis = 0 if camera == "left" else 1
            assert corners["block_top0"][axis] > corners["block_top1"][axis]
            assert corners["block_top2"][axis] > corners["block_top3"][axis]
            assert fixture["unsure"] == bool(fixture.get("note"))
            for x, y in corners.values():
                assert 0 <= x < width and 0 <= y < height
                assert overlay.getpixel((x, y)) == ((255, 188, 84) if fixture["unsure"] else (98, 238, 255))
            for part in record["parts"]:
                x0, y0, x1, y1 = part["bbox"]
                assert 0 <= x0 < x1 < width and 0 <= y0 < y1 < height
                assert part["center"] == [(x0 + x1) / 2, (y0 + y1) / 2]
                assert part["class"] in dataset["part_classes"]
                assert part["unsure"] == bool(part.get("note"))
                center = tuple(map(int, part["center"]))
                assert overlay.getpixel(center) == ((255, 188, 84) if part["unsure"] else (162, 255, 112))
                assert blank.getpixel(center) == (0, 0, 0)
    with pytest.raises(ValueError, match="Image size differs from labels"):
        draw_labels(Image.new("RGB", (1, 1)), record)
