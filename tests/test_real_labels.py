import json
from pathlib import Path

from PIL import Image
import pytest

from tools.real_check.view_labels import draw_labels

DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture
def dataset():
    return json.loads((DATA / "real_labels.json").read_text())


def test_real_label_overlays(dataset):
    assert "Never train or tune" in dataset["usage"]
    assert dataset["real_check_overlap"]["held_out_frame0_triplets"] == 0
    assert len(dataset["frames"]) == len({frame["episode_index"] for frame in dataset["frames"]}) == 40
    ignored = set()
    for frame in dataset["frames"]:
        assert frame["frame_index"] == 0
        assert set(frame["real_check_overlap"]) == {"geometry_calibration", "appearance_augmentation"}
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
            assert set(fixture["corner_methods"]) == corners.keys()
            assert set(fixture["corner_methods"].values()) <= dataset["corner_provenance"]["methods"].keys()
            assert fixture["extent_unsure"] == bool(fixture.get("extent_note"))
            for x, y in corners.values():
                assert 0 <= x < width and 0 <= y < height
                assert overlay.getpixel((x, y)) == ((255, 188, 84) if fixture["extent_unsure"] else (98, 238, 255))
            for part in record["parts"]:
                x0, y0, x1, y1 = part["bbox"]
                assert 0 <= x0 < x1 < width and 0 <= y0 < y1 < height
                assert part["center"] == [(x0 + x1) / 2, (y0 + y1) / 2]
                assert part["class"] in dataset["part_classes"]
                assert part["class_unsure"] == bool(part.get("class_note"))
                assert part["extent_unsure"] == bool(part.get("extent_note"))
                if camera == "left" and part["class"].startswith("bolt_"):
                    assert part["class_unsure"]
                if part.get("ignore"):
                    ignored.add((frame["episode_index"], camera))
                    assert part["ignore_reason"] and part["extent_unsure"]
                    color = (255, 117, 131)
                else:
                    color = (255, 188, 84) if part["class_unsure"] or part["extent_unsure"] else (162, 255, 112)
                center = tuple(map(int, part["center"]))
                assert overlay.getpixel(center) == color
                assert blank.getpixel(center) == (0, 0, 0)
    assert ignored == {(4, "wrist"), (22, "left"), (59, "wrist"), (68, "wrist"), (79, "left"), (81, "wrist")}
    with pytest.raises(ValueError, match="Image size differs from labels"):
        draw_labels(Image.new("RGB", (1, 1)), record)


def test_wrist_corner_ids_match_fk_projection(dataset):
    arm = DATA / "sample" / "arm" / "arm.mjb"
    real = DATA / "real"
    if not arm.is_file() or not real.is_dir():
        pytest.skip("Download the calibrated arm and extract the real data as described in README.md")
    mujoco = pytest.importorskip("mujoco")
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    from policy.fixture_geom import BLOCK, fixture_points
    from policy.perception import WristCameraModel
    from tools.real_check.geometry import NOMINAL

    top = fixture_points(NOMINAL, BLOCK[BLOCK[:, 2] == BLOCK[:, 2].max()])
    camera = WristCameraModel(mujoco.MjModel.from_binary_path(str(arm)))
    raw_errors, centered_errors = [], []
    for frame in dataset["frames"]:
        episode = frame["episode_index"]
        image = frame["images"]["wrist"]
        meta = json.loads((real / image["image_key"]).with_name("meta.json").read_text())
        assert (meta["episode_index"], meta["frame_index"]) == (episode, frame["frame_index"])
        projected = camera.at(meta["joint_angles"]).project(top)
        corners = image["fixture"]["block_top_corners"]
        observed = np.array([corners[f"block_top{i}"] for i in range(4)])
        costs = np.sum((observed[:, None] - projected[None, :]) ** 2, axis=2)
        rows, columns = linear_sum_assignment(costs)
        assert np.array_equal(rows, columns), f"Episode {episode}: projected corner IDs {columns.tolist()}"
        delta = observed - projected
        errors = np.linalg.norm(delta, axis=1)
        # Nominal geometry has a known real-camera offset; this is an ID check, not a fit.
        assert errors.max() < 50, f"Episode {episode}: corner distances {errors.tolist()} px"
        raw_errors.extend(errors)
        centered_errors.extend(np.linalg.norm(delta - delta.mean(axis=0), axis=1))
    for label, values in (("raw", raw_errors), ("centroid shift removed", centered_errors)):
        median, p95, peak = np.percentile(values, [50, 95, 100])
        print(f"Wrist FK {label} ({len(values)} corners): median {median:.2f}, p95 {p95:.2f}, max {peak:.2f} px")
