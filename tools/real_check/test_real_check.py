import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import av
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from policy.perception import cyan_mask, silhouette
from tools.real_check.appearance import analyze, hsv_distances
from tools.real_check.extract_real import decode
from tools.real_check import geometry
from tools.real_check.geometry import corrected, side_camera


class RealCheckTest(unittest.TestCase):
    def test_decode_selects_rgb_presentation_frames(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            video = root / "test.mp4"
            with av.open(str(video), "w") as container:
                stream = container.add_stream("libx264", rate=20)
                stream.width, stream.height, stream.pix_fmt = 640, 360, "yuv420p"
                for i in range(21):
                    pixels = np.zeros((360, 640, 3), dtype=np.uint8)
                    pixels[..., 0 if i == 0 else 2] = 255
                    frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
                    for packet in stream.encode(frame):
                        container.mux(packet)
                for packet in stream.encode():
                    container.mux(packet)
            folders = [root / "0", root / "20"]
            for folder in folders:
                folder.mkdir()
            self.assertEqual(decode((("wrist", video), list(zip((0, 20), folders)))), 2)
            for folder, channel in zip(folders, (0, 2)):
                with Image.open(folder / "wrist.jpg") as image:
                    self.assertEqual(image.mode, "RGB")
                    color = image.getpixel((320, 180))
                    self.assertGreater(color[channel], 240)
                    self.assertLess(color[2 - channel], 16)

    def test_camera_correction_uses_world_axes(self):
        cam = side_camera("left")
        np.testing.assert_allclose(cam.R.T @ cam.R, np.eye(3), atol=1e-12)
        out = corrected(cam, [10, -20, 30, 0, 0, 12])
        np.testing.assert_allclose(out.pos - cam.pos, [.01, -.02, .03])
        np.testing.assert_allclose(out.R, Rotation.from_euler("z", 12, degrees=True).as_matrix() @ cam.R)

    def test_side_fit_ignores_projection_outside_roi(self):
        delta = np.array([-100, -100, -100, -12, -12, -12])
        projection = silhouette(corrected(side_camera("left"), delta), geometry.NOMINAL)
        observed = geometry.roi_mask(projection, "left")
        self.assertLess(geometry.iou(observed, projection), 0.9)
        image = np.zeros((360, 640, 3), dtype=np.uint8)
        image[observed] = [20, 180, 230]

        def evaluate_candidate(objective, *args, **kwargs):
            score = objective(delta)
            self.assertAlmostEqual(score, -1)
            return SimpleNamespace(x=delta, fun=score)

        with (patch.object(geometry, "CAMS", ("wrist", "left")),
              patch.object(geometry, "rgb", return_value=image),
              patch.object(geometry, "write_pair"),
              patch.object(geometry, "differential_evolution", side_effect=evaluate_candidate),
              patch.object(geometry, "minimize", side_effect=evaluate_candidate)):
            result = geometry.fit_sides([(Path("."), {"episode_index": 0})], None, Path("."))["left"]
        self.assertEqual(result["shared_iou_roi"]["median"], 1)
        self.assertEqual(result["individual_iou_roi"]["median"], 1)
        self.assertLess(result["shared_iou_full"]["median"], 0.9)

    def test_fixture_coverage_uses_independent_patches(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            image = np.broadcast_to(np.array([20, 180, 230], dtype=np.uint8), (360, 640, 3))
            self.assertTrue(cyan_mask(image).all())
            Image.fromarray(image).save(root / "wrist.jpg", quality=90)
            result = analyze([root], "wrist", {root.name: {"wrist": {"fixture": [(10, 25, 30, 35)]}}})
            self.assertEqual(result["hsv"]["fixture"]["annotated_pixels"], 200)
            self.assertEqual(result["fixture_threshold_coverage"][root.name]["policy"], 1)
            self.assertEqual(hsv_distances(result, result)["fixture"], [0, 0, 0])


if __name__ == "__main__":
    unittest.main()
