"""Keep native search range aligned with the authored target and measured camera."""

from hashlib import sha256
import io
import json
from math import pi
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from craftbench_front import capture_frame, compare, make_reference, read_sample
from qualify_extended_reference import radial_offset_command


class NativeSearchRangeTest(unittest.TestCase):
    target = "/CraftBenchExtended/NativeProp"
    center = [0., 0.]
    scene_hash = "a" * 64

    def setUp(self):
        stream = io.BytesIO()
        Image.new("RGB", (32, 32)).save(stream, "JPEG")
        self.jpeg = stream.getvalue()
        self.mask = np.zeros((32, 32), dtype=np.bool_)
        self.mask[6:-6, 6:-6] = True
        self.rule = {"target_prim": self.target, "zones": [{"xy_m": self.center}]}

    def test_native_capture_uses_target_center_original_still_uses_pivot(self):
        xf = SimpleNamespace(Transform=lambda _: (450., 0., 0.), TransformDir=lambda _: (0., -1., 0.))
        stage = SimpleNamespace(GetPrimAtPath=lambda path: path)
        pxr = SimpleNamespace(Gf=SimpleNamespace(Vec3d=lambda *xyz: xyz),
                              UsdGeom=SimpleNamespace(XformCache=lambda: SimpleNamespace(
                                  GetLocalToWorldTransform=lambda _: xf)))
        camera = SimpleNamespace(pos_w=np.asarray(((2., 0., 1.4),)))
        with patch.dict(sys.modules, {"pxr": pxr}), patch("craftbench_acceptance.instance_mask", return_value=self.mask):
            native, mask = capture_frame(camera, stage, self.target, self.jpeg, target_xy=self.center)
            self.assertIs(mask, self.mask)
            original = "/CraftBenchTask/OriginalProp"
            historical, _ = capture_frame(camera, stage, original, self.jpeg)
            with_unrelated_zone, _ = capture_frame(camera, stage, original, self.jpeg, target_xy=self.center)
        self.assertEqual(native["range_target_xy"], self.center)
        self.assertEqual(native["distance"], 2.)
        self.assertEqual(historical["distance"], 448.)
        self.assertNotIn("range_target_xy", historical)
        self.assertEqual(with_unrelated_zone, historical)

    def fixture_capture(self, folder, name, pixels, target=None):
        mask = self.mask if pixels else np.zeros_like(self.mask)
        info = {"target_prim": target or self.target, "camera_xyz": [2., 0., 1.4],
                "distance": 448., "angle": 0., "jpeg_sha256": sha256(self.jpeg).hexdigest(),
                "scene_sha256": self.scene_hash, "pixels": int(mask.sum()), "shape": list(mask.shape)}
        (folder / (name + ".json")).write_text(json.dumps(info))
        (folder / (name + ".jpg")).write_bytes(self.jpeg)
        np.save(folder / (name + ".npy"), mask, allow_pickle=False)
        return info

    def test_pinned_capture_can_be_rebased_without_writing_receipt(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            old = self.fixture_capture(folder, "front", pixels=True)
            self.fixture_capture(folder, "initial", pixels=False)
            original = self.fixture_capture(folder, "original", pixels=True, target="/CraftBenchTask/OriginalProp")
            (folder / "result.json").write_text(json.dumps(
                {"passed": True, "contact_pairs": 0, "contact_telemetry_ok": True}))
            reference = make_reference(folder, self.rule, self.scene_hash)
            self.assertEqual(reference["distance"], 2.)
            self.assertEqual(reference["range_target_xy"], self.center)
            self.assertEqual(json.loads((folder / "front.json").read_text()), old)
            self.assertEqual(read_sample(folder, "original", target_xy=self.center)[0], original)

    def test_photo_uses_measured_drift_and_rejects_inconsistent_range(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self.fixture_capture(folder, "front", pixels=True)
            self.fixture_capture(folder, "initial", pixels=False)
            (folder / "result.json").write_text(json.dumps(
                {"passed": True, "contact_pairs": 0, "contact_telemetry_ok": True}))
            reference = make_reference(folder, self.rule, self.scene_hash)
            info, mask, jpeg = read_sample(folder, "front", target_xy=self.center)
        self.assertTrue(compare(reference, info, mask, jpeg)["image_ok"])
        closer = {**info, "camera_xyz": [1., 0., 1.4], "distance": 1.}
        result = compare(reference, closer, mask, jpeg)
        self.assertFalse(result["image_ok"])
        self.assertEqual(result["area_ratio"], .25)
        self.assertEqual(result["mask_iou"], 1.)
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            compare(reference, {**closer, "distance": 2.}, mask, jpeg)
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            compare(reference, {**info, "range_target_xy": [4., 0.]}, mask, jpeg)

    def test_radial_offset_uses_body_coordinates_without_turning(self):
        plan = {"radial_backoff_m_s": .16, "duration_s": .54}
        for yaw, expected in ((-pi / 2, (.16, 0.)), (pi / 2, (-.16, 0.)), (0., (0., -.16))):
            with self.subTest(yaw=yaw):
                vx, vy, turn, duration = radial_offset_command(plan, (0., -2.), (0., 0.), yaw)
                self.assertAlmostEqual(vx, expected[0])
                self.assertAlmostEqual(vy, expected[1])
                self.assertEqual((turn, duration), (0., .54))


if __name__ == "__main__":
    unittest.main()
