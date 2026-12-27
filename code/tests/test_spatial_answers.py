"""Check geometric ground truth and the submitted spatial answer contract."""

import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from craftbench_acceptance import Judge, make_rule
from craftbench_spatial_answers import spatial_answer_groups, spatial_color_grading, spatial_reference_answer


class SpatialAnswersTest(unittest.TestCase):
    def test_longitudinal_and_lateral_relationships_use_the_same_directed_axis(self):
        assets = [
            {"name": name, "ground_xyz_m": [*xy, 1]}
            for name, xy in {
                "street_start": (0, 0),
                "street_end": (0, 7),
                "bench": (-1, 2),
                "planter": (1, 4),
            }.items()
        ]
        observations = [
            {"prim": f"/CraftBenchExtended/{asset['name']}", "waypoint_index": index // 2}
            for index, asset in enumerate(assets)
        ]
        compare = {"anchors": ["street_start", "street_end"], "candidates": ["bench", "planter"]}
        relations = [
            dict(compare, kind="first", answer="bench", aliases=["park bench", "bench"]),
            dict(compare, kind="right", answer="planter", aliases=["flower planter", "planter"]),
        ]
        groups = spatial_answer_groups(relations, assets, observations)
        rule = dict(
            make_rule("qa", answers=[spatial_reference_answer(groups)]),
            single_submission=True,
            open_grading={"kind": "spatial", "answer_groups": groups},
        )
        self.assertTrue(Judge(rule).answer(0, '["Bench","flower planter"]')["passed"])
        self.assertFalse(Judge(rule).answer(0, '["flower planter","Bench"]')["passed"])
        self.assertFalse(Judge(rule).answer(0, '["Bench","flower planter","flower planter"]')["passed"])
        with self.assertRaisesRegex(ValueError, "unique, separated answer"):
            spatial_answer_groups([dict(relations[1], answer="bench")], assets, observations)
        with self.assertRaisesRegex(ValueError, "Capture the spatial anchors"):
            spatial_answer_groups(relations, assets, observations[:-1])

    def test_object_and_color_are_scored_from_the_scene_without_camera_evidence(self):
        assets = [
            {
                "name": name,
                "ground_xyz_m": [x, 0, 1],
                "donor": f"/World/{name}",
                "materials": [f"/World/{name}/Paint"],
                "source_assets": [{"pack_relative_path": f"{name}.glb"}],
            }
            for x, name in ((2, "rack"), (6, "bin"))
        ]
        observations = [
            {"prim": f"/CraftBenchExtended/{asset['name']}", "waypoint_index": index}
            for index, asset in enumerate(assets)
        ]
        relation = {
            "kind": "between",
            "anchors": ["Entry", "Corner"],
            "candidates": ["rack", "bin"],
            "answer": "rack",
            "aliases": ["bicycle rack", "bike rack"],
        }
        color = {"name": "red", "aliases": ["dark red"], "source_note": "Paint material base color"}
        grading = spatial_color_grading([relation], assets, observations, color, {"Entry": [0, 0], "Corner": [5, 0]})
        self.assertEqual(grading["color_ground_truth"]["donor"], "/World/rack")
        answer = spatial_reference_answer(grading["answer_groups"])
        rule = dict(make_rule("qa", answers=[answer]), single_submission=True, open_grading=grading)
        self.assertTrue(Judge(rule).answer(0, answer)["passed"])
        self.assertTrue(Judge(rule).answer(0, "red bicycle rack")["passed"])
        self.assertTrue(Judge(rule).answer(0, "bike rack, red")["passed"])
        self.assertFalse(Judge(rule).answer(0, '["trash bin","red"]')["passed"])
        self.assertFalse(Judge(rule).answer(0, '["bicycle rack","blue"]')["passed"])
        with self.assertRaisesRegex(ValueError, "Do not name"):
            spatial_color_grading(
                [relation],
                assets,
                observations,
                color,
                {"Entry": [0, 0], "Corner": [5, 0]},
                prompt="What color is the bike rack between the entry and the corner?",
            )


if __name__ == "__main__":
    unittest.main()
