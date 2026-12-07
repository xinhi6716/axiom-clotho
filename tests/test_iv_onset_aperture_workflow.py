"""Integration checks of a frozen, physical-device acquisition roster."""
import copy
import unittest

from tools.iv_onset_aperture_workflow import compare_acquisition_aperture, read_branch_design


def design():
    return {
        "schema_version": "clotho.iv_onset_aperture_plan.v1",
        "thresholds_a": [1.0, 3.0],
        "strides": [2, 3],
        "roster": [
            {"device_id": "a", "group_id": "g1", "repeat_ids": ["r0", "r1"]},
            {"device_id": "b", "group_id": "g2", "repeat_ids": ["r0"]},
        ],
    }


def rows():
    def row(d, g, r, v, current):
        return {
            "device_id": d, "group_id": g, "repeat_id": r, "voltage_v": v,
            "enclosures": [None if a is None else [a, a] for a in current],
        }
    return [
        row("a", "g1", "r0", [0.0, 0.1, 0.2, 0.3, 0.4], [0.0, 2.0, 0.0, 0.0, 0.0]),
        row("a", "g1", "r1", [0.0, 0.1, 0.2, 0.3, 0.4], [0.0, None, 0.0, 0.0, 4.0]),
        row("b", "g2", "r0", [0.0, -0.1, -0.2, -0.3], [0.0, -2.0, -2.0, -4.0]),
    ]


class OnsetApertureWorkflowTests(unittest.TestCase):
    def test_nested_comparison_distinguishes_missed_delayed_and_unknown(self):
        out = compare_acquisition_aperture(design(), rows())
        self.assertEqual((out["planned_devices"], out["planned_repeats"]), (2, 3))
        actuals = {(r["threshold_a"], r["stride"]): r["report"] for r in out["panels"]}
        self.assertEqual(set(actuals), {(1.0, 2), (3.0, 2), (1.0, 3), (3.0, 3)})
        one = actuals[1.0, 2]
        self.assertEqual(one["repeat_class_counts"], {
            "SAME_ATTAINMENT": 0, "COARSE_MISSED_LATER": 1,
            "COARSE_DELAYED_LATER": 1, "UNKNOWN_COMPARISON": 1,
        })
        self.assertEqual(one["device_any_class_counts"], one["repeat_class_counts"])
        detail = {(d["device_id"], d["repeat_id"]): d for d in one["rows"]}
        self.assertEqual(detail["a", "r0"]["retained_indices"], [0, 2, 4])
        self.assertTrue(detail["a", "r0"]["coarse"]["none_possible"])
        self.assertEqual(detail["a", "r1"]["full"]["possible_bins"], [1, 4])
        self.assertEqual(detail["b", "r0"]["retained_indices"], [0, 2, 3])
        self.assertEqual(detail["b", "r0"]["full"]["later_brackets_v"][0]["bracket_v"],
                         [0.0, -0.1])
        self.assertEqual(detail["b", "r0"]["coarse"]["later_brackets_v"][0]["bracket_v"],
                         [0.0, -0.2])
        larger = actuals[3.0, 2]["repeat_class_counts"]
        self.assertEqual((larger["SAME_ATTAINMENT"], larger["UNKNOWN_COMPARISON"]), (2, 1))
        self.assertEqual(compare_acquisition_aperture(design(), rows()[::-1]), out)

    def test_repeated_failures_count_one_physical_device(self):
        obs = rows()
        obs[1]["enclosures"] = copy.deepcopy(obs[0]["enclosures"])
        panel = next(x["report"] for x in compare_acquisition_aperture(design(), obs)["panels"]
                     if (x["threshold_a"], x["stride"]) == (1, 2))
        self.assertEqual(panel["repeat_class_counts"]["COARSE_MISSED_LATER"], 2)
        self.assertEqual(panel["device_any_class_counts"]["COARSE_MISSED_LATER"], 1)

    def test_exact_frozen_repeats_and_group_owners_required(self):
        obs = rows()
        for bad in (obs[:-1], obs+[obs[0]], obs+[dict(obs[0], repeat_id="r2")],
                    [dict(obs[0], group_id="g2"), *obs[1:]]):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    compare_acquisition_aperture(design(), bad)

    def test_rejects_malformed_design_without_observations(self):
        p = design()
        multi_group = p["roster"]+[{"device_id": "a", "group_id": "g2", "repeat_ids": ["extra"]}]
        for bad in (dict(p, schema_version="unknown"), dict(p, thresholds_a=[3.0, 1.0]),
                    dict(p, strides=[2, 2]), dict(p, roster=multi_group),
                    dict(p, roster=[dict(p["roster"][0], repeat_ids=["r0", "r0"])])):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    read_branch_design(bad)
        self.assertIsNotNone(read_branch_design(p))


if __name__ == "__main__":
    unittest.main()
