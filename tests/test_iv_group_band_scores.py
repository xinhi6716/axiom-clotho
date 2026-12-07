"""Scoring must preserve enrolled statistical units and signed branch evidence."""
from copy import deepcopy
import math
import unittest

from tools.iv_group_band_scores import calibration_scores


PLAN = {
    "schema_version": "clotho.iv_group_band_design.v1",
    "model_sha256": "5" * 64,
    "alpha": "1/10",
    "current_scale_a": 1e-6,
    "roster": [{"device_id": d, "group_id": g, "role": role}
               for d, g, role in [
                   ("train1", "f", "fit"),
                   ("b12", "g2", "calibration"),
                   ("a12", "g1", "calibration"),
                   ("a11", "g1", "calibration"),
                   ("b11", "g2", "calibration"),
                   ("t11", "t", "target"),
                   ("t12", "t", "target"),
               ]],
    "grid": [{"branch_id": "up", "voltage_v": -0.25, "modulation": 2.0},
             {"branch_id": "down", "voltage_v": -0.25, "modulation": 0.5}],
}


def fixture(plan):
    preds, truth = [], []
    # All voltages coincide numerically across branches but knots differ.
    by_device = {"a11": (1.0, .4), "a12": (-3.0, .1), "b11": (.5, -.6),
                 "b12": (.25, -.2)}
    for d, shifts in by_device.items():
        for point, delta in zip(plan["grid"], shifts, strict=True):
            key = dict(device_id=d, branch_id=point["branch_id"], voltage_v=point["voltage_v"])
            preds.append(dict(key, current_a=plan["current_scale_a"] * math.sinh(-.25)))
            truth.append(dict(key, current_a=plan["current_scale_a"] * math.sinh(-.25 + delta)))
    return preds, truth


class ScoreGroups(unittest.TestCase):
    def test_max_over_devices_and_modulated_exact_signed_knots(self):
        p, t = fixture(PLAN)
        out = calibration_scores(PLAN, p, t)
        self.assertEqual(out["expected_knots"], 8)
        self.assertEqual(out["paired_knots"], 8)
        self.assertEqual(out["complete_groups"], 2)
        self.assertEqual([row["group_id"] for row in out["scores"]], ["g1", "g2"])
        for row, expected in zip(out["scores"], [1.5, 1.2], strict=True):
            self.assertAlmostEqual(row["score"], expected)
        self.assertEqual(calibration_scores(PLAN, list(reversed(p)), list(reversed(t))), out)

    def test_absent_or_null_does_not_erase_group(self):
        p, t = fixture(PLAN)
        t[2]["current_a"] = None
        out = calibration_scores(PLAN, p, t[:-1])
        self.assertEqual(out["scores"], [{"group_id": "g1", "score": None},
                                         {"group_id": "g2", "score": None}])
        self.assertEqual(out["expected_knots"], 8)
        self.assertEqual(out["paired_knots"], 6)
        self.assertEqual(out["complete_groups"], 0)

    def test_duplicate_unplanned_or_held_rows_fail(self):
        p, t = fixture(PLAN)
        candidates = [
            [*p[:7], p[0]],
            [{**p[0], "device_id": "t11"}, *p[1:]],
            [{**p[0], "device_id": "train1"}, *p[1:]],
            [{**p[0], "branch_id": "other"}, *p[1:]],
            [{**p[0], "voltage_v": math.nextafter(-.25, 0)}, *p[1:]],
            [{**p[0], "current_a": False}, *p[1:]],
            [{**p[0], "current_a": float("nan")}, *p[1:]],
            [{**p[0], "group_id": "g1"}, *p[1:]],
        ]
        for rows in candidates:
            with self.subTest(first=rows[0]), self.assertRaises(ValueError):
                calibration_scores(PLAN, p, rows)

    def test_overflowing_modulation_is_conservative(self):
        plan = deepcopy(PLAN)
        plan["grid"][0]["modulation"] = math.nextafter(0.0, 1.0)
        p, t = fixture(plan)
        out = calibration_scores(plan, p, t)
        self.assertEqual(out["paired_knots"], 8)
        self.assertEqual(out["complete_groups"], 0)
        self.assertEqual([row["score"] for row in out["scores"]], [None, None])

    def test_asinh_ratio_overflow_preserves_finite_maximum(self):
        plan = deepcopy(PLAN)
        plan["current_scale_a"] = 1e-150
        p, t = fixture(plan)
        p[0]["current_a"], t[0]["current_a"] = -1e200, 1e200
        out = calibration_scores(plan, p, t)
        score = out["scores"][0]["score"]
        self.assertTrue(math.isfinite(score))
        self.assertAlmostEqual(score, math.log(2.0) + 350 * math.log(10.0))
