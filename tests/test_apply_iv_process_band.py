import math
import random
import unittest

from tools.apply_iv_process_band import (
    FINITE, MISSING_PREDICTION, MISSING_RADIUS, NUMERIC,
    _bounds, apply_process_band,
)
from tools.compose_iv_physics_residual import _asinh_scaled


def fixture():
    roster = [{"device_id": "fit-device", "group_id": "fit-group", "role": "fit"}]
    for index in range(9):
        for d in ("a", "b"):
            roster.append({"device_id": f"cal{index}-{d}",
                           "group_id": f"cal{index}", "role": "calibration"})
    roster += [{"device_id": f"future{i}-{k}", "group_id": f"future{i}", "role": "target"}
               for i in range(2) for k in ("a", "b")]
    grid = [{"branch_id": "neg", "voltage_v": -.5, "modulation": .5},
            {"branch_id": "pos", "voltage_v": .5, "modulation": 1.5}]
    plan = {"schema_version": "clotho.iv_group_band_design.v1", "model_sha256": "0"*64,
            "alpha": "1/10", "current_scale_a": 1e-6, "roster": roster, "grid": grid}
    report = {"status": "FINITE_GROUP_RADIUS", "radius": .25, "rank": 9,
              "alpha": "1/10", "calibration_groups": 9, "unknown_groups": 0}
    preds = [{"device_id": f"future{i}-{d}", "branch_id": g["branch_id"],
              "voltage_v": g["voltage_v"], "current_a": math.copysign(2e-6, g["voltage_v"])}
             for i in range(2) for d in ("a", "b") for g in grid]
    return plan, report, preds


class ProcessBandTests(unittest.TestCase):
    def test_normal_signed_and_modulated_transforms(self):
        plan, report, preds = fixture()
        result = apply_process_band(plan, report, preds)
        self.assertEqual([r["status"] for r in result["groups"]], [FINITE, FINITE])
        self.assertEqual(len(result["rows"]), 8)
        for row in result["rows"]:
            i = row["current_a"]
            scale = plan["current_scale_a"]
            modulus = .5 if row["branch_id"] == "neg" else 1.5
            center = math.asinh(i / scale)
            lo = scale * math.sinh(center-report["radius"]*modulus)
            hi = scale * math.sinh(center+report["radius"]*modulus)
            self.assertLessEqual(row["lower_a"], lo)
            self.assertGreaterEqual(row["upper_a"], hi)
            self.assertLessEqual(i - row["lower_a"], abs(i))
            self.assertAlmostEqual(row["upper_a"], hi, places=16)

    def test_unknown_pred_holds_only_its_whole_group(self):
        plan, report, preds = fixture()
        for records in (preds[1:], [{**preds[0], "current_a": None}, *preds[1:]]):
            result = apply_process_band(plan, report, records)
            first, second = result["groups"]
            self.assertEqual(first, {"group_id": "future0", "status": MISSING_PREDICTION,
                                     "required_knots": 4, "predicted_knots": 3})
            self.assertEqual(second["status"], FINITE)
            for row in result["rows"][:4]:
                self.assertIsNone(row["lower_a"])
                self.assertIsNone(row["upper_a"])

    def test_no_band_when_metadata_or_order_rank_is_missing(self):
        plan, report, preds = fixture()
        empty = apply_process_band(plan, None, preds)
        self.assertEqual({r["state"] for r in empty["rows"]}, {MISSING_RADIUS})
        report.update(status="HOLD_UNKNOWN_RANK", unknown_groups=1, radius=None)
        held = apply_process_band(plan, report, preds)
        self.assertEqual({r["state"] for r in held["rows"]}, {"HOLD_UNKNOWN_RANK"})
        with self.assertRaisesRegex(ValueError, "scope differs"):
            apply_process_band(plan, {**report, "alpha": "11/100"}, preds)

    def test_all_endpoints_removed_for_unrepresentable_width(self):
        plan, report, preds = fixture()
        report["radius"] = 10000
        result = apply_process_band(plan, report, preds)
        self.assertEqual({r["state"] for r in result["rows"]}, {NUMERIC})
        self.assertTrue(all(r["lower_a"] is None and r["upper_a"] is None
                            for r in result["rows"]))

    def test_wrong_prediction_metadata_rejected_not_used_for_hold(self):
        plan, report, preds = fixture()
        for mutation in ({**preds[0], "device_id": "cal0-a"},
                         {**preds[0], "voltage_v": -.5001},
                         {**preds[0], "current_a": float("inf")},
                         {**preds[0], "truth_a": 1e-6}, preds[1]):
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                apply_process_band(plan, report, [mutation,*preds[1:]])

    def test_roundtrip_outward_in_signed_coordinate(self):
        rng = random.Random(728318)
        for _ in range(1500):
            scale = 10 ** rng.uniform(-20, 5)
            i = rng.choice((-1, 1))*10 ** rng.uniform(-21, 5)
            q = rng.choice((0., 10 ** rng.uniform(-16, 1)))
            modulation = 1.2
            z = _asinh_scaled(i, scale)
            lower, upper = _bounds(i, scale, q, modulation)
            self.assertLessEqual(lower, i)
            self.assertGreaterEqual(upper, i)
            self.assertLessEqual(_asinh_scaled(lower, scale), z-q*modulation)
            self.assertGreaterEqual(_asinh_scaled(upper, scale), z+q*modulation)


if __name__ == "__main__":
    unittest.main()
