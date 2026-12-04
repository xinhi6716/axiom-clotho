from fractions import Fraction
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.fit_held_device_curve_error_band import evaluate

TOOL = Path(__file__).resolve().parents[1] / "tools" / "fit_held_device_curve_error_band.py"


def fixture():
    return {
        "alpha": "1/4", "level": "A",
        "support": [["up", 0], ["down", "1"]],
        "calibration_devices": ["c1", "c2", "c3"],
        "calibration_rows": [["c1", "A", "up", 0, 1], ["c1", "A", "down", 1, 0],
                             ["c2", "A", "up", 0, 2], ["c2", "A", "down", 1, -3],
                             ["c3", "A", "up", 0, 1], ["c3", "A", "down", 1, 2]],
        "query": {"device": "new", "level": "A", "predictions": [["up", 0, 2], ["down", 1, -1]]},
    }


class HeldDeviceBand(unittest.TestCase):
    def test_rank_is_over_device_maxima_not_pooled_points(self):
        data = fixture()
        data["alpha"] = "1/2"
        result = evaluate(data)
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["rank"], 2)
        self.assertEqual(result["radius_a"], "2")
        self.assertEqual(result["rank_coverage_lower_bound_under_assumptions"], "1/2")
        self.assertEqual(result["intervals_a"], [["down", "1", "-3", "1"], ["up", "0", "0", "4"]])
        self.assertFalse(result["model_independence_and_device_exchangeability_verified"])

    def test_rank_exact_finite_boundary_and_below(self):
        data = fixture()
        result = evaluate(data)
        self.assertEqual((result["rank"], result["radius_a"]), (3, "3"))
        data["alpha"] = "249999999999999999/1000000000000000000"
        result = evaluate(data)
        self.assertEqual((result["rank"], result["status"]), (4, "HOLD"))
        self.assertEqual(result["reason_codes"], ["NO_FINITE_RADIUS_AT_ALPHA"])
        self.assertIsNone(result["radius_a"])
        self.assertIsNone(result["intervals_a"])
        self.assertIsNone(result["rank_coverage_lower_bound_under_assumptions"])

    def test_frozen_support_never_reduced_for_calibration_or_query(self):
        for mode in ("drop", "mask"):
            with self.subTest(mode=mode):
                data = fixture()
                if mode == "drop":
                    del data["calibration_rows"][3]
                    del data["query"]["predictions"][0]
                else:
                    data["calibration_rows"][3][-1] = None
                    data["query"]["predictions"][0][-1] = None
                result = evaluate(data)
                self.assertEqual(result["calibration_device_count"], 3)
                self.assertEqual(result["required_point_count"], 2)
                self.assertEqual(result["complete_calibration_device_count"], 2)
                self.assertEqual(result["incomplete_calibration_devices"], ["c2"])
                self.assertEqual(result["incomplete_query_points"], [["up", "0"]])
                self.assertEqual(result["reason_codes"],
                                 ["INCOMPLETE_CALIBRATION_SUPPORT", "INCOMPLETE_QUERY_SUPPORT"])
                self.assertIsNone(result["intervals_a"])

    def test_no_pooling_across_levels(self):
        data = fixture()
        data["calibration_rows"].append(["c1", "B", "up", 0, "999"])
        self.assertEqual(evaluate(data)["radius_a"], "3")
        data["level"] = "B"
        data["query"]["level"] = "B"
        result = evaluate(data)
        self.assertEqual(result["reason_codes"], ["INCOMPLETE_CALIBRATION_SUPPORT"])
        data["level"] = "C"
        result = evaluate(data)
        self.assertEqual(result["reason_codes"], ["QUERY_LEVEL_MISMATCH", "CALIBRATION_LEVEL_ABSENT",
                                                  "INCOMPLETE_CALIBRATION_SUPPORT"])

    def test_reject_bad_membership_duplicates_and_held_labels(self):
        for corrupt in (lambda x: x["calibration_devices"].append("new"),
                        lambda x: x["calibration_devices"].append("c1"),
                        lambda x: x["calibration_rows"].append(["new", "B", "up", 0, 1]),
                        lambda x: x["calibration_rows"].append(["c1", "A", "up", "0/7", 1]),
                        lambda x: x["calibration_rows"].append(["c1", "A", "up", 2, 1]),
                        lambda x: x["query"]["predictions"].append(["up", "0.00", 5]),
                        lambda x: x["support"].append(["down", "2/2"]),
                        lambda x: x["query"].update(observed=[1, 0])):
            with self.subTest(corrupt=corrupt):
                data = fixture()
                corrupt(data)
                with self.assertRaises(ValueError):
                    evaluate(data)

    def test_plan_digest_normalizes_order_and_number_spelling(self):
        original = evaluate(fixture())["plan_sha256"]
        data = fixture()
        data["support"] = [["down", "5/5"], ["up", "0/4"]]
        data["calibration_devices"].reverse()
        data["alpha"] = "0.25"
        self.assertEqual(evaluate(data)["plan_sha256"], original)
        data["alpha"] = "1/2"
        self.assertNotEqual(evaluate(data)["plan_sha256"], original)

    def test_all_target_choices_in_exchangeable_finite_oracle(self):
        for values in product(range(3), repeat=4):
            hits = 0
            for i, target in enumerate(values):
                data = fixture()
                data["query"]["predictions"] = [["up", 0, 0], ["down", 1, 0]]
                for j, score in enumerate(values[:i] + values[i + 1:]):
                    data["calibration_rows"][2*j][-1] = score
                    data["calibration_rows"][2*j + 1][-1] = -score
                result = evaluate(data)
                hits += Fraction(result["radius_a"]) >= target
            self.assertGreaterEqual(hits, 3)

    def test_cli_zero_residual_is_not_missing_and_rejects_duplicate_json(self):
        data = fixture()
        for row in data["calibration_rows"]:
            row[-1] = 0
        with TemporaryDirectory() as tmp:
            receipt = Path(tmp) / "band.json"
            receipt.write_text(json.dumps(data), encoding="utf-8")
            command = [sys.executable, str(TOOL), str(receipt)]
            run = subprocess.run(command, capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(run.stdout)["radius_a"], "0")
            receipt.write_text('{"alpha":"1/4","alpha":"1/2"}', encoding="utf-8")
            run = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(run.returncode, 2)
            self.assertEqual(json.loads(run.stdout)["status"], "HOLD")


if __name__ == "__main__":
    unittest.main()
