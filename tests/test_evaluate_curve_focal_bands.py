from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.evaluate_curve_focal_bands import evaluate

TOOL = Path(__file__).resolve().parents[1] / "tools" / "evaluate_curve_focal_bands.py"


def fixture():
    band = {"id": "switch", "lower_v": "1/2", "upper_v": "3/2",
            "min_observed_fraction": 1, "min_common_of_observed": 1}
    plan = {"branches": {"up": {"direction": "INCREASING", "max_gap_v": 2, "bands": [band]}}}
    receipt = {"branches": {"up": {"observed": [[0, 0], [1, 0], [2, 0]],
                                    "candidate": [[0, -2], [2, 2]],
                                    "baseline": [[0, 1], [2, 1]]}}}
    return plan, receipt


class FocalBands(unittest.TestCase):
    def test_exact_clipping_crosses_error_sign(self):
        plan, data = fixture()
        r = evaluate(plan, data)["branches"]["up"]["switch"]
        self.assertEqual((r["observed_domain_v"], r["common_domain_v"]), ("1", "1"))
        self.assertEqual((r["candidate_mae_a"], r["baseline_mae_a"],
                          r["candidate_minus_baseline_mae_a"]), ("1/2", "1", "-1/2"))

    def test_full_width_average_can_hide_focus_reversal(self):
        plan, data = fixture()
        spec = plan["branches"]["up"]
        spec["bands"] += [{**spec["bands"][0], "id": "full", "lower_v": 0, "upper_v": 2}]
        data["branches"]["up"]["baseline"] = [[0, "3/4"], [2, "3/4"]]
        result = evaluate(plan, data)["branches"]["up"]
        self.assertEqual(result["switch"]["candidate_minus_baseline_mae_a"], "-1/4")
        self.assertEqual(result["full"]["candidate_minus_baseline_mae_a"], "1/4")

    def test_distinguishes_no_data_from_no_paired_coverage(self):
        plan, data = fixture()
        b = plan["branches"]["up"]["bands"][0]
        b.update(lower_v=0, upper_v=2, min_observed_fraction="3/4", min_common_of_observed=1)
        r = data["branches"]["up"]
        r["observed"] = [[0, 0], [1, 0], [2, None]]
        first = evaluate(plan, data)["branches"]["up"]["switch"]
        self.assertEqual((first["observed_fraction"], first["common_of_observed"]), ("1/2", "1"))
        self.assertEqual(first["reason_codes"], ["OBSERVED_SUPPORT_BELOW_BAND_FLOOR"])
        self.assertIsNone(first["candidate_minus_baseline_mae_a"])
        r["observed"][-1][1] = 0
        r["baseline"] = [[0, 1], [1, 1], [2, None]]
        second = evaluate(plan, data)["branches"]["up"]["switch"]
        self.assertEqual((second["observed_fraction"], second["common_of_observed"]), ("1", "1/2"))
        self.assertEqual(second["reason_codes"], ["PAIRED_SUPPORT_BELOW_OBSERVED_FLOOR"])

    def test_gap_never_repaired_by_band_edge(self):
        plan, data = fixture()
        plan["branches"]["up"]["max_gap_v"] = 1
        r = evaluate(plan, data)["branches"]["up"]["switch"]
        self.assertEqual(r["observed_fraction"], "1")
        self.assertEqual(r["common_domain_v"], "0")
        self.assertIsNone(r["candidate_mae_a"])

    def test_scan_direction_requires_correct_order(self):
        plan, data = fixture()
        plan["branches"]["up"]["direction"] = "DECREASING"
        with self.assertRaisesRegex(ValueError, "strictly monotonic"):
            evaluate(plan, data)
        for a in data["branches"]["up"].values():
            a.reverse()
        self.assertEqual(evaluate(plan, data)["branches"]["up"]["switch"]["candidate_mae_a"], "1/2")

    def test_duplicate_bands_and_unplanned_branches_are_rejected(self):
        plan, data = fixture()
        dupe = deepcopy(plan)
        dupe["branches"]["up"]["bands"] *= 2
        with self.assertRaisesRegex(ValueError, "duplicate"):
            evaluate(dupe, data)
        with self.assertRaisesRegex(ValueError, "fields"):
            evaluate(plan, {"branches": {**data["branches"], "new": data["branches"]["up"]}})

    def test_cli_requires_both_pins(self):
        plan, data = fixture()
        with TemporaryDirectory() as temp:
            p, d = Path(temp, "plan"), Path(temp, "receipt")
            p.write_text(json.dumps(plan))
            d.write_text(json.dumps(data))
            cmd = [sys.executable, str(TOOL), str(p), str(d),
                   "--expected-plan-sha256", sha256(p.read_bytes()).hexdigest(),
                   "--expected-receipt-sha256", sha256(d.read_bytes()).hexdigest()]
            res = subprocess.run(cmd, check=True, capture_output=True)
            self.assertEqual(json.loads(res.stdout)["status"], "PASS")
            p.write_bytes(p.read_bytes() + b" ")
            res = subprocess.run(cmd, capture_output=True)
            self.assertEqual(res.returncode, 2)
            self.assertIn("SHA-256", json.loads(res.stdout)["reason"])
