from fractions import Fraction
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.evaluate_curve_raw_knot_pairs import evaluate


def build(observed, candidate, baseline, *, cap="1", minimum="1", direction="INCREASING"):
    return {"min_common_fraction": minimum, "branches": {"SET": {
        "direction": direction, "max_gap_v": cap, "observed": observed,
        "candidate": candidate, "baseline": baseline}}}


class TestRawKnotPairs(unittest.TestCase):
    def test_hidden_switch_only_resolved_by_measured_interior(self):
        slow = [["0.900", 0], ["1.000", "0.000100"]]
        fast = [["0.900", 0], ["0.945", 0], ["0.955", "0.000100"], ["1.000", "0.000100"]]
        sparse = evaluate(build(slow, slow, fast, cap="0.1"))["branches"]["SET"]
        dense = evaluate(build(fast, slow, fast, cap="0.1"))["branches"]["SET"]
        self.assertEqual(sparse["planned_knots"], 2)
        self.assertEqual(sparse["common_measured_knots"], 2)
        self.assertEqual(sparse["candidate_mae_a_on_common"], "0")
        self.assertEqual(sparse["baseline_mae_a_on_common"], "0")
        self.assertEqual(dense["common_measured_knots"], 4)
        self.assertEqual(dense["candidate_mae_a_on_common"], "9/400000")
        self.assertEqual(dense["baseline_mae_a_on_common"], "0")
        self.assertEqual(dense["knots"][1]["candidate"], {"state": "INTERPOLATED",
                                                          "current_a": "9/200000"})

    def test_truth_mask_no_interpolation_and_nonshared_support(self):
        app = build([[0, None], [1, 3], [2, 4], [3, 6]],
                    [[0, 1], [1, 2], [2, None], [3, 1]],
                    [[0, 1], [1, 4], [2, 5]], minimum="1/3")
        branch = evaluate(app)["branches"]["SET"]
        self.assertEqual(branch["planned_knots"], 4)
        self.assertEqual(branch["measured_knots"], 3)
        self.assertEqual(branch["unmeasured_knots"], 1)
        self.assertEqual(branch["common_measured_knots"], 1)
        self.assertEqual(branch["candidate_missing_measured_knots"], 1)
        self.assertEqual(branch["baseline_missing_measured_knots"], 1)
        self.assertEqual(branch["common_fraction_of_measured"], "1/3")
        self.assertEqual(branch["candidate_mae_a_on_common"], "1")
        self.assertEqual(branch["baseline_mae_a_on_common"], "1")
        self.assertEqual(branch["knots"][0], {"voltage_v": "0", "observed_current_a": None,
                                              "candidate": None, "baseline": None})
        self.assertEqual(branch["knots"][2]["candidate"]["state"], "MASKED")
        self.assertEqual(branch["knots"][3]["baseline"]["state"], "OUTSIDE")

        app["min_common_fraction"] = "1/2"
        limited = evaluate(app)
        self.assertEqual(limited["status"], "HOLD")
        self.assertIsNone(limited["branches"]["SET"]["candidate_mae_a_on_common"])
        self.assertEqual(limited["branches"]["SET"]["common_measured_knots"], 1)

    def test_missing_neighbor_not_bridged_and_gap_does_not_disable_native(self):
        app = build([[0, 1], [1, 1], [2, 1]], [[0, 7], [2, 3]],
                    [[0, 1], [1, 1], [2, 1]], cap="1", minimum="2/3")
        branch = evaluate(app)["branches"]["SET"]
        self.assertEqual(branch["status"], "PASS")
        self.assertEqual([k["candidate"]["state"] for k in branch["knots"]],
                         ["NATIVE", "GAP", "NATIVE"])
        self.assertEqual(branch["candidate_mae_a_on_common"], "4")
        app["branches"]["SET"]["candidate"] = [[0, 7], ["1/2", None], [2, 3]]
        self.assertEqual(evaluate(app)["branches"]["SET"]["knots"][1]["candidate"]["state"],
                         "MASKED")
        app["branches"]["SET"]["candidate"] = [[0, 7], [2, 3]]
        app["branches"]["SET"]["max_gap_v"] = 2
        ctr = evaluate(app)["branches"]["SET"]["knots"][1]
        self.assertEqual(ctr["candidate"], {"state": "INTERPOLATED", "current_a": "5"})

    def test_decreasing_scan_preserves_truth_order(self):
        out = evaluate(build([[2, -2], ["3/2", -1], [1, None], [0, 1]],
                             [[2, -2], [0, 2]], [[2, 0], [1, 0], [0, 0]],
                             cap="2", direction="DECREASING"))["branches"]["SET"]
        self.assertEqual([k["voltage_v"] for k in out["knots"]], ["2", "3/2", "1", "0"])
        self.assertEqual(out["knots"][1]["candidate"], {"state": "INTERPOLATED", "current_a": "-1"})
        self.assertEqual(Fraction(out["candidate_mae_a_on_common"]), Fraction(1, 3))
        self.assertEqual(Fraction(out["baseline_mae_a_on_common"]), Fraction(4, 3))

    def test_singleton_and_missing_measured_truth(self):
        a = build([[1, 2]], [[1, 2]], [[0, 2]], minimum="1")
        r = evaluate(a)["branches"]["SET"]
        self.assertEqual(r["reason"], "INSUFFICIENT_COMMON_KNOT_SUPPORT")
        self.assertEqual(r["candidate_missing_measured_knots"], 0)
        self.assertEqual(r["baseline_missing_measured_knots"], 1)
        a["branches"]["SET"]["observed"] = [[1, None]]
        r = evaluate(a)["branches"]["SET"]
        self.assertEqual(r["reason"], "NO_MEASURED_KNOT")
        self.assertIsNone(r["common_fraction_of_measured"])

    def test_input_contract_and_no_macro_score(self):
        a = build([[0, 1], [1, 1]], [[0, 1], [1, 1]], [[0, 1], [1, 1]])
        self.assertEqual(set(evaluate(a)), {"scope", "status", "min_common_fraction", "branches"})
        a["branches"]["SET"]["observed"] = [[0, 2], ["0/1", 2]]
        with self.assertRaises(ValueError):
            evaluate(a)

    def test_cli_exit_hold_and_duplicate_json_keys(self):
        cli = Path(__file__).resolve().parents[1] / "tools/evaluate_curve_raw_knot_pairs.py"
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / "knots.json"
            samples = [(build([[0, 1]], [[0, 1]], [[0, 1]]), 0),
                       (build([[0, 1]], [[1, 1]], [[0, 1]]), 2)]
            for case, code in samples:
                file.write_text(json.dumps(case), encoding="utf-8")
                result = subprocess.run([sys.executable, str(cli), str(file)],
                                        capture_output=True, text=True, check=False)
                self.assertEqual(result.returncode, code, result.stdout + result.stderr)
            file.write_text('{"min_common_fraction":1,"min_common_fraction":1,"branches":{}}',
                            encoding="utf-8")
            result = subprocess.run([sys.executable, str(cli), str(file)],
                                    capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 2)
            self.assertIn("duplicate", json.loads(result.stdout)["reason"])
