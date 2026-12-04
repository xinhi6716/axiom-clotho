import copy
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction

from tools.evaluate_frozen_group_selective_threshold import evaluate


def records(rows):
    return [dict(zip(("device_id", "group", "stratum"), r)) for r in rows]


def fixture():
    cal = {"thresholds": ["1/2"], "min_overall_coverage": 1, "min_stratum_coverage": {"S": 1},
           "max_worst_group_error": 0, "calibration": records([("cal-A", "C", "S")]),
           "held_device_ids": ["A", "B", "C", "D"]}
    h = {"rows": records([("A", "G1", "S"), ("B", "G1", "S"),
                          ("C", "G2", "S"), ("D", "G2", "T")])}
    data = {"rows": [
        dict(device_id="A", confidence="1/2", incorrect=False),
        dict(device_id="B", confidence="3/4", incorrect=None),
        dict(device_id="C", confidence="1/3", incorrect=True)]}
    candidate = {"threshold": "1/2", "accepted": 1, "overall_coverage": "1",
                 "worst_group_upper_error": "0", "mean_group_upper_error": "0",
                 "failures": [], "strata": [{"stratum": "S", "accepted": 1, "planned": 1,
                                            "coverage": "1"}]}
    receipt = {"scope": "EMPIRICAL_FROZEN_CALIBRATION_ONLY_NOT_A_GENERALIZATION_GUARANTEE",
               "status": "SELECTED",
               "comparison": "ACCEPT_SCORE_GREATER_THAN_OR_EQUAL_TO_THRESHOLD",
               "selection_policy": "MAX_COVERAGE_THEN_MIN_WORST_UPPER_THEN_MIN_MEAN_UPPER_THEN_HIGHER_THRESHOLD",
               "calibration_devices": 1, "candidates": [candidate],
               "plan_sha256": "a"*64, "evidence_sha256": "b"*64,
               "selected": {**candidate, "groups": [{"group": "C", "accepted": 1}]}}
    return cal, receipt, h, data


def call(cal, fit, h, evidence):
    return evaluate(cal, fit, h, evidence, calibration_plan_sha256="a"*64)


class HeldThresholdTests(unittest.TestCase):
    def test_frozen_ties_no_score_and_zero_group_coverage_keep_denominators(self):
        r = call(*fixture())
        self.assertEqual(r["status"], "EVALUATED")
        self.assertEqual(r["threshold"], "1/2")
        self.assertEqual(r["devices"]["A"]["decision"], "ACCEPTED")
        self.assertEqual(r["devices"]["D"]["decision"], "NO_SCORE")
        self.assertEqual(r["overall"], {"planned": 4, "accepted": 2, "rejected": 1,
                                        "unavailable": 1, "not_evaluated": 0,
                                        "known_errors": 0, "unresolved": 1,
                                        "coverage": "1/2", "error_bounds": ["0", "1/2"]})
        self.assertIsNone(r["groups"]["G2"]["error_bounds"])
        self.assertIsNone(r["equal_group_error_bounds"])
        self.assertEqual(r["strata"]["T"]["coverage"], "0")

    def test_exact_group_bounds_against_completions(self):
        cal, r, h, data = fixture()
        data["rows"][2]["confidence"] = 1
        data["rows"].append(dict(device_id="D", confidence=1, incorrect=None))
        result = call(cal, r, h, data)
        cases = [(Fraction(b, 2), Fraction(1+d, 2))
                 for b, d in itertools.product((0, 1), repeat=2)]
        eq = [(a+b)/2 for a, b in cases]
        worst = [max(a, b) for a, b in cases]
        self.assertEqual(result["equal_group_error_bounds"], [str(min(eq)), str(max(eq))])
        self.assertEqual(result["worst_group_error_bounds"], [str(min(worst)), str(max(worst))])
        h["rows"].reverse()
        data["rows"].reverse()
        self.assertEqual(result, call(cal, r, h, data))

    def test_hold_does_not_activate_a_threshold_from_test_data(self):
        c, r, h, d = fixture()
        r["status"], r["selected"] = "HOLD", None
        r["candidates"][0]["failures"] = ["WORST_GROUP_ERROR"]
        result = call(c, r, h, d)
        self.assertEqual(result["status"], "HOLD_NO_CALIBRATED_THRESHOLD")
        self.assertEqual(result["overall"]["not_evaluated"], 4)
        self.assertIsNone(result["threshold"])
        self.assertIsNone(result["overall"]["error_bounds"])

    def test_no_accepted_devices_stays_hold(self):
        c, r, h, _ = fixture()
        result = call(c, r, h, {"rows": []})
        self.assertEqual(result["status"], "HOLD_NO_ACCEPTED_DEVICES")
        self.assertIsNone(result["overall"]["error_bounds"])
        self.assertEqual(result["overall"]["unavailable"], 4)

    def test_invalid_overlap_allowlist_faked_selection_and_foreign_evidence(self):
        c, r, h, d = fixture()
        c["calibration"][0]["device_id"] = "B"
        with self.assertRaisesRegex(ValueError, "overlaps"):
            call(c, r, h, d)
        c, r, h, d = fixture()
        h["rows"].pop()
        with self.assertRaisesRegex(ValueError, "allowlist"):
            call(c, r, h, d)
        c, r, h, d = fixture()
        for value in ("1/3", "1"):
            altered = copy.deepcopy(r)
            altered["selected"]["threshold"] = value
            with self.assertRaisesRegex(ValueError, "eligible"):
                call(c, altered, h, d)
        for row in (d["rows"][0], dict(device_id="cal-A", confidence=1, incorrect=None)):
            with self.assertRaisesRegex(ValueError, "foreign or duplicate"):
                call(c, r, h, {"rows": [*d["rows"], row]})
        with self.assertRaisesRegex(ValueError, "bind"):
            evaluate(c, r, h, d, calibration_plan_sha256="c"*64)

    def test_cli_checks_all_actual_bytes_and_no_success_receipt_on_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory)/(n+".json") for n in ("calibration-plan","fit","held-plan","held-evidence")]
            cal, report, plan, evidence = fixture()
            def write(p, o):
                p.write_text(json.dumps(o), encoding="utf-8")
                return hashlib.sha256(p.read_bytes()).hexdigest()
            report["plan_sha256"] = write(paths[0], cal)
            pins = [report["plan_sha256"]] + [write(p, o) for p, o in
                                               zip(paths[1:], [report, plan, evidence])]
            cmd = [sys.executable, "-m", "tools.evaluate_frozen_group_selective_threshold",
                   *(str(p) for p in paths)]
            for path, pin in zip(paths, pins):
                cmd.extend([f"--expected-{path.stem}-sha256", pin])
            success = subprocess.run(cmd, capture_output=True, check=True)
            self.assertEqual(json.loads(success.stdout)["held_evidence_sha256"], pins[-1])
            for path in paths:
                raw = path.read_bytes()
                path.write_bytes(raw+b"\n")
                failed = subprocess.run(cmd, capture_output=True)
                self.assertEqual(failed.returncode, 2, failed.stderr)
                self.assertEqual(failed.stdout, b"")
                path.write_bytes(raw)


if __name__ == "__main__":
    unittest.main()
