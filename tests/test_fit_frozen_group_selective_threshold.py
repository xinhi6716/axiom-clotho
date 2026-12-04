from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.fit_frozen_group_selective_threshold import fit


def fixture():
    return ({"thresholds": ["3/4", "1/2", 1, 0], "min_overall_coverage": "1/2",
             "min_stratum_coverage": {"method1": "1/2", "method2": "1/2"},
             "max_worst_group_error": "1/2", "held_device_ids": ["held"],
             "calibration": [
                 {"device_id": "01", "group": "waferA", "stratum": "method1"},
                 {"device_id": "02", "group": "waferA", "stratum": "method1"},
                 {"device_id": "03", "group": "waferB", "stratum": "method2"},
                 {"device_id": "04", "group": "waferB", "stratum": "method2"}]},
            {"rows": [
                {"device_id": "01", "confidence": "3/4", "incorrect": False},
                {"device_id": "02", "confidence": "3/4", "incorrect": None},
                {"device_id": "03", "confidence": "3/4", "incorrect": False},
                {"device_id": "04", "confidence": "1/4", "incorrect": True}]})


class GroupThreshold(unittest.TestCase):
    def test_maximize_coverage_first_then_choose_highest_identical_acceptance_threshold(self):
        a, b = fixture()
        self.assertEqual(fit(a, b)["selected"]["threshold"], "0")
        a["thresholds"] = ["3/4", "1/2", 1]
        result = fit(a, b)
        self.assertEqual(result["selected"]["threshold"], "3/4")
        self.assertEqual(result["selected"]["overall_coverage"], "3/4")
        self.assertEqual(result["selected"]["mean_group_upper_error"], "1/4")
        self.assertEqual(result["selected"]["worst_group_upper_error"], "1/2")
        self.assertEqual(result["selected"]["groups"][0]["lower_error"], "0")
        self.assertEqual(result["selected"]["groups"][0]["unresolved"], 1)
        self.assertEqual(result["selected"]["strata"][1]["coverage"], "1/2")

    def test_never_splits_ties_or_treats_unresolved_as_success(self):
        a, b = fixture()
        a["max_worst_group_error"] = 0
        result = fit(a, b)
        self.assertEqual(result["status"], "HOLD")
        self.assertIsNone(result["selected"])
        candidate = next(c for c in result["candidates"] if c["threshold"] == "3/4")
        self.assertEqual(candidate["accepted"], 3)
        self.assertIn("WORST_GROUP_ERROR", candidate["failures"])

    def test_no_empty_group_or_disappearing_stratum(self):
        a, b = fixture()
        a.update(max_worst_group_error=1, thresholds=[1], min_overall_coverage=0)
        b["rows"][0]["confidence"] = 1
        candidate, = fit(a, b)["candidates"]
        self.assertEqual(candidate["accepted"], 1)
        self.assertIsNone(candidate["mean_group_upper_error"])
        self.assertEqual([r["coverage"] for r in candidate["strata"]], ["1/2", "0"])
        self.assertEqual(candidate["failures"], ["STRATUM_COVERAGE", "GROUP_WITH_NO_ACCEPTED_DEVICE"])

    def test_roster_and_data_reject_held_extra_duplicate_and_unrecognized_fields(self):
        a, b = fixture()
        for kind in ("held", "extra", "duplicate", "missing", "fakebool", "test_field", "overlap", "tie"):
            p, e = deepcopy(a), deepcopy(b)
            if kind in ("held", "extra", "duplicate"):
                e["rows"][0]["device_id"] = {"duplicate": "02"}.get(kind, kind)
            elif kind == "missing":
                e["rows"].pop()
            elif kind == "fakebool":
                e["rows"][0]["incorrect"] = 0
            elif kind == "test_field":
                e["rows"][0]["held_label"] = False
            elif kind == "overlap":
                p["held_device_ids"].append("01")
            else:
                p["thresholds"].append("0.75")
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                fit(p, e)

    def test_cli_pins_and_hold_exit(self):
        a, b = fixture()
        a["max_worst_group_error"] = 0
        with tempfile.TemporaryDirectory() as tmp:
            plan, data = Path(tmp) / "plan.json", Path(tmp) / "data.json"
            for value, path in ((a, plan), (b, data)):
                path.write_text(json.dumps(value))
            cmd = [sys.executable, "-m", "tools.fit_frozen_group_selective_threshold", str(plan),
                   str(data), "--expected-plan-sha256", sha256(plan.read_bytes()).hexdigest(),
                   "--expected-evidence-sha256", sha256(data.read_bytes()).hexdigest()]
            hold = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(hold.returncode, 1)
            self.assertEqual(json.loads(hold.stdout)["status"], "HOLD")
            data.write_bytes(data.read_bytes() + b"\n")
            bad = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(bad.returncode, 2)
            self.assertEqual(bad.stdout, "")


if __name__ == "__main__":
    unittest.main()
