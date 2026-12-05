from fractions import Fraction
from itertools import product
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_recipe_time_thickness_support import audit


def inputs(duration=6):
    cfg = {"chamber": "ch1", "target": "target1", "configuration_sha256": "0" * 64}
    return ({"sample": "p1", "context": dict(cfg), "utc_start_s": 10,
             "recipe_duration_s": duration, "measurement": None},
            {"context": dict(cfg), "source_sha256": "1" * 64, "utc_valid_s": [9, 16],
             "rate_nm_per_s": ["1/4", "1/2"], "start_lag_s": [2, 3]})


class RecipeThicknessTest(unittest.TestCase):
    def test_no_calibration_not_a_conversion(self):
        r, _ = inputs()
        got = audit(r)
        self.assertEqual(got["status"], "UNMEASURED_UNKNOWN")
        self.assertIsNone(got["model_support_nm"])
        self.assertEqual(got["recipe_duration_s"], "6")

    def test_conditional_fraction_and_same_time_different_rate(self):
        r, c = inputs()
        v = audit(r, c)
        self.assertEqual(v["status"], "MODEL_DERIVED_ONLY")
        self.assertEqual(v["model_support_nm"], ["3/4", "2"])
        self.assertIsNone(v["direct_measurement_support_nm"])
        c["rate_nm_per_s"] = ["1/2", 1]
        self.assertEqual(audit(r, c)["model_support_nm"], ["3/2", "4"])

    def test_exact_box_through_lag_break(self):
        count = 0
        for d, lo, hi, rl, rh in product(range(1, 7), range(5), range(5), range(1,4), range(1,4)):
            if lo > hi or rl > rh:
                continue
            r, c = inputs(d)
            c["start_lag_s"] = [lo, hi]
            c["rate_nm_per_s"] = [rl, rh]
            values = [rate * max(0, d - lag)
                      for rate, lag in product(range(rl, rh+1), range(lo, hi+1))]
            got = audit(r, c)
            self.assertEqual(list(map(Fraction, got["model_support_nm"])), [min(values), max(values)])
            count += 1
        self.assertEqual(count, 540)

    def test_context_and_whole_interval_validity(self):
        r, c = inputs()
        c["context"]["target"] = "other"
        self.assertEqual(audit(r,c)["calibration_status"], "HOLD_CONTEXT_MISMATCH")
        r, c = inputs("13/2")
        self.assertEqual(audit(r,c)["calibration_status"], "HOLD_OUTSIDE_VALIDITY")
        c["utc_valid_s"][1] = 17
        self.assertEqual(audit(r,c)["calibration_status"], "MODEL_AVAILABLE_CONDITIONAL")

    def test_direct_kept_separate_not_overwritten_by_model(self):
        r, c = inputs()
        r["measurement"] = {"sample": "p1", "thickness_nm": [2, 3], "evidence_sha256": "3"*64}
        got = audit(r, c)
        self.assertEqual(got["status"], "DIRECT_MEASUREMENT_RECEIPT")
        self.assertTrue(got["direct_model_overlap"])
        r["measurement"]["thickness_nm"] = [3, 4]
        self.assertFalse(audit(r,c)["direct_model_overlap"])
        self.assertIsNone(audit(r)["direct_model_overlap"])
        r["measurement"]["sample"] = "p2"
        with self.assertRaises(ValueError):
            audit(r, c)

    def test_independent_cli_pins(self):
        with tempfile.TemporaryDirectory() as d:
            recipe, calibration = (Path(d,n) for n in ("plan","cal"))
            a,b = inputs()
            for file, obj in ((recipe,a),(calibration,b)):
                file.write_bytes(json.dumps(obj).encode())
            digest = lambda file: hashlib.sha256(file.read_bytes()).hexdigest()
            cmd = [sys.executable, "-m", "tools.audit_recipe_time_thickness_support", str(recipe),
                   "--expected-recipe-sha256", digest(recipe)]
            self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 1)
            cmd += ["--calibration", str(calibration), "--expected-calibration-sha256", digest(calibration)]
            self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
            calibration.write_bytes(calibration.read_bytes()+b" ")
            self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 2)
