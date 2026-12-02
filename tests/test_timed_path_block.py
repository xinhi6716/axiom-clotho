"""Check exact irregular drift cancellation and conditional failure decisions."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

TOOL = Path(__file__).resolve().parents[1] / "tools/audit_timed_path_block.py"
HEADER = "time_s,path,current_a,voltage_v\n"
AB = HEADER + "0,A,1e-5,.095\n1,B,1e-5,.1003\n2,B,1e-5,.1006\n4,A,1e-5,.0962\n"
BA = HEADER + "0,B,1e-5,.100\n1,A,.000010,.0953\n2,A,1e-5,.0956\n4,B,1e-5,.1012\n"


class TimedPathTest(unittest.TestCase):
    def cli(self, data: str, *args: str, bound: str = "0"):
        with TemporaryDirectory() as d:
            f = Path(d) / "block.csv"
            f.write_text(data)
            return subprocess.run([sys.executable, str(TOOL), str(f), "--voltage-error-bound-v", bound, *args],
                                  capture_output=True, text=True, timeout=10)

    def test_irregular_affine_drift_and_orientation(self):
        for data, weights in [(AB, ["5/8", "-1/2", "-1/2", "3/8"]),
                              (BA, ["-5/8", "1/2", "1/2", "-3/8"])]:
            r = self.cli(data)
            self.assertEqual(r.returncode, 1, r.stderr)
            v = json.loads(r.stdout)
            self.assertEqual(v["record_weights_for_a_minus_b"], weights)
            self.assertEqual(v["estimate_a_minus_b_v"], "-1/200")
            self.assertEqual(v["drift_assumption"], "common_affine")

    def test_sharp_drift_bound_and_error_boundary(self):
        q = HEADER + "0,A,1e-5,0\n1,B,1e-5,.001\n2,B,1e-5,.004\n4,A,1e-5,.016\n"
        r = self.cli(q, "--drift-curvature-bound-v-per-s2", ".002")
        self.assertEqual(r.returncode, 0, r.stderr)
        v = json.loads(r.stdout)
        self.assertEqual(v["estimate_a_minus_b_v"], "7/2000")
        self.assertEqual(v["drift_uncertainty_v"], "7/2000")
        self.assertEqual(v["conditional_interval_v"], ["0", "7/1000"])
        self.assertEqual(self.cli(q, "--drift-curvature-bound-v-per-s2", ".001999999999999999999").returncode, 1)
        self.assertEqual(self.cli(AB, bound=".0025").returncode, 0)
        self.assertEqual(self.cli(AB, bound=".00249999999999999999").returncode, 1)

    def test_rejects_order_and_current_mismatch_without_sorting_or_rounding(self):
        for bad in (AB.replace("2,B", "1,B"), AB.replace("2,B", ".5,B"),
                    AB.replace("1,B", "1,A"), AB.replace("2,B,1e-5", "2,B,.00001000000000000000000001"),
                    AB.replace(".1006", "Infinity"), AB.replace(".1006", ""),
                    AB + "5,A,1e-5,.1\n"):
            r = self.cli(bad)
            self.assertEqual(r.returncode, 2)
            self.assertEqual(r.stdout, "")
        self.assertEqual(self.cli(AB, "--drift-curvature-bound-v-per-s2", "-1").returncode, 2)
        alias = AB.replace("0,A,", "1,A,").replace("1,B,", "1.00000000000000000001,B,").replace(
            "2,B,", "1.00000000000000000002,B,").replace("4,A,", "1.00000000000000000004,A,")
        r = self.cli(alias)
        self.assertEqual(r.returncode, 1, r.stderr)
        self.assertEqual(json.loads(r.stdout)["estimate_a_minus_b_v"], "-1/200")
