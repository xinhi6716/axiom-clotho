"""Exercise an exact per-sweep point coverage floor through the CLI."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

TOOL = Path(__file__).resolve().parents[1] / "tools/check_sweep_coverage.py"


class FractionTest(unittest.TestCase):
    def check_fraction(self, *args):
        with tempfile.TemporaryDirectory() as d:
            plan = Path(d) / "plan.csv"
            samples = Path(d) / "samples.csv"
            plan.write_text("sub_sweep_id,expected_points,termination\n"
                            "good,3,truncated\ngap,3,completed\nlarge,999999999,unknown\n")
            samples.write_text("sub_sweep_id,ordinal,current_status,current_A\n"
                               "good,3,observed,0\ngood,1,observed,-1\ngood,2,missing,\n"
                               "gap,2,invalid,8\ngap,3,observed,4\nlarge,999999999,observed,0\n")
            return subprocess.run([sys.executable, str(TOOL), plan, samples, *args],
                                  capture_output=True, text=True, timeout=5)

    def test_status_orders_and_independent_eligibility(self):
        got = self.check_fraction("--min-qualified-current-fraction", "2/3")
        self.assertEqual(got.returncode, 1, got.stderr)
        report = json.loads(got.stdout)
        self.assertEqual(report.pop("below_minimum_qualified_current_fraction"), ["gap", "large"])
        self.assertEqual(report.pop("minimum_qualified_current_fraction"),
                         {"numerator": 2, "denominator": 3})
        self.assertEqual(report, json.loads(self.check_fraction().stdout))
        self.assertFalse(report["sub_sweeps"][0]["eligible_for_complete_sweep_scoring"])
        for floor in ("0/1", "1/999999999"):
            got = self.check_fraction("--min-qualified-current-fraction", floor)
            self.assertEqual(got.returncode, 0, got.stderr)
            self.assertEqual(json.loads(got.stdout)["below_minimum_qualified_current_fraction"], [])
        self.assertEqual(self.check_fraction("--min-qualified-current-fraction", "0/1",
                                             "--require-complete").returncode, 1)

    def test_bad_fractions_reject_without_json(self):
        for floor in ("1/0", "3/2", "01/2", "1.0/2", "1/1000000000", "1", "1/ 2"):
            with self.subTest(floor=floor):
                got = self.check_fraction("--min-qualified-current-fraction", floor)
                self.assertEqual(got.returncode, 2)
                self.assertEqual(got.stdout, "")
                self.assertIn("minimum qualified current fraction", got.stderr)
