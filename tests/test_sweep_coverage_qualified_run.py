"""Ensure a downstream contiguous-current claim is not inferred from total coverage."""
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

TOOL = Path(__file__).resolve().parents[1] / "tools/check_sweep_coverage.py"
sys.path.insert(0, str(TOOL.parent))
from check_sweep_coverage import longest_qualified_current_run


class QualifiedRunTest(unittest.TestCase):
    def cli(self, plan, sample, *flags):
        with tempfile.TemporaryDirectory() as d:
            p, s = (Path(d) / name for name in ("plan.csv", "samples.csv"))
            p.write_text("sub_sweep_id,expected_points,termination\n" + plan)
            s.write_text("sub_sweep_id,ordinal,current_status,current_A\n" + sample)
            return subprocess.run([sys.executable, str(TOOL), str(p), str(s), *flags],
                                  text=True, capture_output=True, timeout=5)

    def test_fragmented_half_coverage_gate(self):
        sample = "s,5,observed,0\ns,3,observed,-1\ns,1,observed,1\ns,4,invalid,2\ns,2,missing,\n"
        prior = ("--min-qualified-current-fraction", "1/2", "--max-unqualified-current-run", "1")
        base = self.cli("s,6,completed\n", sample, *prior)
        self.assertEqual(base.returncode, 0, base.stderr)
        self.assertNotIn("qualified_current_run", json.loads(base.stdout)["sub_sweeps"][0])
        for threshold, code in (("1", 0), ("2", 1)):
            result = self.cli("s,6,completed\n", sample, *prior, "--min-qualified-current-run", threshold)
            self.assertEqual(result.returncode, code, result.stderr)
            r = json.loads(result.stdout)
            self.assertFalse(r["all_sub_sweeps_eligible"])
            self.assertEqual(r["sub_sweeps"][0]["qualified_current_run"], {
                "longest_points": 1, "earliest_longest_range": [1, 1], "meets_minimum": code == 0})

    def test_absent_sparse_and_threshold_validation(self):
        plan = "empty,999999999,truncated\none,1,completed\n"
        sample = "one,1,observed,-0\n"
        r = self.cli(plan, sample, "--min-qualified-current-run", "1")
        self.assertEqual(r.returncode, 1, r.stderr)
        self.assertIsNone(json.loads(r.stdout)["sub_sweeps"][0]["qualified_current_run"]["earliest_longest_range"])
        for bad in ("0", "01", "-1", "1.0", "1000000000"):
            self.assertEqual(self.cli(plan, sample, "--min-qualified-current-run", bad).returncode, 2)

    def test_exhaustive_contiguous_oracle(self):
        for mask in itertools.product((False, True), repeat=9):
            expected = sorted(
                ((j-i+1, [i+1, j+1]) for i in range(9) for j in range(i, 9) if all(mask[i:j+1])),
                key=lambda x: (-x[0], x[1]),
            )
            points = {i+1: "observed" for i in reversed(range(9)) if mask[i]}
            self.assertEqual(longest_qualified_current_run(points), expected[0] if expected else (0, None))
