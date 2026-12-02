"""Exercise the longest unqualified-current run through the public CLI."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

TOOL = Path(__file__).resolve().parents[1] / "tools/check_sweep_coverage.py"


class UnqualifiedRunTest(unittest.TestCase):
    def run_cli(self, plan, rows, *flags):
        with tempfile.TemporaryDirectory() as d:
            plan_file, sample_file = (Path(d) / name for name in ("plan.csv", "samples.csv"))
            plan_file.write_text("sub_sweep_id,expected_points,termination\n" + plan)
            sample_file.write_text("sub_sweep_id,ordinal,current_status,current_A\n" + rows)
            return subprocess.run([sys.executable, str(TOOL), str(plan_file), str(sample_file),
                                   *flags], text=True, capture_output=True, timeout=5)

    def test_mixed_gap_ties_and_inclusive_gate(self):
        plan = "s,10,truncated\n"
        rows = "\n".join([
            "s,8,observed,-0", "s,7,unknown,0", "s,4,observed,0",
            "s,1,invalid,30", "s,3,missing,", "s,10,observed,1",
        ]) + "\n"
        result = self.run_cli(plan, rows, "--max-unqualified-current-run", "3")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertTrue(report["all_sub_sweeps_within_unqualified_run_limit"])
        self.assertFalse(report["all_sub_sweeps_eligible"])
        self.assertEqual(report["sub_sweeps"][0]["unqualified_current_run"], {
            "longest_points": 3, "earliest_longest_range": [1, 3], "within_limit": True,
        })
        for flags in (("--max-unqualified-current-run", "2"),
                      ("--max-unqualified-current-run", "3", "--require-complete")):
            failed = self.run_cli(plan, rows, *flags)
            self.assertEqual(failed.returncode, 1, failed.stderr)
            self.assertEqual(json.loads(failed.stdout)["all_sub_sweeps_within_unqualified_run_limit"],
                             "--require-complete" in flags)

    def test_sparse_and_complete_reports_differ(self):
        plan = "huge,999999999,unknown\nzero,1,completed\n"
        rows = "zero,1,observed,-0\n"
        failed = self.run_cli(plan, rows, "--max-unqualified-current-run", "0")
        self.assertEqual(failed.returncode, 1, failed.stderr)
        huge, zero = json.loads(failed.stdout)["sub_sweeps"]
        self.assertEqual(huge["unqualified_current_run"]["earliest_longest_range"], [1, 999999999])
        self.assertEqual(huge["unqualified_current_run"]["longest_points"], 999999999)
        self.assertEqual(zero["unqualified_current_run"],
                         {"longest_points": 0, "earliest_longest_range": None, "within_limit": True})
        default = self.run_cli(plan, rows)
        self.assertEqual(default.returncode, 0, default.stderr)
        report = json.loads(default.stdout)
        self.assertNotIn("max_unqualified_current_run", report)
        self.assertNotIn("unqualified_current_run", report["sub_sweeps"][0])

    def test_rejects_ambiguous_and_out_of_range_limits(self):
        for threshold in ("-1", "1.0", "01", "1000000000"):
            with self.subTest(threshold=threshold):
                result = self.run_cli("s,1,completed\n", "",
                                      "--max-unqualified-current-run", threshold)
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stdout, "")
                self.assertIn("maximum unqualified current run", result.stderr)
