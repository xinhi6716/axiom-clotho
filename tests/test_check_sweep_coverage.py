"""Synthetic regression cases for public sweep coverage CLI."""
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.check_sweep_coverage import audit


P = "sub_sweep_id,expected_points,termination\n"
S = "sub_sweep_id,ordinal,current_status,current_A\n"
SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "check_sweep_coverage.py"


def run_audit(plan, samples, **kwargs):
    return audit(StringIO(P + plan), StringIO(S + samples), **kwargs)


class SweepCoverageTests(unittest.TestCase):
    def test_interleaved_truncated_and_complete_blocks_remain_distinct(self):
        plan = "A,5,truncated\nB,5,completed\n"
        pairs = [("A", 1), ("B", 2), ("A", 3), ("B", 1), ("A", 2),
                 ("B", 4), ("B", 3), ("B", 5)]
        samples = "".join(f"{key},{i},observed,0\n" for key, i in pairs)
        result = run_audit(plan, samples)
        self.assertEqual(result["expected_points"], 10)
        self.assertEqual(result["observed_current_points"], 8)
        self.assertFalse(result["all_sub_sweeps_eligible"])
        a, b = result["sub_sweeps"]
        self.assertEqual(a["absent_ordinal_ranges"], [[4, 5]])
        self.assertFalse(a["eligible_for_complete_sweep_scoring"])
        self.assertTrue(b["eligible_for_complete_sweep_scoring"])
        self.assertEqual(b["absent_ordinal_ranges"], [])

    def test_status_and_termination_are_not_inferred(self):
        result = run_audit(
            "A,5,completed\nB,1,truncated\nC,1,unknown\nD,1,unknown\n",
            "A,1,observed,-0.0\nA,3,invalid,2e-9\nA,4,missing,\nA,5,unknown,\n"
            "B,1,observed,0\nC,1,observed,0\n",
        )
        a, b, c, d = result["sub_sweeps"]
        self.assertEqual(a["absent_ordinal_ranges"], [[2, 2]])
        self.assertEqual(a["present_by_current_status"],
                         dict(observed=1, invalid=1, missing=1, unknown=1))
        self.assertTrue(b["rows_complete"])
        self.assertTrue(b["current_coverage_complete"])
        self.assertFalse(b["eligible_for_complete_sweep_scoring"])
        self.assertFalse(c["eligible_for_complete_sweep_scoring"])
        self.assertEqual(d["absent_ordinal_ranges"], [[1, 1]])
        self.assertFalse(d["rows_complete"])

    def test_declared_acquisition_order_rejects_per_sweep_reversal(self):
        plan = "A,2,completed\nB,2,completed\n"
        reversed_a = "A,2,observed,0\nB,1,observed,0\nA,1,observed,0\nB,2,observed,0\n"
        undeclared = run_audit(plan, reversed_a)
        self.assertFalse(undeclared["acquisition_order_checked"])
        self.assertTrue(undeclared["all_sub_sweeps_eligible"])
        with self.assertRaisesRegex(ValueError, "samples: line 4: acquisition order.*A.*2 to 1"):
            run_audit(plan, reversed_a, acquisition_order=True)
        ordered = "A,1,observed,0\nB,1,observed,0\nA,2,observed,0\nB,2,observed,0\n"
        result = run_audit(plan, ordered, acquisition_order=True)
        self.assertTrue(result["acquisition_order_checked"])
        self.assertTrue(result["all_sub_sweeps_eligible"])
        # Increasing but gapped ordinals are not evidence of completeness.
        result = run_audit("A,3,truncated\n", "A,1,observed,0\nA,3,unknown,\n",
                           acquisition_order=True)
        self.assertFalse(result["all_sub_sweeps_eligible"])
        self.assertEqual(result["sub_sweeps"][0]["absent_ordinal_ranges"], [[2, 2]])

    def test_cli_declared_order_fails_closed_on_out_of_order_rows(self):
        with tempfile.TemporaryDirectory() as path:
            p, s = Path(path) / "plan.csv", Path(path) / "samples.csv"
            p.write_text(P + "A,2,completed\n", encoding="utf-8")
            s.write_text(S + "A,2,observed,0\nA,1,observed,0\n", encoding="utf-8")
            args = [sys.executable, str(SCRIPT), str(p), str(s), "--require-complete"]
            old_result = subprocess.run(args, capture_output=True, text=True, check=True)
            self.assertTrue(json.loads(old_result.stdout)["all_sub_sweeps_eligible"])
            failed = subprocess.run(args + ["--acquisition-order"], capture_output=True, text=True)
            self.assertEqual(failed.returncode, 2)
            self.assertEqual(failed.stdout, "")
            self.assertIn("acquisition order", failed.stderr)

    def test_large_sparse_plan_reports_compact_ranges(self):
        block, = run_audit("X,999999999,completed\n",
                           "X,2,observed,.1\nX,999999999,observed,1e-500\n")["sub_sweeps"]
        self.assertEqual(block["absent_ordinal_ranges"], [[1, 1], [3, 999999998]])

    def test_invalid_input_fails_closed(self):
        for samples, message in [
            ("B,1,observed,0\n", "unplanned"),
            ("A,1,observed,0\nA,1,observed,0\n", "duplicate ordinal"),
            ("A,2,observed,0\n", "out-of-plan"),
            ("A,1.0,observed,0\n", "positive integer"),
            ("A,1,OK,0\n", "unrecognized current_status"),
            ("A,1,missing,0\n", "must be blank"),
            ("A,1,observed,\n", "finite decimal"),
            ("A,1,observed,NaN\n", "finite decimal"),
            ("A,1,observed,1_0\n", "finite decimal"),
            ("A,1,observed\n", "expected 4 columns"),
        ]:
            with self.subTest(samples=samples):
                with self.assertRaisesRegex(ValueError, message):
                    run_audit("A,1,completed\n", samples)

        for plan in ("", "A,0,completed\n", "A,1,maybe\n",
                     "A,1,unknown\nA,2,truncated\n"):
            with self.subTest(plan=plan), self.assertRaises(ValueError):
                run_audit(plan, "")

    def test_cli_gate_preserves_report_for_incomplete_protocol(self):
        with tempfile.TemporaryDirectory() as path:
            p = Path(path) / "plan.csv"
            s = Path(path) / "samples.csv"
            p.write_text(P + "A,2,truncated\n", encoding="utf-8-sig")
            s.write_text(S + "A,1,observed,0\n", encoding="utf-8-sig")
            args = [sys.executable, str(SCRIPT), str(p), str(s)]
            report = subprocess.run(args, capture_output=True, text=True, check=True)
            gated = subprocess.run(args + ["--require-complete"], capture_output=True, text=True)
            self.assertEqual(gated.returncode, 1)
            self.assertEqual(json.loads(gated.stdout), json.loads(report.stdout))
            p.write_text("wrong header\n", encoding="utf-8")
            bad = subprocess.run(args, capture_output=True, text=True)
            self.assertEqual(bad.returncode, 2)
            self.assertEqual(bad.stdout, "")


if __name__ == "__main__":
    unittest.main()
