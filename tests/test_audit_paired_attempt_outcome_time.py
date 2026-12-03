import json
from fractions import Fraction
from itertools import product
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_attempt_phase_roster import initiated_roster_sha256
from tools.audit_paired_attempt_outcome_time import audit


def result(rows):
    ids = [f"p{i}" for i in range(len(rows))]
    receipt = {"initiated_attempt_ids": ids, "baseline_receipts": {}, "candidate_receipts": {}}
    for key, (bt, bo, ct, co) in zip(ids, rows):
        for role, time, outcome in (("baseline", bt, bo), ("candidate", ct, co)):
            receipt[role + "_receipts"][key] = {
                "clock": "DECLARED_COMMON_MONOTONIC_SECONDS",
                "attempt_window_s": ["0", str(time)],
                "terminal_outcome": outcome, "phase_records": [],
            }
    return receipt, initiated_roster_sha256(ids)


def go(rows):
    r, pin = result(rows)
    return audit(r, expected_initiated_ids_sha256=pin, success_code="success")


class PairedOutcomeTimeTest(unittest.TestCase):
    def test_complete_roster_saving_is_due_to_regression_stratum_arithmetic(self):
        got = go([(4, "success", 5, "success"), (9, "success", 1, "failed"),
                  (1, "timeout", 3, "success"), (5, "unknown", 4, "aborted")])
        self.assertEqual(got["net_candidate_minus_baseline_attempt_seconds"], "-6")
        self.assertEqual(got["nonregression_net_contribution_attempt_seconds"], "2")
        self.assertTrue(got["accounting_net_saving_disappears_without_regression_stratum"])
        self.assertEqual(got["outcome_strata"]["success_regression"][
            "contribution_per_initiated_pair_s"], "-2")
        self.assertFalse(go([(3, "success", 1, "success")])[
            "accounting_net_saving_disappears_without_regression_stratum"])

    def test_exhaustive_exact_stratum_rollups(self):
        options = list(product((1, 2, 3), ("success", "timeout", "failed")))
        for (bt, bo), (ct, co), (bt2, bo2) in product(options, repeat=3):
            rows = [(bt, bo, ct, co), (bt2, bo2, 2, "success")]
            got = go(rows)
            labels = [("both_success", True, True), ("both_non_success", False, False),
                      ("success_regression", True, False), ("success_improvement", False, True)]
            for label, before, after in labels:
                d = [c-b for b,o,c,p in rows if (o=="success")==before and (p=="success")==after]
                actual = got["outcome_strata"][label]
                self.assertEqual(actual["attempt_pairs"], len(d))
                self.assertEqual(actual["gross_faster_attempt_seconds"], str(-sum(x for x in d if x < 0)))
                self.assertEqual(actual["gross_slower_attempt_seconds"], str(sum(x for x in d if x > 0)))
                self.assertEqual(actual["contribution_per_initiated_pair_s"], str(Fraction(sum(d), 2)))
                self.assertEqual(actual["same_elapsed"], d.count(0))

    def test_cli_and_fail_closed(self):
        r, pin = result([(1, "timeout", "1.25", "aborted")])
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "receipt.json"
            f.write_text(json.dumps(r), encoding="utf-8")
            cmd = [sys.executable, str(root / "tools/audit_paired_attempt_outcome_time.py"), str(f),
                   "--expected-initiated-ids-sha256", pin, "--success-code"]
            ok = subprocess.run(cmd + ["success"], capture_output=True, check=False)
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertEqual(json.loads(ok.stdout)["net_candidate_minus_baseline_attempt_seconds"], "1/4")
            self.assertEqual(subprocess.run(cmd + ["timeout"], capture_output=True).returncode, 2)
            r["candidate_receipts"].pop("p0")
            f.write_text(json.dumps(r), encoding="utf-8")
            self.assertEqual(subprocess.run(cmd + ["success"], capture_output=True).returncode, 2)


if __name__ == "__main__":
    unittest.main()
