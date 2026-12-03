from itertools import product
import json
import subprocess
import sys
import unittest

from tools.audit_deployment_break_even import audit


def receipt(a, b, c, d, k):
    pinned = {"qualification_protocol_sha256": "a"*64, "attempt_accounting_sha256": "b"*64,
              "cost_definition_sha256": "c"*64, "unit": "J"}
    return {
        "qualification": "EXTERNALLY_ESTABLISHED_EQUAL_QUALIFICATION_ALL_INITIATED_ATTEMPTS",
        "baseline": {**pinned, "upfront_cost": str(a), "cost_per_initiated_attempt": str(b)},
        "candidate": {**pinned, "upfront_cost": str(c), "cost_per_initiated_attempt": str(d)},
        "deployment_initiated_attempts": k,
    }


class TestBreakEven(unittest.TestCase):
    def test_decimal_exact_tie_then_first_win(self):
        before = audit(receipt("0.05", "0.07", "0.2", "0.02", 3))
        self.assertEqual(before["positive_tie_status"], "SINGLE")
        self.assertEqual(before["single_positive_tie_initiated_attempts"], 3)
        self.assertEqual(before["first_strict_win_initiated_attempts"], 4)
        self.assertEqual(before["deployment_comparison"], "EXACT_TIE")
        self.assertEqual(audit(receipt("0.05", "0.07", "0.2", "0.02", 4))
                         ["candidate_minus_baseline_at_deployment"], "-1/20")

    def test_no_unbounded_win_when_recurring_cost_is_higher(self):
        report = audit(receipt(10, 2, 1, 4, 5))
        self.assertEqual(report["positive_horizon_status"], "EARLY_ONLY_STRICT_WINS")
        self.assertEqual(report["first_strict_win_initiated_attempts"], 1)
        self.assertEqual(report["last_strict_win_initiated_attempts"], 4)
        self.assertEqual(report["deployment_comparison"], "CANDIDATE_STRICTLY_COSTLIER")

    def test_exhaustive_small_exact_costs(self):
        for a, b, c, d in product(range(6), repeat=4):
            wins = [k for k in range(1, 8) if c+k*d < a+k*b]
            ties = [k for k in range(1, 8) if c+k*d == a+k*b]
            data = audit(receipt(a, b, c, d, 1))
            self.assertEqual(data["first_strict_win_initiated_attempts"], wins[0] if wins else None)
            self.assertEqual(data["last_strict_win_initiated_attempts"], wins[-1] if wins and wins[-1] < 7 else None)
            self.assertEqual(data["single_positive_tie_initiated_attempts"], ties[0] if len(ties) == 1 else None)
            self.assertEqual(data["positive_tie_status"], {0: "NONE", 1: "SINGLE", 7: "ALL_POSITIVE_HORIZONS"}[len(ties)])

    def test_comparability_missing_scope_and_invalid_numbers_reject(self):
        for field, value in [
            ("qualification_protocol_sha256", "0"*64), ("attempt_accounting_sha256", "1"*64),
            ("cost_definition_sha256", "2"*64), ("unit", "mJ"), ("upfront_cost", "-1"),
            ("upfront_cost", 0.1), ("cost_per_initiated_attempt", True),
        ]:
            r = receipt(0, 1, 0, 0, 2)
            r["candidate"][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                audit(r)
        r = receipt(0, 1, 0, 0, 2)
        r["qualification"] = "SUCCESS_ONLY"
        with self.assertRaises(ValueError):
            audit(r)

    def test_cli_malformed_and_no_win_report(self):
        cmd = [sys.executable, "-m", "tools.audit_deployment_break_even", "/dev/stdin"]
        p = subprocess.run(cmd, input='{"qualification":1,"qualification":2}', capture_output=True, text=True)
        self.assertEqual(p.returncode, 2)
        self.assertEqual(p.stdout, "")
        p = subprocess.run(cmd, input=json.dumps(receipt(0, 1, 2, 1, 10)), capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(json.loads(p.stdout)["positive_horizon_status"], "NO_STRICT_WIN")
