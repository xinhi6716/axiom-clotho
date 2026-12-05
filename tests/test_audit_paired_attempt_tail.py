from fractions import Fraction
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_attempt_phase_roster import initiated_roster_sha256
from tools.audit_paired_attempt_tail import audit


def attempt(seconds, outcome):
    return {"clock": "DECLARED_COMMON_MONOTONIC_SECONDS", "attempt_window_s": ["0", str(seconds)],
            "terminal_outcome": outcome, "phase_records": []}


def fixture(before, after):
    n = len(before)
    ids = [f"p{i}" for i in range(n)]
    a = {k: attempt(v, "timeout") for k, v in zip(ids, before)}
    b = {k: attempt(v, "failed" if i % 2 else "timeout")
         for i, (k, v) in enumerate(zip(ids, after))}
    return {"initiated_attempt_ids": ids, "baseline_receipts": a, "candidate_receipts": b}


def run(raw, probability="3/4", limit="1"):
    return audit(raw, expected_initiated_ids_sha256=initiated_roster_sha256(raw["initiated_attempt_ids"]),
                 quantile=probability, slowdown_limit_s=limit)


class PairedTailTest(unittest.TestCase):
    def test_same_marginals_can_have_different_paired_tails(self):
        before = [1, 10, 1, 10]
        same = run(fixture(before, before))
        swap = run(fixture(before, [10, 1, 10, 1]))
        self.assertEqual((same["nearest_rank_candidate_minus_baseline_s"],
                          swap["nearest_rank_candidate_minus_baseline_s"]), ("0", "9"))
        self.assertEqual(swap["max_delta_pairs"], ["p0", "p2"])
        self.assertEqual(swap["strictly_above_limit_fraction"], "1/2")
        self.assertEqual(swap["outcome_comparison"]["changed_terminal_outcome"],
                         {"attempt_pairs": 2, "strictly_above_limit_pairs": 0,
                          "max_candidate_minus_baseline_s": "-9"})

    def test_exact_empirical_cdf_oracle_and_boundary(self):
        levels = ["1/10", "1/2", "2/3", "1"]
        for a in product(range(1, 4), repeat=3):
            for i, b in enumerate(product(range(1, 4), repeat=3)):
                q = levels[i % len(levels)]
                got = run(fixture(a, b), q, limit="1")
                observed = [v - u for u, v in zip(a, b)]
                oracle = min(x for x in observed if Fraction(
                    sum(d <= x for d in observed), 3) >= Fraction(q))
                self.assertEqual(got["nearest_rank_candidate_minus_baseline_s"], str(oracle))
                self.assertEqual(got["quantile_at_or_below_limit"], oracle <= 1)
                self.assertEqual(got["strictly_above_limit_pairs"], sum(x > 1 for x in observed))
                self.assertEqual(got["initiated_attempt_pairs"], 3)

    def test_breach_and_tied_boundary_with_changed_outcome(self):
        record = fixture([1, 2, 3], ["1.5", "4", "3.5"])
        equal_limit = run(record, "2/3", "0.5")
        self.assertTrue(equal_limit["quantile_at_or_below_limit"])
        self.assertEqual(equal_limit["strictly_above_limit_attempt_ids"], ["p1"])
        self.assertFalse(run(record, "1", "0.5")["quantile_at_or_below_limit"])

    def test_quantile_pass_can_hide_frozen_individual_slowdown(self):
        raw = fixture([2] * 20, [1] * 19 + [102])
        baseline = run(raw, "19/20", "0")
        self.assertTrue(baseline["quantile_at_or_below_limit"])
        self.assertNotIn("individual_slowdown_gate", baseline)
        kwargs = {"expected_initiated_ids_sha256":
                  initiated_roster_sha256(raw["initiated_attempt_ids"]),
                  "quantile": "19/20", "slowdown_limit_s": "0"}
        bounded = audit(raw, **kwargs, max_individual_slowdown_s="2")
        self.assertEqual(bounded["initiated_attempt_pairs"], 20)
        self.assertEqual(bounded["max_delta_pairs"], ["p19"])
        self.assertEqual(bounded["individual_slowdown_gate"], {
            "limit_s": "2", "all_initiated_pairs_at_or_below_limit": False,
            "strictly_above_limit_pairs": 1, "both_tail_and_individual_limits_met": False,
        })
        boundary = audit(raw, **kwargs, max_individual_slowdown_s="100")
        self.assertTrue(boundary["individual_slowdown_gate"]["both_tail_and_individual_limits_met"])
        with self.assertRaises(ValueError):
            audit(raw, **kwargs, max_individual_slowdown_s="-1")

    def test_pin_omission_and_invalid_contract(self):
        r = fixture([1, 1], [1, 1])
        for q in ("0", "2", "0.1e1", "1/0", 0.5):
            with self.assertRaises(ValueError):
                run(r, q)
        with self.assertRaises(ValueError):
            run(r, limit="-1")
        with self.assertRaisesRegex(ValueError, "external pin"):
            audit(r, quantile="1", slowdown_limit_s="0", expected_initiated_ids_sha256="0" * 64)
        r["candidate_receipts"].pop("p1")
        with self.assertRaisesRegex(ValueError, "exactly match"):
            run(r)

    def test_cli_exit_codes(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "receipt.json"
            record = fixture([1, 2], [2, 2])
            path.write_text(json.dumps(record), encoding="utf-8")
            cmd = [sys.executable, str(root / "tools/audit_paired_attempt_tail.py"), str(path),
                   "--expected-initiated-ids-sha256", initiated_roster_sha256(record["initiated_attempt_ids"]),
                   "--quantile", "1", "--slowdown-limit-s"]
            for limit, code in [("0", 1), ("1", 0), ("-1", 2)]:
                run_cli = subprocess.run(cmd + [limit], capture_output=True, check=False)
                self.assertEqual(run_cli.returncode, code, run_cli.stderr)
            for quantile_limit, individual, code in (("1", "0", 1), ("1", "1", 0),
                                                       ("0", "9/2", 1), ("1", "-1", 2)):
                proc = subprocess.run(cmd + [quantile_limit, "--max-individual-slowdown-s", individual],
                                      capture_output=True, check=False)
                self.assertEqual(proc.returncode, code, proc.stderr)
                if code < 2:
                    gate = json.loads(proc.stdout)["individual_slowdown_gate"]
                    self.assertEqual(gate["both_tail_and_individual_limits_met"], code == 0)


if __name__ == "__main__":
    unittest.main()
