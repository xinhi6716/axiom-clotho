from fractions import Fraction
from itertools import product
import json
from math import comb
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from test_audit_paired_attempt_outcome_time import result
from tools.audit_paired_attempt_mcnemar import audit, binomial_tail, policy_sha256


def make(statuses):
    return result([(1, a, 2, b) for a, b in statuses])


def go(statuses, alpha="0.05"):
    r, pin = make(statuses)
    return audit(r, expected_initiated_ids_sha256=pin, alpha=alpha,
                 expected_policy_sha256=policy_sha256(alpha))


def explicit_tail(c, b):
    return Fraction(sum(comb(c+b, j) for j in range(c, c+b+1)), 2**(c+b))


class AttemptMcnemarTest(unittest.TestCase):
    def test_exact_tail_and_no_discordance(self):
        for c, b in product(range(20), repeat=2):
            self.assertEqual(binomial_tail(c, b), explicit_tail(c, b))
        self.assertEqual(go([("success", "success"), ("aborted", "timeout")])[
            "p_value_bounds"], ["1", "1"])
        self.assertEqual(binomial_tail(2000, 0), Fraction(1, 2**2000))
        self.assertEqual(binomial_tail(0, 2000), Fraction(1))

    def test_unknown_can_reverse_inference(self):
        cases = [("failed", "success")] * 4 + [("unknown", "unknown")]
        report = go(cases)
        self.assertEqual(report["p_value_bounds"], ["1/32", "3/16"])
        self.assertEqual(report["decision"], "COMPLETION_SENSITIVE")
        self.assertEqual(go([("failed", "success")] * 5)["decision"],
                         "ALL_COMPLETIONS_REJECT")
        self.assertEqual(go([("failed", "success")] * 4)["decision"],
                         "NO_COMPLETION_REJECTS")
        self.assertEqual(go([("failed", "success")], "0.5")["decision"],
                         "ALL_COMPLETIONS_REJECT")

    def test_exhaustive_explicit_unknown_completions(self):
        choices = {"success": (1,), "failed": (0,), "unknown": (0, 1)}
        for states in product(choices, repeat=6):
            paired = list(zip(states[::2], states[1::2]))
            report = go(paired)
            possible = []
            for z in product(*(choices[s] for s in states)):
                done = list(zip(z[::2], z[1::2]))
                possible.append(explicit_tail(done.count((0, 1)), done.count((1, 0))))
            self.assertEqual(report["p_value_bounds"], [str(min(possible)), str(max(possible))])

    def test_cli_pin_rejects_changed_alpha_and_missing_attempt(self):
        r, pin = make([("timeout", "success")])
        fpath = Path(__file__).resolve().parents[1] / "tools/audit_paired_attempt_mcnemar.py"
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "pair.json"
            f.write_text(json.dumps(r))
            cmd = [sys.executable, str(fpath), str(f), "--expected-initiated-ids-sha256", pin,
                   "--expected-policy-sha256", policy_sha256("0.05"), "--alpha"]
            got = subprocess.run(cmd + ["0.050"], capture_output=True)
            self.assertEqual(got.returncode, 0, got.stderr)
            self.assertEqual(json.loads(got.stdout)["p_value_bounds"], ["1/2", "1/2"])
            for val in ("0", "1", "0.06", "NaN"):
                self.assertEqual(subprocess.run(cmd + [val], capture_output=True).returncode, 2)
            r["baseline_receipts"].clear()
            f.write_text(json.dumps(r))
            self.assertEqual(subprocess.run(cmd + ["0.05"], capture_output=True).returncode, 2)


if __name__ == "__main__":
    unittest.main()
