import json
from fractions import Fraction
from itertools import product
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from test_audit_paired_attempt_outcome_time import result
from tools.audit_paired_attempt_value import audit, policy_sha256


def go(rows, bounds):
    r, pin = result(rows)
    return audit(r, expected_initiated_ids_sha256=pin, success_value_bounds_s=bounds,
                 expected_policy_sha256=policy_sha256(bounds))


class AttemptValueTest(unittest.TestCase):
    def test_exact_switch_and_endpoint_ties(self):
        rows = [(9, "success", 1, "failed")]
        self.assertEqual(go(rows, ["0", "7"])["preference"], "CANDIDATE_STRICT")
        self.assertEqual(go(rows, ["0", "8"])["preference"], "CANDIDATE_WEAK")
        self.assertEqual(go(rows, ["8", "8"])["preference"], "ALL_TIE")
        self.assertEqual(go(rows, ["8", "9"])["preference"], "BASELINE_WEAK")
        self.assertEqual(go(rows, ["9", "10"])["preference"], "BASELINE_STRICT")
        got = go(rows, ["7", "12"])
        self.assertEqual(got["preference"], "AMBIGUOUS")
        self.assertEqual(got["candidate_minus_baseline_value_bounds_s"], ["-4", "1"])
        self.assertEqual(got["min_success_delta_envelope_tie_seconds_per_success"], "8")

    def test_unknown_can_reverse_a_faster_attempt(self):
        got = go([(2, "unknown", 1, "failed"), (1, "failed", 1, "unknown")], ["3", "3"])
        self.assertEqual(got["candidate_minus_baseline_success_count_bounds"], [-1, 1])
        self.assertEqual(got["candidate_minus_baseline_value_bounds_s"], ["-2", "4"])
        self.assertEqual(got["preference"], "AMBIGUOUS")
        self.assertEqual(got["minimum_value_witness"]["success_count_delta"], -1)

    def test_exact_against_outcome_completion_enumeration(self):
        outcomes = {"success": [1], "timeout": [0], "unknown": [0, 1]}
        for codes in product(outcomes, repeat=4):
            for dt, values in product(("0.5", "1", "2.25"), (("0", "1.5"), ("2.5", "3"))):
                got = go([(1, codes[0], dt, codes[1]), (2, codes[2], 2, codes[3])], values)
                choices = [v * (b + d - a - c) - (Fraction(dt) - 1)
                           for a, b, c, d in product(*(outcomes[s] for s in codes))
                           for v in map(Fraction, values)]
                self.assertEqual(got["candidate_minus_baseline_value_bounds_s"],
                                 list(map(str, [min(choices), max(choices)])))

    def test_cli_and_mismatched_pins(self):
        r, pin = result([(2, "success", 1, "timeout")])
        root = Path(__file__).resolve().parents[1]
        self.assertEqual(policy_sha256(["0.0", "02.00"]), policy_sha256(["0", "2"]))
        for b in (["-1", "0"], ["2", "1"], ["0", "NaN"], ["0", 2]):
            with self.assertRaises(ValueError):
                policy_sha256(b)
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "receipt.json"
            f.write_text(json.dumps(r))
            cmd = [sys.executable, str(root / "tools/audit_paired_attempt_value.py"), str(f),
                   "--expected-initiated-ids-sha256", pin, "--seconds-per-success", "0", "2",
                   "--expected-policy-sha256"]
            actual = subprocess.run(cmd + [policy_sha256(["0", "2"])], capture_output=True)
            self.assertEqual(actual.returncode, 0, actual.stderr)
            self.assertEqual(json.loads(actual.stdout)["preference"], "AMBIGUOUS")
            self.assertEqual(subprocess.run(cmd + [policy_sha256(["0", "3"])],
                                            capture_output=True).returncode, 2)
            r["candidate_receipts"].clear()
            f.write_text(json.dumps(r))
            self.assertEqual(subprocess.run(cmd + [policy_sha256(["0", "2"])],
                                            capture_output=True).returncode, 2)


if __name__ == "__main__":
    unittest.main()
