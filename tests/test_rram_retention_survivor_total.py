from fractions import Fraction
from itertools import product
import json
import unittest

from test_rram_retention_stage_bounds import BOUNDS, cli, endpoints


class VerifiedSurvivorTotal(unittest.TestCase):
    def test_cli_uses_total_without_treating_unknowns_as_survivors(self):
        counts = (8, 1, 5, 1, 0)
        metadata = ("--later-failures-with-unknown-ramp", "3",
                    "--later-clear-with-unknown-ramp", "1")
        original = json.loads(cli(*counts, extra=metadata).stdout)
        self.assertEqual(endpoints(original["attempted_cohort_bounds"]),
                         (Fraction(5, 8), Fraction(7, 8)))
        result = cli(*counts, extra=(*metadata, "--verified-ramp-survivors", "7"))
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["documented_ramp_survivors"], 2)
        self.assertEqual(report["verified_ramp_survivors"], 7)
        self.assertEqual(report["conditional_status"], "defined_with_verified_ramp_survivors")
        self.assertEqual(endpoints(report["attempted_cohort_bounds"]),
                         (Fraction(5, 8), Fraction(6, 8)))
        self.assertEqual(endpoints(report["conditional_on_actual_ramp_survival_bounds"]),
                         (Fraction(4, 7), Fraction(5, 7)))
        self.assertEqual(report["conditional_bound_extremizing_survivor_counts"],
                         {"at_lower_bound_witness": 7, "at_upper_bound_witness": 7})

    def test_no_documented_survivors_but_external_total_or_confirmed_empty(self):
        for total, attempted, conditional, status in (
            (0, (Fraction(1), Fraction(1)), None, "verified_empty_survivor_cohort"),
            (2, (Fraction(1, 3), Fraction(2, 3)), (Fraction(0), Fraction(1, 2)),
             "defined_with_verified_ramp_survivors"),
        ):
            result = cli(3, 0, 3, 0, 0, extra=("--later-clear-with-unknown-ramp", "2",
                                                     "--verified-ramp-survivors", str(total)))
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report["conditional_status"], status)
            self.assertEqual(endpoints(report["attempted_cohort_bounds"]), attempted)
            value = report["conditional_on_actual_ramp_survival_bounds"]
            self.assertEqual(endpoints(value) if value is not None else value, conditional)

    def test_incompatible_totals_reject_without_json(self):
        for total in (-1, 1, 8):
            result = cli(8, 1, 5, 1, 0, extra=("--verified-ramp-survivors", str(total)))
            self.assertEqual(result.returncode, 2)
            self.assertEqual(result.stdout, "")
            self.assertIn("survivor total conflicts", result.stderr)
        for invalid in (True, 3.0, "3"):
            with self.assertRaises(ValueError):
                BOUNDS(8, 1, 5, 1, 0, verified_ramp_survivors=invalid)

    def test_exact_intervals_match_enumerated_completions(self):
        cases = 0
        for n in range(1, 7):
            for ramp, unk, late, missing, known_fail, known_clear in product(range(n + 1), repeat=6):
                known_survivors = n - ramp - unk
                if known_survivors < 0 or late + missing > known_survivors or known_fail + known_clear > unk:
                    continue
                allowed = ([(0, 1)] * known_fail + [(0, 2)] * known_clear
                           + [(0, 1, 2)] * (unk - known_fail - known_clear))
                outcomes = {}
                for assignment in product(*allowed):
                    s = n - ramp - assignment.count(0)
                    for completion in product((0, 1), repeat=missing):
                        later = late + assignment.count(1) + sum(completion)
                        outcomes.setdefault(s, set()).add((n - s + later, later))
                for s, pairs in outcomes.items():
                    considered = BOUNDS(n, ramp, unk, late, missing, known_fail, known_clear,
                                        verified_ramp_survivors=s)
                    whole, after = zip(*pairs)
                    self.assertEqual(endpoints(considered["attempted_cohort_bounds"]),
                                     (Fraction(min(whole), n), Fraction(max(whole), n)))
                    cond = considered["conditional_on_actual_ramp_survival_bounds"]
                    if not s:
                        self.assertIsNone(cond)
                    else:
                        self.assertEqual(endpoints(cond),
                                         (Fraction(min(after), s), Fraction(max(after), s)))
                    cases += 1
        self.assertGreater(cases, 1000)


if __name__ == "__main__":
    unittest.main()
