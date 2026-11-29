from fractions import Fraction as F
from itertools import product
import unittest

from groupbench.metrics import bound_paired_verifier_outcomes


class TestPairedVerifierOutcomes(unittest.TestCase):
    def test_pass_only_precision_can_improve_while_valid_yield_drops(self):
        patterns = ((70, True, True, True), (2, True, True, False),
                    (10, True, False, True), (8, True, False, False),
                    (10, False, False, None))
        rows = [(str(i) + "-" + str(j), a, b, good)
                for i, (n, a, b, good) in enumerate(patterns) for j in range(n)]
        got = bound_paired_verifier_outcomes(rows, expected_roster=[r[0] for r in rows])
        self.assertGreater(F(70, 72), F(80, 90))
        self.assertEqual(got["b_minus_a_accept_rate"], F(-18, 100))
        self.assertEqual(got["b_minus_a_false_accept_rate_bounds"], (F(-8, 100),) * 2)
        self.assertEqual(got["b_minus_a_valid_accept_rate_bounds"], (F(-10, 100),) * 2)

    def test_only_discordant_unknown_endpoint_matters_to_contrast(self):
        rows = [("both", True, True, None), ("neither", False, False, None),
                ("b", False, True, None), ("a", True, False, True)]
        got = bound_paired_verifier_outcomes(rows[::-1], expected_roster=[r[0] for r in rows])
        self.assertEqual(got["missing_endpoint"],
                         {"a_only_accept": 0, "b_only_accept": 1, "concordant": 2})
        self.assertEqual(got["b_minus_a_accept_rate"], 0)
        self.assertEqual(got["b_minus_a_false_accept_rate_bounds"], (0, F(1, 4)))
        self.assertEqual(got["b_minus_a_valid_accept_rate_bounds"], (F(-1, 4), 0))
        self.assertEqual(got["by_policy"]["A"]["valid_accept_rate_bounds"], (F(1, 4), F(1, 2)))
        self.assertEqual(got["by_policy"]["B"]["valid_accept_rate_bounds"], (0, F(1, 2)))

    def test_bounds_match_every_completion_exhaustively(self):
        kinds = list(product((False, True), (False, True), (False, True, None)))
        roster = ["a", "b", "c"]
        for types in product(kinds, repeat=3):
            rows = [(label, *entry) for label, entry in zip(roster, types)]
            got = bound_paired_verifier_outcomes(rows, expected_roster=roster)
            false, valid = [], []
            m = sum(y is None for _, _, y in types)
            for completed in product((False, True), repeat=m):
                unknown = iter(completed)
                ff = vv = 0
                for a, b, y in types:
                    y = next(unknown) if y is None else y
                    d = int(b) - int(a)
                    ff += 0 if y else d
                    vv += d if y else 0
                false.append(F(ff, 3))
                valid.append(F(vv, 3))
                self.assertEqual(F(ff + vv, 3), got["b_minus_a_accept_rate"])
            self.assertEqual(got["b_minus_a_false_accept_rate_bounds"], (min(false), max(false)))
            self.assertEqual(got["b_minus_a_valid_accept_rate_bounds"], (min(valid), max(valid)))

    def test_unknown_decision_integer_flags_missing_or_duplicate_attempts_are_rejected(self):
        row = ("a", True, False, None)
        cases = [
            ([], []), ([row], ["a", "b"]), ([row], ["b"]),
            ([row, row], ["a", "b"]), ([row, row], ["a", "a"]),
            ([row], ["\ud800"]), ([("a", None, False, None)], ["a"]),
            ([("a", False, 1, None)], ["a"]),
            ([("a", False, True, 0)], ["a"]),
        ]
        for rows, roster in cases:
            with self.subTest(rows=rows, roster=roster), self.assertRaises(ValueError):
                bound_paired_verifier_outcomes(rows, expected_roster=roster)
