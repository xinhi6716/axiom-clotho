import unittest
from fractions import Fraction
from itertools import product

from groupbench.metrics import bound_assigned_loss_with_missing_attempts


class AssignedLossMissingTest(unittest.TestCase):
    def test_equal_acceptance_can_hide_reversed_assignment_effect(self):
        assignment = {"cL": "A", "cH": "A", "sL": "B", "sH": "B"}
        rows = [("cL", 2), ("cH", None), ("sL", None), ("sH", 7)]
        result = bound_assigned_loss_with_missing_attempts(
            rows, expected_assignment=assignment, loss_support=(0, 8))
        self.assertEqual(result["observed_only_b_minus_a"], 5)
        self.assertEqual(result["all_attempt_b_minus_a_bounds"], (Fraction(-3, 2), Fraction(13, 2)))
        complete = bound_assigned_loss_with_missing_attempts(
            [("cL", 2), ("cH", 8), ("sL", 1), ("sH", 7)],
            expected_assignment=assignment, loss_support=(0, 8))
        self.assertEqual(complete["all_attempt_b_minus_a_bounds"], (-1, -1))

    def test_enum_endpoints_sharp_with_negative_fractional_support(self):
        assignment = {"a": "A", "b": "A", "c": "B", "d": "B", "e": "B"}
        lo, hi = Fraction(-1, 3), Fraction(4, 5)
        for values in product((None, lo, Fraction(0), hi), repeat=len(assignment)):
            rows = list(zip(assignment, values))
            bounds = bound_assigned_loss_with_missing_attempts(
                rows, expected_assignment=assignment, loss_support=(lo, hi))
            choices = [(lo, hi) if v is None else (v,) for v in values]
            deltas = [sum(t[2:]) / 3 - sum(t[:2]) / 2 for t in product(*choices)]
            self.assertEqual(bounds["all_attempt_b_minus_a_bounds"], (min(deltas), max(deltas)))
            self.assertEqual(bounds["arms"]["B"]["observed"], sum(v is not None for v in values[2:]))

    def test_missing_row_duplicate_nonfinite_bool_and_support_violation_reject(self):
        assignment = {"a": "A", "b": "B"}
        for rows in ([("a", None)], [("a", 0), ("c", 0)], [("a", None), ("a", 0)],
                     [("a", float("nan")), ("b", 0)], [("a", True), ("b", 0)],
                     [("a", 4), ("b", 0)]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                bound_assigned_loss_with_missing_attempts(
                    rows, expected_assignment=assignment, loss_support=(0, 3))

    def test_complete_missing_arm_retains_all_attempts(self):
        result = bound_assigned_loss_with_missing_attempts(
            [("a", None), ("b", 0)], expected_assignment={"a": "A", "b": "B"},
            loss_support=(0, 1))
        self.assertIsNone(result["observed_only_b_minus_a"])
        self.assertEqual(result["arms"]["B"]["observed"], 1)
        self.assertEqual(result["all_attempt_b_minus_a_bounds"], (-1, 0))
