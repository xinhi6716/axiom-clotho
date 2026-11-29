import unittest
from fractions import Fraction as F
from itertools import product

from groupbench.metrics import (
    bound_assigned_loss_with_missing_attempts,
    bound_standardized_assignment_loss,
)


class StandardizedAssignmentTest(unittest.TestCase):
    def setUp(self):
        self.plan = {a+s: (s, a) for a in ("A", "B") for s in ("L", "H")}
        self.rows = [("AL", 2), ("AH", None), ("BL", None), ("BH", 7)]
        self.weights = {"L": F(1, 2), "H": F(1, 2)}

    def test_common_support_recovers_balanced_roster_and_narrow_support_rules_out_harm(self):
        wide = bound_standardized_assignment_loss(
            self.rows, expected_assignment=self.plan,
            loss_support_by_stratum={"L": (0, 8), "H": (0, 8)}, target_weights=self.weights)
        naive = bound_assigned_loss_with_missing_attempts(
            self.rows, expected_assignment={u: a for u, (_, a) in self.plan.items()},
            loss_support=(0, 8))
        self.assertEqual(wide["standardized_b_minus_a_bounds"],
                         naive["all_attempt_b_minus_a_bounds"])
        tight = bound_standardized_assignment_loss(
            self.rows, expected_assignment=self.plan,
            loss_support_by_stratum={"L": (0, 2), "H": (7, 8)}, target_weights=self.weights)
        self.assertEqual(tight["standardized_b_minus_a_bounds"], (F(-3, 2), F(0)))
        self.assertIsNone(tight["strata"]["L"]["observed_only_b_minus_a"])

    def test_exact_nonuniform_target_mixture_against_completions(self):
        support = {"L": (F(-1), F(2)), "H": (F(7), F(8))}
        for w in (F(1, 3), F(1, 8), F(3, 4)):
            got = bound_standardized_assignment_loss(
                self.rows[::-1], expected_assignment=self.plan, loss_support_by_stratum=support,
                target_weights={"L": w, "H": 1-w})
            options = [w*(low-2) + (1-w)*(7-high) for low, high in product(*support.values())]
            self.assertEqual(got["standardized_b_minus_a_bounds"], (min(options), max(options)))

    def test_reject_missing_target_arm_contradiction_and_refit_weights(self):
        support = {"L": (0, 2), "H": (7, 8)}
        settings = dict(expected_assignment=self.plan, loss_support_by_stratum=support,
                        target_weights=self.weights)
        for update in ({"target_weights": {"L": .5, "H": .5}},
                       {"target_weights": {"L": F(1, 2), "H": F(1, 3)}},
                       {"loss_support_by_stratum": {"L": (0, 1), "H": (7, 8)}},
                       {"loss_support_by_stratum": {"N": (0, 2), "H": (7, 8)}},
                       {"expected_assignment": {**self.plan, "BL": ("H", "B")}}):
            with self.subTest(update=update), self.assertRaises(ValueError):
                bound_standardized_assignment_loss(self.rows, **{**settings, **update})

    def test_standardization_preserves_stratum_comparison_when_arm_mix_differs(self):
        roster = {"a": ("L", "A"), "b": ("L", "A"), "c": ("L", "B"),
                  "d": ("H", "A"), "e": ("H", "B"), "f": ("H", "B")}
        rows = list(zip(roster, (2, 2, 1, 8, 7, 7)))
        result = bound_standardized_assignment_loss(
            rows, expected_assignment=roster,
            loss_support_by_stratum={"L": (0, 8), "H": (0, 8)}, target_weights=self.weights)
        self.assertEqual(result["standardized_b_minus_a_bounds"], (-1, -1))
        naive = bound_assigned_loss_with_missing_attempts(
            rows, expected_assignment={u: a for u, (_, a) in roster.items()}, loss_support=(0, 8))
        self.assertEqual(naive["all_attempt_b_minus_a_bounds"], (1, 1))
