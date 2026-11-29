import unittest
from fractions import Fraction
from itertools import combinations

from groupbench.metrics import bound_monotone_selective_cost


class InterventionCostTests(unittest.TestCase):
    def test_same_pooled_benefit_can_reverse_ranking(self):
        out = bound_monotone_selective_cost(
            cohort_size=32, selected_size=8, baseline_failures=9,
            selected_baseline_failures=6, pooled_prevented=4, action_cost=Fraction(1, 4))
        self.assertEqual(out, {
            "selected_prevented": (1, 4),
            "selective_minus_never": (Fraction(-1, 16), Fraction(1, 32)),
            "blanket_minus_never": Fraction(1, 8),
            "blind_same_budget_minus_never_expected": Fraction(1, 32),
            "selective_ranking": "strict_reversal_possible",
        })

    def test_sharp_bounds_against_all_small_completion_assignments(self):
        for n in range(1, 9):
            for selected in range(n + 1):
                for in_fail in range(selected + 1):
                    for out_fail in range(n - selected + 1):
                        m = in_fail + out_fail
                        for pooled in range(m + 1):
                            delta = [Fraction(selected - 2 * sum(i < in_fail for i in allocation), 2*n)
                                     for allocation in combinations(range(m), pooled)]
                            out = bound_monotone_selective_cost(cohort_size=n, selected_size=selected,
                                baseline_failures=m, selected_baseline_failures=in_fail,
                                pooled_prevented=pooled, action_cost=Fraction(1, 2))
                            self.assertEqual(out["selective_minus_never"], (min(delta), max(delta)))
                            signs = set((value > 0) - (value < 0) for value in delta)
                            self.assertEqual(out["selective_ranking"], {
                                frozenset((-1,)): "always_lower", frozenset((1,)): "always_higher",
                                frozenset((0,)): "tie", frozenset((-1, 1)): "strict_reversal_possible",
                                frozenset((-1, 0, 1)): "strict_reversal_possible",
                                frozenset((-1, 0)): "lower_or_tie", frozenset((0, 1)): "higher_or_tie",
                            }[frozenset(signs)])

    def test_invalid_counts_or_inexact_cost_rejected(self):
        defaults = dict(cohort_size=8, selected_size=4, baseline_failures=5,
                        selected_baseline_failures=3, pooled_prevented=2, action_cost=1)
        for changes in (dict(cohort_size=0), dict(selected_size=9), dict(baseline_failures=8),
                        dict(selected_baseline_failures=5), dict(pooled_prevented=6),
                        dict(selected_size=True), dict(action_cost=0.5), dict(action_cost=-1),
                        dict(failure_cost=0), dict(pooled_prevented=False)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                bound_monotone_selective_cost(**(defaults | changes))
