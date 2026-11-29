import unittest
from fractions import Fraction
from itertools import combinations, product

from groupbench.metrics import bound_monotone_selective_cost, bound_signed_selective_cost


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


class SignedInterventionCostTests(unittest.TestCase):
    def test_net_harm_support_differs_from_gross_prevention(self):
        inputs = dict(cohort_size=32, selected_size=8, baseline_failures=9,
                      selected_baseline_failures=6, action_cost=Fraction(1, 4))
        unrestricted = bound_signed_selective_cost(**inputs, pooled_net_prevented=4)
        cap1 = bound_signed_selective_cost(**inputs, pooled_net_prevented=4, max_induced_failures=1)
        cap0 = bound_signed_selective_cost(**inputs, pooled_net_prevented=4, max_induced_failures=0)
        self.assertEqual(unrestricted["selected_net_prevention"], (1, 6))
        self.assertEqual(unrestricted["selective_minus_never"], (Fraction(-1, 8), Fraction(1, 32)))
        self.assertEqual(cap1["selected_net_prevention"], (1, 5))
        gross = bound_monotone_selective_cost(**inputs, pooled_prevented=4)
        self.assertEqual(cap0.pop("selected_net_prevention"), gross.pop("selected_prevented"))
        self.assertEqual(cap0, gross)

    def test_sharp_against_binary_outcome_worlds_and_aggregate_cap(self):
        for n in range(1, 7):
            for k in range(n+1):
                for f1 in range(k+1):
                    for f0 in range(n-k+1):
                        before = (1,)*f1 + (0,)*(k-f1) + (1,)*f0 + (0,)*(n-k-f0)
                        worlds = [(sum(before) - sum(after), sum(before[:k]) - sum(after[:k]),
                                   sum(b < a for b, a in zip(before, after)))
                                  for after in product((0, 1), repeat=n)]
                        for cap in range(n - sum(before)+1):
                            for net in range(-cap, f1+f0+1):
                                feasible = [x for t, x, h in worlds if t == net and h <= cap]
                                observed = bound_signed_selective_cost(
                                    cohort_size=n, selected_size=k, baseline_failures=f1+f0,
                                    selected_baseline_failures=f1, pooled_net_prevented=net,
                                    max_induced_failures=cap, action_cost=Fraction(1, 3))
                                self.assertEqual(observed["selected_net_prevention"], (min(feasible), max(feasible)))
                                self.assertEqual(observed["selective_minus_never"],
                                                 (Fraction(k-3*max(feasible), 3*n), Fraction(k-3*min(feasible), 3*n)))

    def test_refuses_inconsistent_signed_declarations(self):
        inputs = dict(cohort_size=4, selected_size=2, baseline_failures=2,
                      selected_baseline_failures=1, pooled_net_prevented=-1, action_cost=0)
        self.assertEqual(bound_signed_selective_cost(**inputs)["blanket_minus_never"], Fraction(1, 4))
        for changes in (dict(max_induced_failures=0), dict(max_induced_failures=3),
                        dict(max_induced_failures=True), dict(pooled_net_prevented=3),
                        dict(pooled_net_prevented=0.0), dict(pooled_net_prevented=True),
                        dict(selected_baseline_failures=3), dict(cohort_size=0)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                bound_signed_selective_cost(**(inputs | changes))
