import unittest
from fractions import Fraction
from itertools import combinations, product

from groupbench.metrics import (bound_monotone_selective_cost, bound_signed_selective_cost,
                                bound_paired_two_stage_policy_cost, diagnose_assignment_delivery_contrast)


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


class TwoStagePolicyCostTests(unittest.TestCase):
    histories = ("AA", "AB", "BA", "BB")

    def test_missing_repeat_can_flip_and_shared_unknown_cancels(self):
        bounds = dict(AA=(2, 4), AB=(3, 3), BA=(1, 1), BB=(2, 2))
        repeat = dict(AA=1, AB=0, BA=0, BB=0)
        stop = dict(AA=0, AB=1, BA=0, BB=0)
        out = bound_paired_two_stage_policy_cost(loss_bounds=bounds, policy_a=stop, policy_b=repeat)
        self.assertEqual(out["cost_b_minus_a"], (-1, 1))
        self.assertEqual(out["varying_histories_with_nonzero_contrast"], 1)
        half = Fraction(1, 2)
        p = dict(AA=half, AB=half, BA=0, BB=0)
        q = dict(AA=half, AB=0, BA=0, BB=half)
        out = bound_paired_two_stage_policy_cost(loss_bounds=bounds, policy_a=p, policy_b=q,
                                                per_action_cost=Fraction(1, 4))
        self.assertEqual(out["cost_b_minus_a"], (Fraction(-5, 8), Fraction(-5, 8)))
        self.assertEqual(out["action_cost_b_minus_a"], Fraction(-1, 8))
        self.assertEqual(out["varying_histories_cancelled"], 1)

    def test_against_simultaneous_vertex_replay(self):
        mixes = [dict(zip(self.histories, (Fraction(i, 4) for i in seq)))
                 for seq in product(range(5), repeat=4) if sum(seq) == 4]
        bounds = dict(zip(self.histories,
                          ((-4, 1), (2, 4), (Fraction(1, 4), Fraction(3, 4)), (3, 3))))
        for a, b in product(mixes, repeat=2):
            def cost(policy, y):
                return sum(policy[h] * (value + Fraction(h.count("A"), 3))
                           for h, value in zip(self.histories, y))
            diffs = [cost(b, y) - cost(a, y) for y in product(*bounds.values())]
            got = bound_paired_two_stage_policy_cost(
                loss_bounds=bounds, policy_a=a, policy_b=b, per_action_cost=Fraction(1, 3))
            self.assertEqual(got["cost_b_minus_a"], (min(diffs), max(diffs)))

    def test_refuses_inexact_or_incompatible_contract(self):
        p = dict(AA=1, AB=0, BA=0, BB=0)
        y = dict(AA=(0, 1), AB=(0, 1), BA=(0, 1), BB=(0, 1))
        setup = dict(loss_bounds=y, policy_a=p, policy_b=p)
        for changes in (dict(loss_bounds={}), dict(loss_bounds=y | {"AA": (3, 2)}),
                        dict(loss_bounds=y | {"AA": (0, 1.0)}), dict(policy_a=p | {"AA": True}),
                        dict(policy_b=p | {"AA": 2}), dict(policy_b=p | {"AA": 2, "BB": -1}),
                        dict(per_action_cost=-1), dict(per_action_cost=0.5)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                bound_paired_two_stage_policy_cost(**(setup | changes))


class AssignmentDeliveryTests(unittest.TestCase):
    def test_command_direct_path_changes_interpretation_not_counts(self):
        setup = dict(sham_arm=(4, 1, 7), command_arm=(4, 3, 5))
        a = diagnose_assignment_delivery_contrast(**setup)
        self.assertEqual(a["assignment_loss_command_minus_sham"], Fraction(-1, 2))
        self.assertEqual(a["delivery_rate_command_minus_sham"], Fraction(1, 2))
        self.assertIsNone(a["conditional_scaled_residual_bounds"])
        b = diagnose_assignment_delivery_contrast(**setup, direct_loss_contrast_bounds=(0, 0))
        self.assertEqual(b["conditional_scaled_residual_bounds"], (-1, -1))
        c = diagnose_assignment_delivery_contrast(sham_arm=setup["sham_arm"], command_arm=(4, 3, 7),
                                                 direct_loss_contrast_bounds=(0, Fraction(1, 2)))
        self.assertEqual(c["assignment_loss_command_minus_sham"], 0)
        self.assertEqual(c["conditional_scaled_residual_bounds"], (-1, 0))

    def test_unequal_denominator_oracle_and_no_ratio_for_zero_or_negative_first_stage(self):
        for n, m in product(range(1, 10), repeat=2):
            for d, e in product(range(n+1), range(m+1)):
                a, b = Fraction(2, 5), Fraction(-3, 7)
                out = diagnose_assignment_delivery_contrast(sham_arm=(n, d, a), command_arm=(m, e, b),
                                                           direct_loss_contrast_bounds=(-1, 2))
                t = b*n - a*m
                q = e*n - d*m
                self.assertEqual(out["assignment_loss_command_minus_sham"], t/(n*m))
                expected = ((t-2*n*m)/q, (t+n*m)/q) if q > 0 else None
                self.assertEqual(out["conditional_scaled_residual_bounds"], expected)

    def test_reject_invalid_even_if_ratio_would_not_report(self):
        s, c = (3, 1, 2), (4, 1, 0)
        inputs = dict(sham_arm=s, command_arm=c)
        for change in (dict(sham_arm=(0, 0, 0)), dict(command_arm=(4, 5, 0)),
                       dict(command_arm=(4, False, 0)), dict(sham_arm=(3, 1, 0.5)),
                       dict(direct_loss_contrast_bounds=(2, 1)),
                       dict(direct_loss_contrast_bounds=(0, True))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                diagnose_assignment_delivery_contrast(**(inputs | change))
