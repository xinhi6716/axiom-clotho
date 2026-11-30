import unittest
from fractions import Fraction
from itertools import combinations, product

from groupbench.metrics import (bound_monotone_selective_cost, bound_signed_selective_cost,
                                bound_paired_two_stage_policy_cost, diagnose_assignment_delivery_contrast,
                                summarize_cluster_saturation_losses)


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

    def test_distinguishes_acting_from_the_value_of_targeting(self):
        inputs = dict(cohort_size=32, selected_size=8, baseline_failures=9,
                      selected_baseline_failures=6, pooled_prevented=4, action_cost=Fraction(1, 4))
        out = bound_monotone_selective_cost(**inputs, compare_alternatives=True)
        self.assertEqual(out["selective_ranking"], "strict_reversal_possible")
        self.assertEqual(out["selective_minus_blanket"], (Fraction(-3, 16), Fraction(-3, 32)))
        self.assertEqual(out["selective_vs_blanket_ranking"], "always_lower")
        self.assertEqual(out["selective_minus_blind_same_budget_expected"], (Fraction(-3, 32), 0))
        self.assertEqual(out["selective_vs_blind_same_budget_expected_ranking"], "lower_or_tie")
        costly = bound_monotone_selective_cost(**(inputs | {"action_cost": 99}), compare_alternatives=True)
        self.assertEqual(costly["selective_ranking"], "always_higher")
        self.assertEqual(costly["selective_minus_blind_same_budget_expected"],
                         out["selective_minus_blind_same_budget_expected"])
        with self.assertRaisesRegex(ValueError, "compare_alternatives"):
            bound_monotone_selective_cost(**inputs, compare_alternatives=1)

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

    def test_expected_random_subset_contrast_against_world_and_assignment_enumeration(self):
        for n in range(1, 6):
            for k in range(n + 1):
                roster = tuple(range(n))
                blind = tuple(combinations(roster, k))
                action_cost, failure_cost = Fraction(2, 7), Fraction(3, 5)
                for f1 in range(k + 1):
                    for f0 in range(n - k + 1):
                        before = (1,) * f1 + (0,) * (k - f1) + (1,) * f0 + (0,) * (n - k - f0)
                        grouped = {}
                        for after in product((0, 1), repeat=n):
                            def cost(acted):
                                mask = set(acted)
                                loss = sum(after[i] if i in mask else before[i] for i in roster)
                                return (action_cost * len(mask) + failure_cost * loss) / n

                            selected = cost(tuple(range(k)))
                            net = sum(before) - sum(after)
                            induced = sum(after[i] > before[i] for i in roster)
                            blind_mean = sum(cost(subset) for subset in blind) / len(blind)
                            for cap in range(induced, n - sum(before) + 1):
                                grouped.setdefault((net, cap), []).append(
                                    (selected - cost(roster), selected - blind_mean))
                        for (net, cap), contrasts in grouped.items():
                            got = bound_signed_selective_cost(
                                cohort_size=n, selected_size=k, baseline_failures=f1 + f0,
                                selected_baseline_failures=f1, pooled_net_prevented=net,
                                max_induced_failures=cap, action_cost=action_cost,
                                failure_cost=failure_cost, compare_alternatives=True)
                            for name, ranking, values in (
                                ("selective_minus_blanket", "selective_vs_blanket_ranking",
                                 [a for a, _ in contrasts]),
                                ("selective_minus_blind_same_budget_expected",
                                 "selective_vs_blind_same_budget_expected_ranking",
                                 [b for _, b in contrasts]),
                            ):
                                self.assertEqual(got[name], (min(values), max(values)))
                                signs = frozenset((v > 0) - (v < 0) for v in values)
                                self.assertEqual(got[ranking], {
                                    frozenset((-1,)): "always_lower", frozenset((1,)): "always_higher",
                                    frozenset((0,)): "tie", frozenset((-1, 1)): "strict_reversal_possible",
                                    frozenset((-1, 0, 1)): "strict_reversal_possible",
                                    frozenset((-1, 0)): "lower_or_tie", frozenset((0, 1)): "higher_or_tie",
                                }[signs])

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


class ClusterSaturationTests(unittest.TestCase):
    def test_local_contrast_hides_cross_saturation_difference(self):
        # Per cell: loss = 2 - own + treated peers. Three cells per block.
        # Low active loss=1, sham=3; high active loss=2, sham=4.
        p = {"low": (3, 1), "high": (3, 2)}
        out = summarize_cluster_saturation_losses([("low", 1, 2, 1, 6), ("high", 2, 1, 4, 4)],
                                                expected_plan=p)
        self.assertEqual(out["low"]["action_minus_sham"], -2)
        self.assertEqual(out["high"]["action_minus_sham"], -2)
        self.assertEqual(out["high_minus_low_sham"], 1)
        self.assertEqual(out["high_minus_low_overall"], Fraction(1, 3))

    def test_exact_equal_block_weighting_not_row_weighting(self):
        plan = {"L1": (2, 1), "L2": (20, 10), "H": (3, 2)}
        out = summarize_cluster_saturation_losses(
            [("H", 2, 1, Fraction(1, 3), 1), ("L2", 10, 10, 0, 0), ("L1", 1, 1, 2, 2)], expected_plan=plan)
        self.assertEqual(out["low"]["action_mean"], 1)
        self.assertNotEqual(out["low"]["action_mean"], Fraction(2, 11))
        self.assertEqual(out["high"]["action_mean"], Fraction(1, 6))
        self.assertEqual(out["high"]["overall_mean"], Fraction(4, 9))
        for result in (out["low"], out["high"]):
            p = result["assignment_fraction"]
            self.assertEqual(result["overall_mean"], p*result["action_mean"] + (1-p)*result["sham_mean"])

    def test_rejects_inconsistent_or_ambiguous_denominators(self):
        p = {"L": (3, 1), "H": (3, 2)}
        rows = [("L", 1, 2, 1, 6), ("H", 2, 1, 4, 4)]
        for observed, plan in ((rows[:1], p), (rows[:1]*2, p), (rows, {"L":(3,1),"X":(3,2)}),
                               (rows, p | {"H":(6,2)}), (rows, p | {"H":(3,3)}),
                               (rows, p | {"H":(3,True)}), (rows, p | {"H":(2,1.0)}),
                               ([("L",1,2,1,6.0),rows[1]], p),
                               ([("L",1,1,1,6),rows[1]], p)):
            with self.subTest(observed=observed, plan=plan), self.assertRaises(ValueError):
                summarize_cluster_saturation_losses(observed, expected_plan=plan)
