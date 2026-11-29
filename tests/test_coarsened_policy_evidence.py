import unittest
from fractions import Fraction as F

from groupbench.metrics import summarize_coarsened_policy_evidence


class CoarsenedEvidenceTest(unittest.TestCase):
    def test_disconnected_failure_extrema_can_destroy_guaranteed_value(self):
        # Lower-tail and upper-tail failures don't form one continuous set.
        # Their two extremes still determine regret for the failure report.
        baseline = (-3, 3)
        plans = [
            {"left": ((-3, 1),), "right_failure": ((-1, 3),)},
            {"left": ((-3, -1),), "center_failure": ((-2, 2),), "right": ((1, 3),)},
            {"success": ((-2, 2),), "tail_failure": ((-3, -1), (1, 3))},
        ]
        for cert, risk in zip(plans, (1, 2, 3)):
            got = summarize_coarsened_policy_evidence(
                baseline, outcome_loss_sets=cert, fixed_acquisition_cost=F(1, 2))
            self.assertEqual(got["worst_resolved_pure_regret"], risk)
            self.assertEqual(got["pure_gain_net_of_cost"], F(5, 2)-risk)

    def test_uninformative_failure_cannot_yield_positive_net_gain(self):
        got = summarize_coarsened_policy_evidence(
            (-2, 1), outcome_loss_sets={"success": ((-2, 0),), "failure": ((-2, 1),)},
            fixed_acquisition_cost=2)
        self.assertEqual(got["pure_gain_net_of_cost"], -2)
        self.assertEqual(got["mixed_gain_net_of_cost"], -2)

    def test_coverage_checks_true_set_not_hull_and_fails_closed(self):
        for plan in [
            {"missing_middle": ((-3, -1), (1, 3))},
            {"missing_left": ((-2, 3),)}, {"missing_right": ((-3, 2),)},
            {"out_of_support": ((-4, 3),)}, {"inexact": ((-3., 3),)},
            {"bad_types": ((False, 3),)}, {"empty": ()},
        ]:
            with self.subTest(plan=plan), self.assertRaises(ValueError):
                summarize_coarsened_policy_evidence((-3, 3), outcome_loss_sets=plan)

    def test_boundary_contact_and_one_point_support_are_valid(self):
        got = summarize_coarsened_policy_evidence(
            (-2, 3), outcome_loss_sets={"a": ((-2, 0),), "b": ((0, 3),)})
        self.assertEqual(got["worst_resolved_pure_regret"], 0)
        self.assertEqual(got["pure_gain_net_of_cost"], 2)
        z = summarize_coarsened_policy_evidence((0, 0), outcome_loss_sets={"tied": ((0, 0),)})
        self.assertEqual(z["pure_gain_net_of_cost"], 0)
