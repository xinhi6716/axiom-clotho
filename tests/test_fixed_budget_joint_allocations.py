import unittest
from fractions import Fraction

from groupbench.metrics import audit_fixed_budget_joint_allocations


class FixedBudgetJointAllocationTest(unittest.TestCase):
    def setUp(self):
        self.plan = {"u1": ("spread", {"a": (2, 1), "b": (2, 1)}),
                     "u2": ("concentrated", {"c": (2, 2), "d": (2, 0)})}
        self.obs = [("u1", {"a": (2, 1, 3), "b": (2, 1, 3)}),
                    ("u2", {"c": (2, 2, 6), "d": (2, 0, 4)})]

    def test_same_action_budget_all_attempt_contrast(self):
        got = audit_fixed_budget_joint_allocations(self.obs, expected_roster=self.plan)
        self.assertEqual(got, {
            "actions_per_unit": 2, "attempts_per_unit": 4,
            "n_units": {"spread": 1, "concentrated": 1},
            "mean_unit_loss": {"spread": Fraction(6), "concentrated": Fraction(10)},
            "spread_minus_concentrated_mean_unit_loss": Fraction(-4),
        })
        self.assertEqual(audit_fixed_budget_joint_allocations(self.obs[::-1],
                                                              expected_roster=self.plan), got)

    def test_observation_cannot_hide_or_reassign_a_block(self):
        for replacement in ({"c": (2, 2, 6)}, {"c": (2, 1, 6), "d": (2, 1, 4)},
                            {"c": (2, 2, 6), "a": (2, 0, 4)},
                            {"c": (2, 2, 6), "d": (2, False, 4)}):
            with self.subTest(replacement=replacement), self.assertRaises(ValueError):
                audit_fixed_budget_joint_allocations([self.obs[0], ("u2", replacement)],
                                                     expected_roster=self.plan)

    def test_mislabeled_policy_cross_unit_block_and_unequal_budget_fail(self):
        for replacement in (("concentrated", {"c": (2, 1), "d": (2, 1)}),
                            ("concentrated", {"c": (2, 2), "a": (2, 0)}),
                            ("concentrated", {"c": (2, 2), "d": (2, 1)}),
                            ("concentrated", {"c": (3, 2), "d": (2, 0)})):
            with self.subTest(replacement=replacement), self.assertRaises(ValueError):
                audit_fixed_budget_joint_allocations(self.obs, expected_roster={
                    **self.plan, "u2": replacement,
                })

    def test_incomparable_vectors_fail(self):
        plan = {
            "s": ("spread", {"a": (5, 4), "b": (5, 4), "c": (5, 0), "d": (5, 0)}),
            "c": ("concentrated", {"e": (5, 5), "f": (5, 1), "g": (5, 1), "h": (5, 1)}),
        }
        with self.assertRaisesRegex(ValueError, "majorize"):
            audit_fixed_budget_joint_allocations([("s", {}), ("c", {})], expected_roster=plan)
