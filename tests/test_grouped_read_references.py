from fractions import Fraction as F
from itertools import product
import unittest

from groupbench.metrics import compare_grouped_read_references as evaluate


class TestGroupedReadReferences(unittest.TestCase):
    def test_midpoint_error_can_improve_while_read_success_worsens(self):
        plan = {"a": ("g", ("1", "2", "3", "4"))}
        rows = [("a", "1", False, 0), ("a", "2", False, 8),
                ("a", "3", True, 9), ("a", "4", True, 20)]
        got = evaluate(rows, expected_maps=plan, references={"a": (9, 8)})["equal_group"]
        self.assertEqual(got, {"mae_a": F(1, 4), "mae_b": F(5, 4),
                               "balanced_success_a": F(1), "balanced_success_b": F(3, 4)})
        # This different case has a state-mean midpoint outside the separating gap.
        rows[-1] = ("a", "4", True, 100)
        got = evaluate(rows, expected_maps=plan, references={"a": (9, 20)})["equal_group"]
        self.assertLess(got["mae_b"], got["mae_a"])
        self.assertLess(got["balanced_success_b"], got["balanced_success_a"])

    def test_exact_rule_order_imbalanced_states_and_equal_groups(self):
        plan = {"a": ("big", ("x", "y", "z")), "b": ("big", ("x", "y")),
                "c": ("small", ("x", "y"))}
        refs = {"a": (1, 1), "b": (1, 1), "c": (2, 2)}
        rows = [("a", "x", False, 0), ("a", "y", False, 1), ("a", "z", True, 2),
                ("b", "x", False, 0), ("b", "y", True, 1),
                ("c", "x", False, 4), ("c", "y", True, 0)]
        got = evaluate(rows[::-1], expected_maps=plan, references=refs)
        self.assertEqual(got["by_group"]["big"]["balanced_success_a"], F(7, 8))
        self.assertEqual(got["equal_group"]["balanced_success_a"], F(7, 16))
        self.assertEqual(got["nonincreasing_state_mean_maps"], 1)

    def test_fail_closed_for_incomplete_rows_or_states(self):
        plan = {"m": ("g", ["d1", "d2"])}
        rows = [("m", "d1", False, 0), ("m", "d2", True, 3)]
        for observations, refs in product((rows[:-1], [rows[0]]*2,
                                            [rows[0], ("m", "d2", False, 1)],
                                            [rows[0], ("m", "d2", True, float("inf"))]),
                                           ({"m": (1, 2)}, {"m": (True, 2)})):
            with self.assertRaises(ValueError):
                evaluate(observations, expected_maps=plan, references=refs)
