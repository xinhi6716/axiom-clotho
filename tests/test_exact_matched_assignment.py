from fractions import Fraction as F
from itertools import product
import unittest

from groupbench.metrics import exact_matched_assignment_test as evaluate


def setup(deltas):
    rows, plan = [], {}
    for i, d in enumerate(deltas):
        a, b = f"{i}.A", f"{i}.B"
        n = d.denominator
        rows.extend(((a, max(0, -d.numerator), n), (b, max(0, d.numerator), n)))
        plan[f"pair{i}"] = (a, b, n)
    return rows, plan


class TestExactMatchedAssignment(unittest.TestCase):
    def test_ties_and_rational_rates_match_full_assignment_reference(self):
        grid = tuple(F(x) for x in ("-1", "-2/3", "0", "1/3", "1"))
        for d in product(grid, repeat=4):
            rows, plan = setup(d)
            got = evaluate(rows[::-1], expected_pairs=plan)
            actual = sum(d)
            null = [sum(dx*s for dx, s in zip(d, flips))
                    for flips in product((-1, 1), repeat=len(d))]
            self.assertEqual(got["observed_b_minus_a"], actual/4)
            for k, rule in (("greater", lambda x: x >= actual),
                            ("less", lambda x: x <= actual),
                            ("two_sided", lambda x: abs(x) >= abs(actual))):
                self.assertEqual(got["p_value_" + k], F(sum(map(rule, null)), len(null)))

    def test_design_resolution_and_support_with_zero_pairs(self):
        for x, two in ((5, F(1, 16)), (6, F(1, 32))):
            rows, plan = setup([F(1)]*x + [F(0)]*2)
            got = evaluate(rows, expected_pairs=plan)
            self.assertEqual(got["p_value_two_sided"], two)
            self.assertEqual(got["p_value_greater"], two/2)
            self.assertEqual(got["p_value_less"], 1)
            self.assertEqual(got["randomization_assignments"], 2**(x+2))

    def test_largest_supported_reference_and_global_roster_integrity(self):
        rows, plan = setup([F(1)]*32)
        self.assertEqual(evaluate(rows, expected_pairs=plan)["p_value_two_sided"], F(1, 2**31))
        for observed, pairs in (
            (rows[:-1], plan), ([rows[1], *rows[1:]], plan),
            ([("0.A", True, 1), *rows[1:]], plan), ([("0.A", 0, 2), *rows[1:]], plan),
            (rows, {**plan, "pair0": ("1.A", "0.B", 1)}),
        ):
            with self.subTest(observed=observed[:2]), self.assertRaises(ValueError):
                evaluate(observed, expected_pairs=pairs)
