from decimal import Decimal
from fractions import Fraction
from itertools import product
import unittest

from groupbench.quantity_contract import audit_shared_offset_ratio_order as audit


class TestSharedOffsetRatioOrder(unittest.TestCase):
    def test_same_zero_bias_does_not_cancel_in_a_ratio_comparison(self):
        got = audit((4, 2), (7, 4), offset_bounds=(0, 4))
        self.assertEqual(got.possible_relations, ("first_smaller", "equal", "first_larger"))
        self.assertEqual(got.equality_offset, Fraction(2))
        touch = audit((4, 2), (7, 4), offset_bounds=(0, 2))
        self.assertEqual(touch.possible_relations, ("equal", "first_larger"))

    def test_always_tied_and_singleton(self):
        got = audit((1, 1), (3, 3), offset_bounds=(0, 4))
        self.assertEqual(got.possible_relations, ("equal",))
        self.assertIsNone(got.equality_offset)
        got = audit((4, 2), (7, 4), offset_bounds=(2, 2))
        self.assertEqual(got.possible_relations, ("equal",))
        self.assertEqual(got.equality_offset, Fraction(2))

    def test_exact_decimal_boundary_and_full_domain(self):
        tiny = Decimal("2.000000000000000000000000000001")
        got = audit((4, 2), (7, 4), offset_bounds=(tiny, tiny))
        self.assertEqual(got.possible_relations, ("first_smaller",))
        for x, y, interval in (
            ((1, 1), (2, 3), (-1, 0)), ((0, 1), (2, 3), (-0.25, 0)),
            ((1, 1), (2, 3), (2, 0)), ((True, 2), (2, 3), (0, 1)),
        ):
            with self.assertRaises(ValueError):
                audit(x, y, offset_bounds=interval)

    def test_independent_quotient_and_bisection_oracle(self):
        for a, b, c, d in product(range(1, 6), repeat=4):
            for lo, hi in ((-Decimal("0.5"), 0), (0, 0), (0, 2), (1, 5)):
                left, right = Fraction(lo), Fraction(hi)
                def quotient_sign(t):
                    x, y = (a+t)/(b+t), (c+t)/(d+t)
                    return (x > y) - (x < y)
                signs = {quotient_sign(left), quotient_sign(right)}
                if signs == {-1, 1}:
                    signs.add(0)
                # Independently compare actual ratios on a dense rational grid.
                signs.update(quotient_sign(left+(right-left)*j/16) for j in range(17))
                got = audit((a, b), (c, d), offset_bounds=(lo, hi))
                expected = tuple(k for s, k in ((-1,"first_smaller"),(0,"equal"),
                                                (1,"first_larger")) if s in signs)
                self.assertEqual(got.possible_relations, expected)
                if got.equality_offset is not None:
                    self.assertEqual(quotient_sign(got.equality_offset), 0)
                    self.assertLessEqual(left, got.equality_offset)
                    self.assertLessEqual(got.equality_offset, right)
