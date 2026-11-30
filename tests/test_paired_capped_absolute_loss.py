from fractions import Fraction
from itertools import product
import math
import unittest

from groupbench.metrics import paired_capped_absolute_loss_profile


class PairedCappedLossTests(unittest.TestCase):
    def test_same_sign_endpoints_can_hide_interior_preference(self):
        rows = [("1", 0, 0, 4), ("2", 0, 8, 4)]
        roster = [("1", "g"), ("2", "g")]
        out = paired_capped_absolute_loss_profile(rows, expected_roster=roster, cap_bounds=(0, 10))
        self.assertEqual(out["lower_cap_b_minus_a"], 0)
        self.assertEqual(out["upper_cap_b_minus_a"], 0)
        self.assertEqual(out["range_b_minus_a"], (0, 2))
        self.assertEqual(out["maximizing_cap"], 4)
        self.assertFalse(out["strict_rank_reversal_possible"])
        rows[1] = ("2", 0, 10, 4)
        out = paired_capped_absolute_loss_profile(rows, expected_roster=roster, cap_bounds=(1, 10))
        self.assertEqual(out["range_b_minus_a"], (-1, 2))
        self.assertTrue(out["strict_rank_reversal_possible"])

    def test_against_direct_fraction_oracle(self):
        roster = [("1", "west"), ("2", "east")]
        for residuals in product((0, 0.5, 2, 3.25), repeat=4):
            rows = [
                ("1", 1, 1 + residuals[0], 1 - residuals[1]),
                ("2", -1, -1 - residuals[2], -1 + residuals[3]),
            ]
            for lo, hi in ((0, 0), (0, 8), (0.75, 2.5), (4, 5)):
                f = Fraction
                caps = sorted({f(lo), f(hi)} | {f(x) for x in residuals if lo <= x <= hi})
                errors = [tuple(abs(f(y) - f(p)) for p in (a, b)) for _, y, a, b in rows]
                direct = [
                    sum((min(b, cap) - min(a, cap) for a, b in errors), f(0)) / 2
                    for cap in caps
                ]
                out = paired_capped_absolute_loss_profile(
                    rows[::-1], expected_roster=roster, cap_bounds=(lo, hi),
                )
                self.assertEqual(out["n_declared_groups"], 2)
                self.assertEqual(out["range_b_minus_a"], (min(direct), max(direct)))
                self.assertEqual(out["minimizing_cap"], caps[direct.index(min(direct))])
                self.assertEqual(out["maximizing_cap"], caps[direct.index(max(direct))])
                self.assertEqual(out["strict_rank_reversal_possible"], min(direct) < 0 < max(direct))

    def test_fail_closed_and_no_float_overflow(self):
        roster = [("1", "A")]
        largest = float.fromhex("0x1.fffffffffffffp+1023")
        out = paired_capped_absolute_loss_profile(
            [("1", -largest, largest, -largest)], expected_roster=roster,
            cap_bounds=(math.ulp(0.0), largest),
        )
        self.assertEqual(out["range_b_minus_a"], (-Fraction(largest), -Fraction(math.ulp(0.0))))
        for bounds in ((3, 2), (-1, 0), (False, 2), (0, math.inf)):
            with self.assertRaises(ValueError):
                paired_capped_absolute_loss_profile([("1", 0, 0, 0)], expected_roster=roster, cap_bounds=bounds)
        for rows in ([], [("other",0,0,0)], [("1",0,0,0), ("1",1,0,0)]):
            with self.assertRaises(ValueError):
                paired_capped_absolute_loss_profile(rows, expected_roster=roster, cap_bounds=(0, 1))
