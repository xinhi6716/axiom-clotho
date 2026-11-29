from decimal import Decimal
from fractions import Fraction as F
from itertools import product
import random
import unittest

from groupbench.interval_evaluation import bound_paired_mse_epoch_offsets as bound


class EpochOffsetSumMseTests(unittest.TestCase):
    def test_joint_constraint_can_eliminate_spurious_reversal(self):
        rows = [("a", 0, 0, 1), ("b", 0, 0, 1)]
        roster = [("a", "g", "x"), ("b", "h", "y")]
        support = [("x", -1, 1), ("y", -1, 1)]
        report = bound(rows, expected_roster=roster, epoch_offsets=support)
        self.assertEqual(report["row_weighted"]["b_minus_a_mse_bounds"], (-1, 3))
        report = bound(rows, expected_roster=roster, epoch_offsets=support, offset_sum=0)
        self.assertEqual(report["row_weighted"]["b_minus_a_mse_bounds"], (1, 1))
        for w in report["row_weighted"]["attaining_epoch_offsets"]:
            self.assertEqual(sum(dict(w).values()), 0)

    def test_exact_extreme_with_nonvertex_single_coordinate(self):
        rows = [("a", 0, 0, 1), ("b", 0, 0, -1)]
        roster = [("a", "g", "x"), ("b", "g", "y")]
        support = [("x", 0, 1), ("y", 0, 1)]
        report = bound(rows, expected_roster=roster, epoch_offsets=support, offset_sum=Decimal("0.3"))
        self.assertEqual(report["equal_group"]["b_minus_a_mse_bounds"], (F(7, 10), F(13, 10)))
        self.assertEqual(report["equal_group"]["attaining_epoch_offsets"],
                         ((("x", F(3, 10)), ("y", 0)), (("x", 0), ("y", F(3, 10)))))
        for invalid in (Decimal("2.1"), Decimal("-0.1"), True):
            with self.assertRaises(ValueError):
                bound(rows, expected_roster=roster, epoch_offsets=support, offset_sum=invalid)

    def test_random_exact_endpoint_and_pivot_oracle(self):
        rng = random.Random(9310)
        for _ in range(35):
            ids = ("a", "b", "c")
            ranges = [(a, a + rng.randrange(4)) for a in [-1, -2, 0]]
            support = [(e, *r) for e, r in zip(ids, ranges)]
            lower = sum(a for a, _ in ranges)
            upper = sum(b for _, b in ranges)
            target = F(rng.randrange(2 * lower, 2 * upper + 1), 2)
            unique = [(str(i), "x" if i < 3 else "y", ids[i % 3]) for i in range(5)]
            rows = [(r, *(rng.randrange(-3, 4) for _ in range(3))) for r, _, _ in unique]
            expected = {"row_weighted": [], "equal_group": []}
            for pivot in range(3):
                other = [i for i in range(3) if i != pivot]
                for vals in product(*(ranges[i] for i in other)):
                    d = dict(zip(other, map(F, vals)))
                    d[pivot] = target - sum(vals)
                    lo, hi = ranges[pivot]
                    if not lo <= d[pivot] <= hi:
                        continue
                    err = []
                    for i, (_, y, a, b) in enumerate(rows):
                        truth = y + d[i % 3]
                        err.append((b - truth)**2 - (a - truth)**2)
                    expected["row_weighted"].append(sum(err) / 5)
                    expected["equal_group"].append((sum(err[:3]) / 3 + sum(err[3:]) / 2) / 2)
            got = bound(rows, expected_roster=unique, epoch_offsets=support, offset_sum=float(target))
            for key, values in expected.items():
                self.assertEqual(got[key]["b_minus_a_mse_bounds"], (min(values), max(values)))
