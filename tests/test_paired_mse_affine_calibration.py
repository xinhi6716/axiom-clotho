"""Sharp exact calibration support with coupled gain-offset coefficients."""
from collections import Counter
from decimal import Decimal as D
from fractions import Fraction as F
from itertools import product
import random
import unittest

from groupbench.interval_evaluation import bound_paired_mse_affine_calibration as audit


class PairedAffineMSETests(unittest.TestCase):
    def test_rectangle_discards_joint_calibration_and_reverses_preference(self):
        # Target is 1 under both independently certified endpoints. The
        # enclosing rectangle admits impossible true targets 0 and 2.
        rows, roster = [("x", 1, 2, 1)], [("x", "device")]
        line = [(D(".5"), D(".5")), (D("1.5"), D("-.5"))]
        box = list(product((D(".5"), D("1.5")), (D("-.5"), D(".5"))))
        a = audit(rows, expected_roster=roster, calibration_points=line)
        b = audit(rows, expected_roster=roster, calibration_points=box)
        self.assertEqual(a["row_weighted"]["b_minus_a_mse_bounds"], (-1, -1))
        self.assertEqual(a["row_weighted"]["attaining_calibration_points"], ((F(1, 2), F(1, 2)),)*2)
        self.assertEqual(b["row_weighted"]["b_minus_a_mse_bounds"], (-3, 1))

    def test_exact_direct_squares_and_convex_combinations(self):
        rng = random.Random(5434)
        for _ in range(133):
            n = rng.randrange(1, 8)
            rows = [(str(i), *(D(rng.randrange(-10, 11))/4 for _ in range(3))) for i in range(n)]
            roster = [(str(i), rng.choice(("first", "second", "third"))) for i in range(n)]
            group = dict(roster)
            groups = Counter(group.values())
            points = sorted({(D(rng.randrange(1, 8))/4, D(rng.randrange(-8, 9))/4)
                             for _ in range(8)})
            out = audit(rows, expected_roster=roster[::-1], calibration_points=points[::-1])
            rev = audit([(i, y, b, a) for i, y, a, b in rows[::-1]],
                        expected_roster=roster, calibration_points=points)
            probes = [tuple(map(F, p)) for p in points]
            p0 = probes[0]
            interior = [tuple((a + 2*b)/3 for a,b in zip(p0, p)) for p in probes]
            for method in ("row_weighted", "equal_group"):
                def direct(p):
                    g, o = p
                    return sum(((F(b)-(g*F(y)+o))**2 - (F(a)-(g*F(y)+o))**2)
                               / (n if method == "row_weighted" else len(groups)*groups[group[i]])
                               for i, y, a, b in rows)
                lo, hi = min(map(direct, probes)), max(map(direct, probes))
                self.assertTrue(all(lo <= direct(p) <= hi for p in interior))
                self.assertEqual(out[method]["b_minus_a_mse_bounds"], (lo, hi))
                self.assertEqual(rev[method]["b_minus_a_mse_bounds"], (-hi, -lo))
                self.assertEqual(tuple(map(direct, out[method]["attaining_calibration_points"])), (lo, hi))

    def test_rejects_invalid_calibration_or_roster(self):
        row = ("x", 1, 2, 1)
        for rows, roster, points in (
            ([row], [("y", "g")], [(1, 0)]),
            ([row, row], [("x", "g")], [(1, 0)]),
            ([row], [("x", "g"), ("y", "g")], [(1, 0)]),
            ([row], [("x", "g")], []),
            ([row], [("x", "g")], [(0, 0)]),
            ([row], [("x", "g")], [(True, 0)]),
            ([row], [("x", "g")], [(1, float("inf"))]),
            ([row], [("x", "g")], [(1, 0), (D("1.00"), 0)]),
            ([("x", 1, None, 1)], [("x", "g")], [(1, 0)]),
        ):
            with self.assertRaises(ValueError):
                audit(rows, expected_roster=roster, calibration_points=points)
