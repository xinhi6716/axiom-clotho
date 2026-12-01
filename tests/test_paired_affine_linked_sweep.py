"""Exact linked offset profile sweep evaluated against the old vertex oracle."""
from fractions import Fraction as Q
import random
import unittest

from tools.paired_affine_offset_mae import OffsetSweep, linked_extrema


def exhaustive(lower, upper, d):
    x, y = (sorted({lower[k].low, lower[k].high, *lower[k].jumps, *upper[k].jumps})
            for k in ('a', 'b'))
    vertices = {(a, b) for a in x for b in y if abs(a-b) <= d}
    for side in (-d, d):
        vertices.update((a, a+side) for a in x if y[0] <= a+side <= y[-1])
        vertices.update((b-side, b) for b in y if x[0] <= b-side <= x[-1])
    if not vertices:
        return None
    axes = ({a for a, _ in vertices}, {b for _, b in vertices})
    lo = [lower[k].at_points(points) for k, points in zip('ab', axes)]
    hi = [upper[k].at_points(points) for k, points in zip('ab', axes)]
    mn = min((lo[0][a]+lo[1][b], a, b) for a, b in vertices)
    mx = min((-hi[0][a]-hi[1][b], a, b) for a, b in vertices)
    return mn[0], -mx[0], {'a': [str(mn[1]), str(mx[1])], 'b': [str(mn[2]), str(mx[2])]}


class LinkedOffsetSweepTests(unittest.TestCase):
    def test_irregular_exact_knots_and_lexicographic_witnesses(self):
        rng = random.Random(481)
        def rand():
            return Q(rng.randrange(-13, 14), rng.randrange(1, 7))
        for i in range(450):
            domains = {k: sorted((rand(), rand())) for k in 'ab'}
            profiles = [{k: OffsetSweep(*domains[k]) for k in 'ab'} for _ in range(2)]
            for p in profiles:
                for obj in p.values():
                    for _ in range(rng.randrange(7)):
                        obj.add(rand(), rand(), rand(), rand(), Q(1, 5))
            d = abs(rand()) if i % 4 else Q(0)
            want = exhaustive(*profiles, d)
            if want is None:
                with self.assertRaisesRegex(ValueError, 'no feasible'):
                    linked_extrema(*profiles, d)
            else:
                self.assertEqual(linked_extrema(*profiles, d), want, i)

    def test_dense_grid_previously_rejected_still_has_exact_tie_witness(self):
        profiles = {k: OffsetSweep(Q(0), Q(600)) for k in 'ab'}
        for sweep in profiles.values():
            for i in range(1, 600):
                sweep.add(Q(i), Q(i), Q(1), Q(0), Q(1))
        result = linked_extrema(profiles, profiles, Q(600))
        self.assertEqual(result, (Q(0), Q(0), dict(a=['0', '0'], b=['0', '0'])))
