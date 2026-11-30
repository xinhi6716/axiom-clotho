"""Exact marginal bounds for practical paired decisions with missing truth."""

from fractions import Fraction as F
import itertools
import random
import unittest

from groupbench.metrics import paired_mae_missing_bounds


class PracticalMissingBoundsTests(unittest.TestCase):
    def test_same_mae_bounds_do_not_determine_practical_risk(self):
        bounds = []
        expanded = []
        for forecasts in ((2, 0), (1, 1)):
            rows = [('A', None, 0, forecasts[0]), ('B', None, 0, forecasts[1])]
            legacy = paired_mae_missing_bounds(rows, expected_roster=['A', 'B'])
            result = paired_mae_missing_bounds(
                rows, expected_roster=['B', 'A'], practical_margin=1
            )
            expanded.append(result.pop('practical_loss_rate_bounds'))
            self.assertEqual(result, legacy)
            bounds.append((result['full_mae_b_minus_a_lower'], result['full_mae_b_minus_a_upper']))
        self.assertEqual(bounds, [(-1, 1), (-1, 1)])
        self.assertEqual(expanded[0], {
            'margin': 1, 'win': (0, F(1, 2)), 'tie': (F(1, 2), 1), 'harm': (0, F(1, 2))
        })
        self.assertEqual(expanded[1], {
            'margin': 1, 'win': (0, 0), 'tie': (1, 1), 'harm': (0, 0)
        })

    def test_interior_tie_is_possible_and_exact_endpoints_are_closed(self):
        cases = [
            ((None, None), 0, {'win': (0, 1), 'tie': (0, 1), 'harm': (0, 1)}),
            ((0, 1.5), 1, {'win': (0, 0), 'tie': (0, 1), 'harm': (0, 1)}),
            ((1.5, 1.5), 1, {'win': (0, 0), 'tie': (1, 1), 'harm': (0, 0)}),
            ((3, None), 1, {'win': (1, 1), 'tie': (0, 0), 'harm': (0, 0)}),
        ]
        for interval, margin, expected in cases:
            r = paired_mae_missing_bounds(
                [('x', None, 0, 4)], expected_roster=['x'],
                truth_bounds={'x': interval}, practical_margin=margin
            )['practical_loss_rate_bounds']
            self.assertEqual(r, {'margin': margin, **expected})

    def test_joint_finite_oracle_and_antisymmetry(self):
        rng = random.Random(20261130)
        labels = ('win', 'tie', 'harm')
        for _ in range(400):
            n = rng.randrange(1, 5)
            rows = []
            possible_truths = []
            limits = {}
            margin = rng.randrange(4)
            for k in range(n):
                row_id = str(k)
                a, b = rng.randrange(-3, 4), rng.randrange(-3, 4)
                if rng.randrange(3):
                    lo, hi = sorted((rng.randrange(-3, 4), rng.randrange(-3, 4)))
                    truths = [F(v, 2) for v in range(2 * lo, 2 * hi + 1)]
                    limits[row_id] = lo, hi
                    y = None
                else:
                    y = rng.randrange(-3, 4)
                    truths = [y]
                rows.append((row_id, y, a, b))
                possible_truths.append(truths)
            counts = [[n, 0] for _ in labels]
            for completion in itertools.product(*possible_truths):
                tally = [0, 0, 0]
                for (_, _, a, b), y in zip(rows, completion):
                    contrast = abs(b - y) - abs(a - y)
                    tally[0 if contrast < -margin else 2 if contrast > margin else 1] += 1
                for count, hits in zip(counts, tally):
                    count[0] = min(count[0], hits)
                    count[1] = max(count[1], hits)
            roster = [r[0] for r in rows]
            kwargs = dict(expected_roster=roster[::-1], truth_bounds=limits,
                          practical_margin=margin)
            r = paired_mae_missing_bounds(rows, **kwargs)['practical_loss_rate_bounds']
            swapped = paired_mae_missing_bounds(
                [(i, y, b, a) for i, y, a, b in rows[::-1]], **kwargs
            )['practical_loss_rate_bounds']
            for name, opposite, endpoints in zip(labels, reversed(labels), counts):
                self.assertEqual(r[name], tuple(F(x, n) for x in endpoints))
                self.assertEqual(swapped[opposite], r[name])

    def test_subnormal_margin_and_nonfinite_rejection(self):
        least = float.fromhex('0x0.0000000000001p-1022')
        rows = [('x', None, -least, least)]
        r = paired_mae_missing_bounds(
            rows, expected_roster=['x'], practical_margin=least
        )['practical_loss_rate_bounds']
        self.assertEqual(r['margin'], F.from_float(least))
        self.assertEqual(r['tie'], (0, 1))
        self.assertEqual(r['win'], (0, 1))
        for bad in (True, -least, float('inf'), float('nan'), '0', 2**53 + 1):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                paired_mae_missing_bounds(rows, expected_roster=['x'], practical_margin=bad)
