"""Independent exact quadrature and ranking checks on a frozen clock roster."""
from decimal import Decimal
from fractions import Fraction
from itertools import product
import unittest

from groupbench.interval_evaluation import paired_linear_trajectory_mse as score


class PairedTrajectoryTests(unittest.TestCase):
    def test_point_and_time_weighted_ranks_can_reverse_on_same_roster(self):
        roster = [('trace', 'chip', (0, 1, 10))]
        rows = [('trace', (0, 1, 10), (0, 0, 0), (3, 0, 0), (0, 1, 1))]
        out = score(rows, expected_roster=roster)
        self.assertGreater(Fraction(sum(v*v for v in rows[0][3]), 3), Fraction(2, 3))
        self.assertEqual(out['elapsed_weighted'], {
            'a_mse': Fraction(3,10), 'b_mse': Fraction(14,15), 'mse_b_minus_a': Fraction(19,30)})
        self.assertEqual(out['equal_group'], out['elapsed_weighted'])

    def test_inserting_an_exact_linear_sample_does_not_change_elapsed_loss(self):
        a = score([('r', (0, 3), (0, 0), (-3, 3), (0, 0))],
                  expected_roster=[('r', 'g', (0, 3))])
        b = score([('r', (0, 1, 3), (0, 0, 0), (-3, -1, 3), (0, 0, 0))],
                  expected_roster=[('r', 'g', (0, 1, 3))])
        self.assertEqual(a['elapsed_weighted'], b['elapsed_weighted'])
        self.assertEqual(a['elapsed_weighted']['a_mse'], 3)

    def test_exact_simpson_oracle_over_all_small_endpoint_residuals(self):
        for a0, a1, b0, b1 in product(range(-2, 3), repeat=4):
            result = score([('r', (0, 3), (0, 0), (a0, a1), (b0, b1))],
                           expected_roster=[('r', 'g', (0, 3))])['elapsed_weighted']
            def oracle(x, y):
                return (x*x + 4*Fraction(x+y, 2)**2 + y*y) / 6
            self.assertEqual(result['mse_b_minus_a'], oracle(b0,b1)-oracle(a0,a1))

    def test_unequal_duration_and_group_weighting_are_separate(self):
        roster = [('a', 'g0', (0, 1)), ('b', 'g0', (0, 3)), ('c', 'g1', (0, 1))]
        rows = [('a', (0, 1), (0, 0), (0, 0), (2, 2)),
                ('b', (0, 3), (0, 0), (0, 0), (0, 0)),
                ('c', (0, 1), (0, 0), (0, 0), (3, 3))]
        report = score(rows[::-1], expected_roster=roster)
        self.assertEqual(report['elapsed_weighted']['mse_b_minus_a'], Fraction(13,5))
        self.assertEqual(report['equal_group']['mse_b_minus_a'], 5)
        self.assertEqual(report['total_elapsed'], 5)

    def test_missing_off_clock_duplicate_and_malformed_rows_reject(self):
        t = (0, Decimal('.1'))
        row = ('r', t, (0, 0), (1, 1), (0, 0))
        roster = [('r', 'g', t)]
        valid = score([row], expected_roster=roster)
        self.assertEqual(valid['total_elapsed'], Fraction(1,10))
        for rows, expected in (
            ([row], [*roster, ('x', 'g', t)]), ([row, row], roster),
            ([row], roster*2), ([row], [('r', 'g', (0, .1))]),
            ([row], [('r', 'g', (0, 0))]), ([row], [('r', 'g', (1, 0))]),
            ([row[:3]+((1,), (0,0))], roster), ([row[:3]+((False,1), (0,0))], roster),
            ([row[:3]+((None,1), (0,0))], roster),
            ([row[:1]+((0, True),)+row[2:]], roster)):
            with self.assertRaises(ValueError):
                score(rows, expected_roster=expected)
