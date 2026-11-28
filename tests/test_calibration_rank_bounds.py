"""Enumerate unknown score completions independently of the rank implementation."""
from decimal import Decimal
from fractions import Fraction
from itertools import permutations, product
import unittest

from groupbench.interval_evaluation import calibration_rank_bounds


class CalibrationRankBoundsTests(unittest.TestCase):
    def test_capture_failure_remains_in_attempted_denominator(self):
        observed = [(f'row{i}', 0, 0) for i in range(19)]
        missing = [(f'row{i}', 0, 2) for i in range(19, 38)]
        ids = [r[0] for r in observed + missing]
        result = calibration_rank_bounds(observed + missing, expected_row_ids=ids, alpha=Decimal('.05'))
        self.assertEqual((result['rank'], result['n_attempted'], result['n_exact']), (38, 38, 19))
        self.assertEqual(result['score_bounds'], (0, 2))
        self.assertEqual(calibration_rank_bounds(observed, expected_row_ids=ids[:19],
                                                 alpha=Decimal('.05'))['score_bounds'], (0, 0))
        with self.assertRaisesRegex(ValueError, 'roster exactly'):
            calibration_rank_bounds(observed, expected_row_ids=ids, alpha=Decimal('.05'))

    def test_independent_completion_oracle_including_row_order(self):
        ids = ['a', 'b', 'c']
        intervals = ((0, 0), (0, 1), (0, 2), (1, 2), (2, 2))
        for scores in product(intervals, repeat=3):
            completions = list(product(*(range(lo, hi + 1) for lo, hi in scores)))
            for rank, alpha in ((1, .75), (2, .5), (3, .25)):
                oracle = [sorted(v)[rank - 1] for v in completions]
                rows = [(key, *ends) for key, ends in zip(ids, scores)]
                for order in (rows, rows[::-1]):
                    actual = calibration_rank_bounds(order, expected_row_ids=ids, alpha=alpha)
                    self.assertEqual(actual['score_bounds'], (min(oracle), max(oracle)))
        for roster in permutations(ids):
            self.assertEqual(calibration_rank_bounds([('a', 0, 9), ('b', 2, 3), ('c', 4, 4)],
                                                    expected_row_ids=roster, alpha=.5)['score_bounds'], (2, 4))

    def test_unbounded_scores_vs_beyond_sample_rank(self):
        rows = [('a', 1, 3), ('b', 0, None), ('c', 2, 2)]
        ids = ['a', 'b', 'c']
        finite = calibration_rank_bounds(rows, expected_row_ids=ids, alpha=.5)
        unbounded = calibration_rank_bounds(rows, expected_row_ids=ids, alpha=.25)
        beyond = calibration_rank_bounds(rows, expected_row_ids=ids, alpha=.125)
        self.assertEqual(finite['score_bounds'], (1, 3))
        self.assertEqual(unbounded['score_bounds'], (2, None))
        self.assertTrue(unbounded['rank_within_attempts'])
        self.assertEqual(beyond['score_bounds'], (None, None))
        self.assertFalse(beyond['rank_within_attempts'])

    def test_exact_declared_decimal_rank_and_negative_scores(self):
        rows = [('a', Decimal('-.3'), Decimal('-.1')), ('b', .5, .5)]
        result = calibration_rank_bounds(rows, expected_row_ids=['b', 'a'], alpha=Decimal('0.6666666666666666666666666667'))
        self.assertEqual(result['score_bounds'], (Fraction(-3, 10), Fraction(-1, 10)))
        self.assertEqual(calibration_rank_bounds(rows, expected_row_ids=['b', 'a'], alpha=Decimal('0.6666666666666666666666666666'))['rank'], 2)

    def test_malformed_keys_scores_and_alpha_are_not_dropped(self):
        row = ('a', 0, 1)
        for alpha in (0, 1, True, None, float('nan')):
            with self.assertRaises(ValueError):
                calibration_rank_bounds([row], expected_row_ids=['a'], alpha=alpha)
        for rows, ids in (([row, row], ['a']), ([row], ['a', 'a']), ([row], ['b']),
                          ([('a', 2, 1)], ['a']), ([('a', None, None)], ['a']),
                          ([('a', 0, float('inf'))], ['a']), ([('a', 0, True)], ['a']),
                          ([row], ['a\ud800']), ([row], [])):
            with self.assertRaises(ValueError):
                calibration_rank_bounds(rows, expected_row_ids=ids, alpha=.5)
