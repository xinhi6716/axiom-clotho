"""Exact checks for prior eligible acquisition persistence baselines."""

import unittest
from itertools import product
from fractions import Fraction

from tools.iv_onset_repeat_persistence import persistence_pmf


class RepeatPersistenceTests(unittest.TestCase):
    def test_fallback_keeps_both_special_states(self):
        marginal = [.125, .125, .5, .25]
        for previous in (0, 3, None):
            self.assertEqual(persistence_pmf(previous, marginal), marginal)
        self.assertEqual(persistence_pmf(1, marginal), [0, 1, 0, 0])
        self.assertEqual(persistence_pmf(2, marginal, fallback_fraction=.5),
                         [.0625, .0625, .75, .125])
        self.assertEqual(persistence_pmf(2, marginal, fallback_fraction=1), marginal)

    def test_reflective_boundary_preserves_normalization_and_mirror(self):
        m = [0, 0, .5, .5, 0, 0]
        left = persistence_pmf(1, m, step_weights=(.5, .5), horizon=2)
        self.assertEqual(left, [0, .375, .5, .125, 0, 0])
        self.assertEqual(left[::-1], persistence_pmf(4, m, step_weights=(.5, .5), horizon=2))
        self.assertEqual(persistence_pmf(1, [.1, .8, .1], step_weights=(0, 1), horizon=4),
                         [0, 1, 0])

    def test_enumerates_independent_exact_walks_with_multibounce_offsets(self):
        marginal = [0, 0, 1, 0, 0]
        # Absolute movements 1 and 7 each have half total mass, split by sign.
        radial = [0, .5, 0, 0, 0, 0, 0, .5]
        for origin in (1, 2, 3):
            for horizon in range(1, 5):
                expected = [Fraction(0)] * 5
                for increments in product((-7, -1, 1, 7), repeat=horizon):
                    location = origin
                    for d in increments:
                        location += d
                        while not 1 <= location <= 3:
                            location = 2 - location if location < 1 else 6 - location
                    expected[location] += Fraction(1, 4 ** horizon)
                self.assertEqual(persistence_pmf(origin, marginal, step_weights=radial,
                                                 horizon=horizon), expected)

    def test_invalid_policy_fails_even_if_history_missing(self):
        for bad in ([], [0, 1], [.6, .7, 0], [True, 0, 0], [.4, float("nan"), .6], None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                persistence_pmf(None, bad)
        m = [.1, .8, .1]
        for prior in (True, "1", 1.0, -1, 3):
            with self.subTest(prior=prior), self.assertRaises(ValueError):
                persistence_pmf(prior, m)
        for options in (dict(horizon=False), dict(horizon=0), dict(step_weights=()),
                        dict(fallback_fraction=float("nan")), dict(step_weights=(-1, 2))):
            with self.subTest(options=options), self.assertRaises(ValueError):
                persistence_pmf(None, m, **options)
