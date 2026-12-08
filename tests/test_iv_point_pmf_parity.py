import math
import unittest
from fractions import Fraction
from itertools import product

from tools.iv_point_pmf_parity import align_pmf, point_scores, score_paired


class PointPmfParityTests(unittest.TestCase):
    def test_alignment_preserves_order_and_missing_training_classes(self):
        roster = ("initial", 3, 5, 7, "never")
        dense = align_pmf(roster, [7, 3], [.75, .25])
        self.assertEqual(dense, (0., .25, 0., .75, 0.))
        score = point_scores(roster, 5, dense)
        self.assertTrue(score.raw_zero)
        self.assertAlmostEqual(score.smoothed_nll, -math.log(.05 / 5))
        self.assertEqual(score.raw_rps, (.25 ** 2 + .75 ** 2) / 4)

    def test_fair_scoring_does_not_reward_asymmetric_smoothing(self):
        # A predicts small nonzero mass for the observed class; B has none.
        # Apply pseudo-mass to B only and it appears better than raw A.
        a, b = (.99, .01, 0), (1, 0, 0)
        biased_b = .05 / 3
        self.assertLess(-math.log(biased_b), -math.log(a[1]))
        result = score_paired(range(3), 1, {"A": a, "B": b}, smoothing=.05)
        self.assertLess(result["A"].smoothed_nll, result["B"].smoothed_nll)
        self.assertTrue(result["B"].raw_zero)
        self.assertFalse(result["A"].raw_zero)
        flat = score_paired(range(3), 1, {"A": a, "B": b}, smoothing=1.)
        self.assertEqual(flat["A"].smoothed_nll, flat["B"].smoothed_nll)
        self.assertEqual(flat["A"].raw_rps, result["A"].raw_rps)
        self.assertEqual(flat["B"].raw_rps, result["B"].raw_rps)

    def test_exact_independent_rps_oracle_and_log_formula(self):
        for p, y in product((q for q in product(range(5), repeat=3) if sum(q) == 4), range(3)):
            probs = [Fraction(x, 4) for x in p]
            raw = sum((sum(probs[: k + 1]) - int(y <= k)) ** 2 for k in range(2)) / 2
            expected_mass = Fraction(19, 20) * probs[y] + Fraction(1, 60)
            score = point_scores(range(3), y, probs)
            self.assertEqual(score.raw_rps, raw)
            self.assertAlmostEqual(score.smoothed_nll, -math.log(expected_mass))
            self.assertEqual(score.raw_zero, p[y] == 0)

    def test_validation_and_no_silent_normalization(self):
        cases = [
            ((0, 0), [0], [1]), ((0, 1), [True], [1]),
            ((0, 1), [1, 1], [.5, .5]), ((0, 1), [2], [1]),
            ((0, 1), [0, 1], [.5, .6]), ((0, 1), [0], [float("nan")]),
            ((0, 1), [1, 0], [-.1, 1.1]), ((0, 1), [1], [True]),
            ((0, 1), [1], [1, 0]), ((0, 1), {0, 1}, [.5, .5]),
            ((0, 1), [0, 1], {0: .5, 1: .5}),
            ((0, 1), [1], [10 ** 1000]),
        ]
        for r, c, p in cases:
            with self.subTest(roster=r, classes=c), self.assertRaises(ValueError):
                align_pmf(r, c, p)
        near = (.25, .75 - 5e-13)
        self.assertEqual(align_pmf(range(2), [0, 1], near), near)
        for smoothing in (0, 5e-324, -1., float("inf"), 1.1, True):
            with self.subTest(smoothing=smoothing), self.assertRaises(ValueError):
                point_scores(range(3), 0, (1, 0, 0), smoothing=smoothing)
        with self.assertRaises(ValueError):
            point_scores(range(2), 2, [1, 0])
        with self.assertRaises(ValueError):
            score_paired(range(2), 0, {"only": (1, 0)})
        with self.assertRaises(ValueError):
            score_paired(range(2), 0, {"valid": (1, 0), "absent": None})


if __name__ == "__main__":
    unittest.main()
