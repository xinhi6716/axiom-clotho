import json
import math
import unittest

from tools.iv_repeat_endpoint_transition import fit_transition, predict_transition


class RepeatEndpointTransitionTest(unittest.TestCase):
    def test_predicts_signed_displacement_from_detached_history(self):
        rows = [(3, 5)] * 12 + [(5, 3)] * 3 + [(None, 4)]
        model = json.loads(json.dumps(fit_transition(iter(rows), n_bins=9, alpha=.01, bandwidth=.45)))
        del rows
        self.assertGreater(predict_transition(model, 4)[6], .79)
        self.assertGreater(predict_transition(model, 5)[3], .99)
        self.assertEqual(set(model), {"schema", "boundary", "n_bins", "marginal", "by_previous_bin"})
        self.assertEqual(model, fit_transition([(None, 4)] + [(5, 3)] * 3 + [(3, 5)] * 12,
                                               n_bins=9, alpha=.01, bandwidth=.45))

    def test_special_outcomes_are_not_voltage_positions(self):
        model = fit_transition([(None, 4), (0, 4), (7, 4), (4, 0), (4, 7), (4, 5)],
                               n_bins=8, alpha=.3, bandwidth=1)
        for previous in (None, 0, 7):
            self.assertEqual(predict_transition(model, previous), model["marginal"])
        # The shifted landing changes, but neither of the two special bins is shifted.
        p = predict_transition(model, 5)
        self.assertAlmostEqual(p[0], p[7])
        self.assertGreater(p[6], p[5])

    def test_drop_displacements_beyond_grid_without_clipping_or_creating_none(self):
        model = fit_transition([(3, 5)] * 20 + [(3, 2)] * 10 + [(3, 7)] * 3,
                               n_bins=8, alpha=.0001, bandwidth=2)
        p = predict_transition(model, 6)
        self.assertEqual(p[6], 0.)
        self.assertGreater(p[5], .90)
        self.assertLess(p[7], .10)

    def test_without_valid_shift_retains_marginal_interior_and_special_masses(self):
        model = fit_transition([(2, 5)] * 9 + [(2, 0)],
                               n_bins=8, alpha=.1, bandwidth=2)
        p = predict_transition(model, 6)
        self.assertEqual(p[7], 0.)
        self.assertAlmostEqual(p[5], .9)
        self.assertAlmostEqual(p[0], .1)

    def test_competing_prior_and_kernel_at_subnormal_scale(self):
        model = fit_transition([(1, 2), (1, 2), (1, 0)], n_bins=6,
                               alpha=5e-324, bandwidth=.02594)
        self.assertAlmostEqual(math.fsum(predict_transition(model, 2)), 1.)

    def test_probability_conservation_and_validation(self):
        for bandwidth in (5e-324, .5, 1e300):
            model = fit_transition([(0, 2), (2, 4), (3, 5), (4, 0), (4, 6)],
                                   n_bins=7, bandwidth=bandwidth)
            for previous in (*range(7), None):
                p = predict_transition(model, previous)
                self.assertAlmostEqual(math.fsum(p), 1.)
                self.assertTrue(all(0 <= x <= 1 for x in p))
        for previous in (False, -1, 7, 1.0):
            with self.assertRaises(ValueError):
                predict_transition(model, previous)
        with self.assertRaises(ValueError):
            fit_transition([])
        for alpha in (math.inf, math.nan, -1, 0, False, "1"):
            with self.assertRaises(ValueError):
                fit_transition([(1, 1)], alpha=alpha)
        for previous, current in ((True, 2), (None, 22), (None, None)):
            with self.assertRaises(ValueError):
                fit_transition([(previous, current)])
        model["by_previous_bin"][1][1] = math.nan
        with self.assertRaises(ValueError):
            predict_transition(model, 1)


if __name__ == "__main__":
    unittest.main()
