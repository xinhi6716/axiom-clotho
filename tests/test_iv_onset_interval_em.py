"""Small independent controls for grouped event mass rather than imputed bins."""
import math
import unittest

from tools.iv_onset_interval_em import fit_interval_pmf


class IntervalPMFTests(unittest.TestCase):
    def test_singletons_recover_regularized_relative_counts(self):
        ans = fit_interval_pmf([[0], [2], [2]], [1, 2, 4], 3, pseudocount=.3)
        self.assertTrue(ans["converged"])
        for actual, weighted in zip(ans["probabilities"], [1/7, 0, 6/7]):
            self.assertAlmostEqual(actual, (weighted + .1) / 1.3)
        scaled = fit_interval_pmf([[0], [2], [2]], [1e307, 2e307, 4e307],
                                  3, pseudocount=.3)
        self.assertEqual(scaled, ans)

    def test_disjoint_support_allocation_is_uniform_within_equivalence_classes(self):
        ans = fit_interval_pmf([[0, 1], [3, 4]], [1, 3], 5, pseudocount=.2)
        self.assertTrue(ans["converged"])
        expected = [(.25/2+.04)/1.2]*2 + [.04/1.2] + [(.75/2+.04)/1.2]*2
        for a, b in zip(ans["probabilities"], expected):
            self.assertAlmostEqual(a, b)

    def test_unknown_and_full_support_are_uninformative(self):
        self.assertIsNone(fit_interval_pmf([None, [0, 1]], [8, 1], 2))
        self.assertEqual(fit_interval_pmf([[0]], [1], 2),
                         fit_interval_pmf([None, [0, 1], [0]], [1e300, 2e300, 1], 2))
        with self.assertRaises(ValueError):
            fit_interval_pmf([None, [0]], [0, 1], 2)

    def test_objective_and_first_order_control(self):
        groups = [[0, 1], [1, 2], [2], [3]]
        weights = [.3, .15, .4, .15]
        alpha = .2
        def objective(p):
            return (sum(w * math.log(sum(p[j] for j in s))
                        for w, s in zip(weights, groups))
                    + alpha / 4 * sum(map(math.log, p)))
        truncated = fit_interval_pmf(groups, weights, 4, alpha, max_iterations=1)
        self.assertFalse(truncated["converged"])
        ans = fit_interval_pmf(groups, weights, 4, alpha)
        self.assertTrue(ans["converged"])
        p = ans["probabilities"]
        self.assertGreater(objective(p), objective(truncated["probabilities"]))
        for j in range(4):
            derivative = (sum(w/sum(p[k] for k in s) for w, s in zip(weights, groups) if j in s)
                          + alpha / 4 / p[j])
            self.assertAlmostEqual(derivative, 1 + alpha, places=7)

    def test_malformed_inputs(self):
        for support in [[], [1, 0], [0, 0], [False], [3], [1.0], "12"]:
            with self.subTest(support=support), self.assertRaises(ValueError):
                fit_interval_pmf([support], [1], 3)
        for option in [dict(pseudocount=0), dict(tolerance=float("nan")),
                       dict(max_iterations=True), dict(pseudocount=1e-20)]:
            with self.subTest(option=option), self.assertRaises(ValueError):
                fit_interval_pmf([[0]], [1], 3, **option)


if __name__ == "__main__":
    unittest.main()
