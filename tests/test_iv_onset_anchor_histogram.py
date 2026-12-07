"""Group weighting, coherent thresholds, and detached anchor interpolation."""
import math
import unittest

from tools.iv_onset_anchor_histogram import (
    fit_anchor_histograms,
    query_anchor_histograms,
    validate_anchor_histograms,
)


def row(d, g, x, tags):
    return dict(device_id=d, group_id=g, feature=x, labels=tags)


class OnsetAnchorHistograms(unittest.TestCase):
    def test_base_group_balance_not_device_prevalence(self):
        data = [row("a0", "a", 0, [0, 1]), row("a1", "a", 0, [0, 1]),
                row("a2", "a", 0, [0, 1]), row("b0", "b", 0, [2, 3])]
        m = fit_anchor_histograms(data, [0], 1, 4)
        self.assertEqual(set(m), {"anchors", "bandwidth", "n_bins", "histograms"})
        self.assertEqual(query_anchor_histograms(m, 0),
                         [[.5, 0, .5, 0], [0, .5, 0, .5]])
        self.assertEqual(fit_anchor_histograms(data[::-1], [0], 1, 4), m)

    def test_kernel_separation_and_convex_mixing(self):
        data = [row("a0", "a", -1, [0, 1]), row("b0", "b", 1, [2, 3])]
        m = fit_anchor_histograms(data, [-1, 1], 1, 4)
        lo, mid, hi = [query_anchor_histograms(m, x) for x in [-1, 0, 1]]
        self.assertAlmostEqual(lo[0][0], 1/(1+math.exp(-2)))
        for got, expected in zip(sum(mid, []), [.5, 0, .5, 0, 0, .5, 0, .5]):
            self.assertAlmostEqual(got, expected)
        self.assertLess(hi[0][0], lo[0][0])
        self.assertEqual(query_anchor_histograms(m, -100), lo)
        self.assertEqual(query_anchor_histograms(m, 100), hi)
        for x in range(-9, 10):
            p, q = query_anchor_histograms(m, x/10)
            for k in range(1, 5):
                self.assertLessEqual(math.fsum(q[:k]), math.fsum(p[:k]) + 1e-15)

    def test_extreme_distance_symmetry_and_tie_break(self):
        data = [row("a0", "a", -1e308, [0]), row("b0", "b", 1e308, [2])]
        m = fit_anchor_histograms(data, [-1e308, 0, 1e308], 5e-324, 3)
        self.assertEqual(query_anchor_histograms(m, 0), [[.5, 0, .5]])
        self.assertEqual(query_anchor_histograms(m, 1e308), [[0, 0, 1]])
        m = fit_anchor_histograms(data, [-1e308, 1e308], 5e-324, 3)
        self.assertEqual(query_anchor_histograms(m, 0), [[.5, 0, .5]])

    def test_missing_group_prevents_release(self):
        a = row("a0", "a", 0, [0, 1])
        null = row("b0", "b", 1, [1, None])
        self.assertIsNone(fit_anchor_histograms([a, null], [0, 1], 1, 4))
        self.assertIsNone(fit_anchor_histograms([a], [0, 1], 1, 4))
        rel = row("b1", "b", 1, [1, 2])
        self.assertEqual(fit_anchor_histograms([a, rel, null], [0, 1], 1, 4),
                         fit_anchor_histograms([a, rel], [0, 1], 1, 4))

    def test_invalid_or_incoherent_input(self):
        a = row("a0", "a", 0, [0, 2])
        for r in [a, row("b0", "b", 1, [2, 1]), row("b0", "b", 1, [True, None]),
                  row("b0", "b", 1, [2, None, 1]), row("b0", "b", float("nan"), [0, 1])]:
            with self.subTest(r=r), self.assertRaises(ValueError):
                fit_anchor_histograms([a, r], [0], 1, 4)
        with self.assertRaises(ValueError):
            fit_anchor_histograms([a], [0, 0], 1, 4)
        with self.assertRaises(ValueError):
            validate_anchor_histograms(dict(anchors=[0], bandwidth=1, n_bins=3,
                                            histograms=[[[0, 0, 1], [1, 0, 0]]]))
        with self.assertRaises(ValueError):
            validate_anchor_histograms(dict(anchors=[0], bandwidth=1, n_bins=3,
                                            histograms=[[[0, 0, .9]]]))

    def test_group_weights_only_before_kernel(self):
        data = [row("a0", "a", 0, [0]), row("a1", "a", 2, [1]), row("b0", "b", 1, [2])]
        m = fit_anchor_histograms(data, [0], 1, 3)
        got = query_anchor_histograms(m, 0)[0]
        nums = [.5, .5 * math.exp(-2), math.exp(-.5)]
        for p, e in zip(got, nums, strict=True):
            self.assertAlmostEqual(p, e / math.fsum(nums), places=15)


if __name__ == "__main__":
    unittest.main()
