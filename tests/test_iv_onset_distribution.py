"""Independent controls for discrete sampled onset state/landmark decoding."""

from itertools import combinations
import math
import unittest

from tools.iv_onset_distribution import INITIAL, LATER, NONE, summarize_onset


class OnsetDistributionTests(unittest.TestCase):
    def test_diffuse_later_state_does_not_lose_to_largest_single_bin(self):
        r = summarize_onset([0.25, 0.13, 0.12, 0.24, 0.26], [0.2, 0.4, 0.8, 1.2])
        self.assertEqual((r["state"], r["bin"], r["bracket_v"]), (LATER, 2, [0.4, 0.8]))
        self.assertAlmostEqual(r["state_probabilities"][LATER], 0.49)

    def test_scan_order_and_first_conditional_median(self):
        r = summarize_onset([0, 0.5, 0.5, 0], [-0.1, -0.3, -0.7])
        self.assertEqual((r["state"], r["bin"], r["bracket_v"]), (LATER, 1, [-0.1, -0.3]))
        r = summarize_onset([0, 0, 1, 0], [1.0, 0.0, -1.0])
        self.assertEqual((r["bin"], r["bracket_v"]), (2, [0.0, -1.0]))

    def test_boundary_cases_and_ties_never_emit_brackets(self):
        for p, state, i in [
            ([1, 0, 0], INITIAL, 0), ([0, 0, 1], NONE, 2), ([0, 0.5, 0.5], NONE, 2),
            ([0.5, 0.5, 0], INITIAL, 0), ([0.5, 0, 0.5], NONE, 2),
        ]:
            with self.subTest(p=p):
                r = summarize_onset(p, [1, 2])
                self.assertEqual((r["state"], r["bin"], r["bracket_v"]), (state, i, None))

    def test_malformed_or_outside_fixed_support_is_rejected(self):
        for p, grid in [
            ([0, 1], [1, 2]), ([0, 0, 0, 1], [1, 2]), ([0, 1, 0], [1, 1]),
            ([0, 1, 0, 0], [1, 3, 2]), ([0, 1, 0], [1, True]), ([0, 1, 0], [0, math.inf]),
            ([0, True, 0], [1, 2]), ([0, -1e-15, 1], [1, 2]), ([0, 1 + 1e-15, 0], [1, 2]),
            ([0.1, 0.8, math.nan], [1, 2]), ([0.1, 0.1, 0.1], [1, 2]),
            ([0.25, 0.25, 0.50000000001], [1, 2]), ((0, 1, 0), [1, 2]),
        ]:
            with self.subTest(p=p, grid=grid):
                with self.assertRaises(ValueError):
                    summarize_onset(p, grid)
        r = summarize_onset([0.25, 0.25, 0.5000000000001], [1, 2])
        self.assertAlmostEqual(math.fsum(r["probabilities"]), 1)

    def test_exhaustive_exact_dyadic_state_and_first_median(self):
        # All five-bin histograms from 16 spells. Compare to an independent
        # check that literally expands the conditional repeated event bins.
        for stops in combinations(range(20), 4):
            edges = (-1, *stops, 20)
            counts = [b - a - 1 for a, b in zip(edges, edges[1:])]
            event = [i for i in (1, 2, 3) for _ in range(counts[i])]
            best = max(counts[0], counts[4], len(event))
            if counts[4] == best:
                state, i = NONE, 4
            elif counts[0] == best:
                state, i = INITIAL, 0
            else:
                state, i = LATER, event[(len(event) - 1) // 2]
            r = summarize_onset([k / 16 for k in counts], [1, 2, 3, 4])
            self.assertEqual((r["state"], r["bin"]), (state, i))
