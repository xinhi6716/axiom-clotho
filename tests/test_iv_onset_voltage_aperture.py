"""Keep the sampled aperture exact; do not infer a crossing into its holes."""
import itertools
import unittest

from tools.iv_onset_voltage_aperture import describe_onset_aperture, retained_branch_indices


class VoltageApertureTests(unittest.TestCase):
    def test_descending_grid_and_disconnected_support(self):
        report = describe_onset_aperture([2, 1, 0, -1, -2], [0, 1, 3, 5])
        self.assertEqual(report, dict(possible_bins=[0, 1, 3, 5], initial_possible=True,
                         none_possible=True, status="AMBIGUOUS",
                         later_brackets_v=[dict(bin=1, bracket_v=[2., 1.]),
                                           dict(bin=3, bracket_v=[0., -1.])]))

    def test_singletons_and_boundary_pairs(self):
        for bins, status, later in (([0], "IDENTIFIED_INITIAL", []),
                                    ([1], "IDENTIFIED_LATER", [{"bin": 1, "bracket_v": [-1., 0.]}]),
                                    ([3], "IDENTIFIED_NONE", []),
                                    ([0, 3], "AMBIGUOUS", [])):
            with self.subTest(bins=bins):
                record = describe_onset_aperture([-1, 0, 1], bins)
                self.assertEqual(record["status"], status)
                self.assertEqual(record["later_brackets_v"], later)
                self.assertEqual(record["initial_possible"], 0 in bins)
                self.assertEqual(record["none_possible"], 3 in bins)
                self.assertIsNot(record["possible_bins"], bins)

    def test_invalid_grid_and_bins(self):
        for grid in ((), [], [0], [1, 0, 2], [0, 0], [-0.0, 0.0], [0, None],
                     [0, True], [0, float("inf")], [0, float("nan")], [0, (1 << 53)+1]):
            with self.subTest(grid=grid), self.assertRaises(ValueError):
                describe_onset_aperture(grid, [0])
        for bins in ((), [], [0, -1], [3], [1, 0], [1, 1], [True], [1.0], [None]):
            with self.subTest(bins=bins), self.assertRaises(ValueError):
                describe_onset_aperture([0, 1], bins)

    def test_all_apertures_preserve_acquisition_adjacency(self):
        for n in range(2, 10):
            for v in (list(range(n)), list(reversed(range(n)))):
                for k in range(1, n + 2):
                    for support in itertools.combinations(range(n + 1), k):
                        result = describe_onset_aperture(v, list(support))
                        self.assertEqual(result["possible_bins"], list(support))
                        self.assertEqual(result["later_brackets_v"],
                                         [dict(bin=i, bracket_v=v[i-1:i+1])
                                          for i in support if 0 < i < n])

    def test_stride_keeps_both_edges_and_no_extra_knots(self):
        self.assertEqual(retained_branch_indices(8, 3), [0, 3, 6, 7])
        self.assertEqual(retained_branch_indices(7, 3), [0, 3, 6])
        self.assertEqual(retained_branch_indices(8, 90), [0, 7])
        for n in range(2, 64):
            for stride in range(1, 80):
                result = retained_branch_indices(n, stride)
                self.assertEqual(result, sorted({0, n - 1} | {k for k in range(n) if k % stride == 0}))
        for n, stride in ((True, 2), (2, True), (1, 1), (2, 0), (2, -1), (3., 1), (4, 2.)):
            with self.subTest(n=n, stride=stride), self.assertRaises(ValueError):
                retained_branch_indices(n, stride)
