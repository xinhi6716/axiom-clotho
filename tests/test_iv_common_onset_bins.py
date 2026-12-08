"""Check half-open common-voltage geometry and frozen aperture consistency."""
import copy
import itertools
import unittest

from tools.iv_common_onset_bins import common_onset_support, validate_common_edges
from tools.iv_onset_voltage_aperture import describe_onset_aperture


class CommonOnsetBinsTests(unittest.TestCase):
    def test_exact_boundary_does_not_admit_adjacent_cell(self):
        edges = [0, .0625, .125, .25]
        for acquired, expected in [
            ([0, .0625], [1]), ([.0625, .125], [2]), ([.125, .25], [3]),
            ([.03125, .125], [1, 2]), ([.03125, .25], [1, 2, 3]),
            ([.124, .126], [2, 3]),
        ]:
            with self.subTest(acquired=acquired):
                self.assertEqual(common_onset_support(
                    edges, describe_onset_aperture(acquired, [1])), expected)

    def test_boundary_states_and_noncontiguous_support(self):
        grid = [0, .125, .25, .5, .75]
        self.assertEqual(common_onset_support(grid, describe_onset_aperture(
            grid, [0, 1, 3, 5])), [0, 1, 3, 5])
        self.assertEqual(common_onset_support(grid, describe_onset_aperture(
            grid, [2, 3])), [2, 3])
        for raw, expected in [([0], [0]), ([5], [5])]:
            self.assertEqual(common_onset_support(
                grid, describe_onset_aperture(grid, raw)), expected)

    def test_malformed_or_outside_never_becomes_boundary_evidence(self):
        edges = [0, .25, .5, 1]
        for raw in ([.5, .125], [0.25, 1.01], [-.001, .125]):
            with self.assertRaises(ValueError):
                common_onset_support(edges, describe_onset_aperture(raw, [1]))
        original = describe_onset_aperture([0, .25, .5, .75], [0, 1, 2, 4])
        for key, value in [
            ("possible_bins", [0, 1, 1, 4]), ("initial_possible", 1),
            ("none_possible", False), ("status", "IDENTIFIED_LATER"),
            ("later_brackets_v", original["later_brackets_v"][:-1]),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                common_onset_support(edges, dict(original, **{key: value}))
        for value in ([.3, .5], [.25, .25], [float("nan"), .5], [False, .5]):
            poisoned = copy.deepcopy(original)
            poisoned["later_brackets_v"][1]["bracket_v"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                common_onset_support(edges, poisoned)
        for e in ([0], [0, 0], [.5, 0], [-1, 2], [0, float("inf")], [0, True]):
            with self.subTest(edges=e), self.assertRaises(ValueError):
                validate_common_edges(e)

    def test_exhaustive_small_interval_overlap_against_direct_oracle(self):
        xs = [i / 16 for i in range(8)]
        for n in range(2, 6):
            for indexes in itertools.combinations(range(8), n):
                e = [xs[i] for i in indexes]
                witnesses = [v for v in xs if e[0] <= v <= e[-1]]
                for a, b in itertools.combinations(witnesses, 2):
                    want = [j for j in range(1, len(e))
                            if max(a, e[j-1]) < min(b, e[j])]
                    self.assertEqual(common_onset_support(e, describe_onset_aperture(
                        [a, b], [1])), want)


if __name__ == "__main__":
    unittest.main()
