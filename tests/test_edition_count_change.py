import unittest
from itertools import combinations_with_replacement, product

from groupbench.elapsed_lag_support import EditionReleaseWindow, bound_edition_count_change


class TestEditionCountChange(unittest.TestCase):
    def test_marginals_allow_more_editions_than_a_shared_timeline(self):
        history = (EditionReleaseWindow("a", 0, 5), EditionReleaseWindow("b", 0, 5))
        result = bound_edition_count_change(iter(history), 2, 3)
        self.assertEqual(result.earlier_count_bounds, (0, 2))
        self.assertEqual(result.later_count_bounds, (0, 2))
        self.assertEqual(result.new_editions_bounds, (0, 1))

    def test_boundary_equal_cutoff_empty_and_forced_gain(self):
        history = (EditionReleaseWindow("a", -1, -1), EditionReleaseWindow("b", 0, 0),
                   EditionReleaseWindow("c", 2, 2))
        self.assertEqual(bound_edition_count_change(history, 0, 2).new_editions_bounds, (1, 1))
        self.assertEqual(bound_edition_count_change(history, 2, 2).new_editions_bounds, (0, 0))
        self.assertEqual(bound_edition_count_change((), -20, 20).new_editions_bounds, (0, 0))

    def test_invalid_history_and_clock(self):
        for a, b in ((1, 0), (True, 2), (0, 2.0)):
            with self.subTest(a=a, b=b), self.assertRaises(ValueError):
                bound_edition_count_change([], a, b)
        for rows in (
            [EditionReleaseWindow("a", 0, 0), EditionReleaseWindow("b", 0, 0)],
            [EditionReleaseWindow("a", 0, 1), EditionReleaseWindow("a", 1, 2)],
            [EditionReleaseWindow("a", 1, 0)],
        ):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                bound_edition_count_change(rows, 0, 2)

    def test_exhaustive_ordered_window_histories(self):
        options = tuple(combinations_with_replacement(range(-1, 3), 2))
        cuts = tuple(combinations_with_replacement(range(-2, 4), 2))
        for n in range(4):
            for windows in product(options, repeat=n):
                history = [EditionReleaseWindow(str(i), a, b)
                           for i, (a, b) in enumerate(windows)]
                timelines = [
                    ts for ts in product(*(range(a, b + 1) for a, b in windows))
                    if all(x < y for x, y in zip(ts, ts[1:]))
                ]
                if not timelines:
                    with self.assertRaises(ValueError):
                        bound_edition_count_change(history, 0, 2)
                    continue
                for a, b in cuts:
                    pairs = [(sum(t < a for t in ts), sum(t < b for t in ts))
                             for ts in timelines]
                    early, late = zip(*pairs)
                    differences = {q - p for p, q in pairs}
                    out = bound_edition_count_change(history, a, b)
                    expected = ((min(early), max(early)), (min(late), max(late)),
                                (min(differences), max(differences)))
                    self.assertEqual((out.earlier_count_bounds, out.later_count_bounds,
                                      out.new_editions_bounds), expected, (windows, a, b))
                    self.assertEqual(differences, set(range(expected[2][0], expected[2][1] + 1)))
