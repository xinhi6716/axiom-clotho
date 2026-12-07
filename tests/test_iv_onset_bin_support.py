from itertools import combinations_with_replacement, product
import unittest

from tools.iv_onset_bin_support import onset_bin_support
from tools.iv_onset_labels import onset_bin


class OnsetBinSupport(unittest.TestCase):
    def test_unknown_and_noncontiguous_support(self):
        self.assertEqual(onset_bin_support([None, [-.2, .2], [1, 3], None], 1), [0, 2])
        self.assertEqual(onset_bin_support([[0, 0], None, [-.2, .2]], 1), [1, 3])
        self.assertEqual(onset_bin_support([None, None], 1), [0, 1, 2])

    def test_closed_signed_boundaries(self):
        self.assertEqual(onset_bin_support([[-1, 1], [1, 1]], 1), [0, 1])
        self.assertEqual(onset_bin_support([[-2, -1], [0, 0]], 1), [0])
        self.assertEqual(onset_bin_support([[0, 0], [-1, -.5]], 1), [1, 2])

    def test_cartesian_completions_and_singleton_parity(self):
        # Critical points include zero and both attained boundaries.
        domain = (-1.5, -1, 0, 1, 1.5)
        choices = [None, *map(list, combinations_with_replacement(domain, 2))]
        for boxes in product(choices, repeat=3):
            completions = [
                domain if box is None else tuple(x for x in domain if box[0] <= x <= box[1])
                for box in boxes
            ]
            oracle = sorted({onset_bin(list(values), 1) for values in product(*completions)})
            self.assertEqual(onset_bin_support(list(boxes), 1), oracle)
        for values in product(domain, repeat=3):
            self.assertEqual(onset_bin_support([[v, v] for v in values], 1),
                             [onset_bin(list(values), 1)])

    def test_reject_bad_values_even_after_a_known_attainment(self):
        for box in ([2, 1], [-1, None], [False, 1], [-1, float("inf")],
                    (-1, 1), [0], [0, 1, 2], [0, 2**53 + 1]):
            with self.subTest(box=box), self.assertRaises(ValueError):
                onset_bin_support([[1, 1], box], 1)
        for q in (0, -1, True, float("nan"), 2**53 + 1):
            with self.subTest(threshold=q), self.assertRaises(ValueError):
                onset_bin_support([None, None], q)
        for boxes in ([], [None], (None, None)):
            with self.subTest(enclosures=boxes), self.assertRaises(ValueError):
                onset_bin_support(boxes, 1)
