from itertools import product
import math
import unittest

from tools.iv_onset_labels import onset_bin


class OnsetBinTests(unittest.TestCase):
    def test_equality_at_first_or_later_and_sign_symmetry(self):
        for sign in (-1, 1):
            self.assertEqual(onset_bin([sign * 2.0, 0.0], 2), 0)
            self.assertEqual(onset_bin([0.0, sign * 2.0, 0.0, sign * 2.0], 2), 1)
            self.assertEqual(onset_bin([0.0, -0.0, sign * math.nextafter(2.0, 0.0)], 2), 3)

    def test_unknown_before_attainment_not_after(self):
        self.assertIsNone(onset_bin([0.0, None, 2.0], 2))
        self.assertIsNone(onset_bin([None, 0.0], 2))
        self.assertIsNone(onset_bin([0.0, None], 2))
        self.assertEqual(onset_bin([0.0, -2.0, None, 2.0], 2), 1)
        self.assertEqual(onset_bin([2.0, None, 0.0], 2), 0)

    def test_validation_precedes_any_early_return(self):
        for bad in (True, math.nan, math.inf, -math.inf, "2", 2**53 + 1, 10**400):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                onset_bin([2.0, None, bad], 2)
        for bad in (True, None, math.nan, math.inf, -1, 0, -0.0, "2", 2**53 + 1, 10**400):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                onset_bin([1.0, 2.0], bad)
        for bad in ([], [0.0], (0.0, 1.0), None, "0, 1"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                onset_bin(bad, 2)

    def test_extreme_finite_magnitude_and_subnormal(self):
        subnormal = math.nextafter(0.0, 1.0)
        xmax = math.nextafter(math.inf, 0.0)
        self.assertEqual(onset_bin([-0.0, subnormal], subnormal), 1)
        self.assertEqual(onset_bin([-xmax, 0.0], xmax), 0)

    def test_unique_over_every_binary_completion(self):
        # Exhaust over short observed branches and every possible assignment
        # of below/at-threshold status to missing knots.
        for n in range(2, 7):
            for current in product((0, -1, None), repeat=n):
                missing = sum(value is None for value in current)
                possible = set()
                for fill in product((0, -1), repeat=missing):
                    values = iter(fill)
                    complete = [next(values) if v is None else v for v in current]
                    possible.add(complete.index(-1) if -1 in complete else n)
                expected = next(iter(possible)) if len(possible) == 1 else None
                self.assertEqual(onset_bin(list(current), 1), expected)


if __name__ == "__main__":
    unittest.main()
