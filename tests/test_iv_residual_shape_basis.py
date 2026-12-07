import math
import sys
import unittest

from tools.iv_residual_shape_basis import shape_basis


class ResidualShapeBasisTest(unittest.TestCase):
    def test_signed_branches_are_local_and_order_is_preserved(self):
        grid = [("down", -1), ("up", 1), ("down", -2),
                ("up", 2), ("down", -3), ("up", 3)]
        self.assertEqual(shape_basis(grid, 2), [
            [1, 1, 1, 0, 0, 0], [0, 0, 0, 1, -1, 1],
            [1, 0, -.5, 0, 0, 0], [0, 0, 0, 1, 0, -.5],
            [1, -1, 1, 0, 0, 0], [0, 0, 0, 1, 1, 1],
        ])

    def test_positive_affine_coordinate_invariance_and_reflection_parity(self):
        volts = [0, -2, 1, 2, -1]
        source = shape_basis([("down", v) for v in volts], 3)
        translated = shape_basis([("down", 5 * v + 3) for v in volts], 3)
        reflected = shape_basis([("down", -5 * v + 3) for v in volts], 3)
        self.assertEqual(source, translated)
        self.assertEqual(reflected, [[p * (-1)**i for i, p in enumerate(row)] for row in source])

    def test_gaussian_quadrature_matches_continuous_legendre_orthogonality(self):
        large = math.sqrt((3 + 2 * math.sqrt(6/5)) / 7)
        small = math.sqrt((3 - 2 * math.sqrt(6/5)) / 7)
        nodes = [-1, -large, -small, small, large, 1]
        outer = (18 - math.sqrt(30)) / 36
        inner = (18 + math.sqrt(30)) / 36
        weights = [0, outer, inner, inner, outer, 0]
        basis = shape_basis([("read", v) for v in nodes], 3)
        for i in range(4):
            for j in range(4):
                with self.subTest(i=i, j=j):
                    observed = math.fsum(w * row[i] * row[j] for w, row in zip(weights, basis))
                    self.assertAlmostEqual(observed, 2 / (2*i + 1) if i == j else 0, places=14)

    def test_finite_extreme_voltages_do_not_overflow_coordinate(self):
        limit = sys.float_info.max
        axis = [("a", -limit), ("a", -limit/2), ("a", 0), ("a", limit/2), ("a", limit)]
        self.assertEqual([r[1] for r in shape_basis(axis, 3)], [-1, -.5, 0, .5, 1])

    def test_inadequate_or_malformed_grids_are_rejected(self):
        tiny = math.nextafter(0.0, 1.0)
        for grid in ([], [("a", 1), ("a", True)], [("a", 1), ("a", 1)],
                     [("unknown", -1), ("unknown", 1)], [("a", 1), ("a", float("inf"))],
                     [("a", 0), ("a", tiny), ("a", 2*tiny), ("a", 1)],
                     [("a", 0), ("a", 2**53+1), ("a", 1)], [("a", 0), ("a", 2)],
                     [("a", -1), ("a", 0), ("a", 1), ("lone", 0)]):
            with self.subTest(grid=grid):
                with self.assertRaises(ValueError):
                    shape_basis(grid, 2)
        for degree in (True, 0, 4, 2.0, "2"):
            with self.subTest(degree=degree):
                with self.assertRaises(ValueError):
                    shape_basis([("a", -1), ("a", 0), ("a", 1)], degree)


if __name__ == "__main__":
    unittest.main()
