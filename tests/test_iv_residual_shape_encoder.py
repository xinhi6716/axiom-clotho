import math
import unittest

from tools.iv_residual_shape_encoder import encode_residuals


class ShapeEncoderTests(unittest.TestCase):
    def test_unweighted_per_knot_loss_shrinks_every_coefficient(self):
        basis = [[1.0, -1.0], [1.0, 1.0]]
        self.assertEqual(len(encode_residuals(basis, [1.0, 3.0], 2.0)), 2)
        for actual, expected in zip(encode_residuals(basis, [1.0, 3.0], 2.0), [1.0, 0.5]):
            self.assertAlmostEqual(actual, expected, places=14)

    def test_reconstructs_signed_branch_coefficients_at_tiny_penalty(self):
        basis = [[1, -1, 0, 0], [1, 0, 0, 0], [1, 1, 0, 0],
                 [0, 0, 1, -1], [0, 0, 1, 1]]
        estimated = encode_residuals(basis, [7, 5, 3, -11, 3], 1e-12)
        for actual, expected in zip(estimated, [5, -2, -4, 7]):
            self.assertAlmostEqual(actual, expected, places=11)

    def test_partial_or_absent_is_not_imputed_but_zero_is_observed(self):
        basis = [[1, -1], [1, 1]]
        self.assertIsNone(encode_residuals(basis, [0, None], 0.1))
        self.assertIsNone(encode_residuals(basis, [None, None], 0.1))
        self.assertEqual(encode_residuals(basis, [0, 0], 0.1), [0.0, 0.0])
        with self.assertRaises(ValueError):
            encode_residuals(basis, [None, math.nan], 0.1)

    def test_rejects_malformed_rank_or_nonfinite_contract(self):
        bad = [([], [], 1), ([[1, 0]], [1], 1), ([[1], [1, 0]], [1, 1], 1),
               ([[1, 1], [2, 2]], [None, 1], 1), ([[1, 1], [2, 2]], [1, 1], 1),
               ([[math.inf]], [1], 1), ([[1]], [True], 1),
               ([[1]], [2**53+1], 1), ([[1]], [1], 10**400),
               ([[1]], [1, 2], 1), ([[1]], [1], 0), ([[1]], [1], -1),
               ([[1]], [1], math.nan), ([[1]], [1], True)]
        for basis, y, penalty in bad:
            with self.subTest(basis=basis, y=y, penalty=penalty):
                with self.assertRaises(ValueError):
                    encode_residuals(basis, y, penalty)
