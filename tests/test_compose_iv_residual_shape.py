import math
import sys
import unittest

from tools.compose_iv_residual_shape import apply_shape_correction


class ComposeResidualShapeTests(unittest.TestCase):
    def test_noop_keeps_signed_zero_absence_and_original_amperage(self):
        original = [-0.0, None, -2, 1e-321]
        basis = [[1.0, 1.0]] * 4
        for weights, cap in [(None, 1), ([2, 3], 0), ([2, -2], 1)]:
            got = apply_shape_correction(original, basis, weights, 1e-6, cap)
            self.assertEqual(got, original)
            self.assertEqual(math.copysign(1, got[0]), -1)
            self.assertIs(type(got[2]), int)
            self.assertIsNot(got, original)

    def test_clipping_is_on_realized_shift_and_sign_need_not_be_preserved(self):
        base = [math.sinh(-0.25), math.sinh(0.25), None, 0.0]
        out = apply_shape_correction(base, [[1], [-1], [1], [0.25]], [2], 1, 0.5)
        self.assertGreater(out[0], 0)
        self.assertLess(out[1], 0)
        self.assertIsNone(out[2])
        for i in (0, 1, 3):
            delta = math.asinh(out[i]) - math.asinh(base[i])
            self.assertLessEqual(abs(delta), 0.5)
            self.assertAlmostEqual(delta, -0.5 if i == 1 else 0.5, places=13)

    def test_numeric_overflow_rolls_back_amperage_not_zero(self):
        mx = sys.float_info.max
        out = apply_shape_correction([mx, -mx], [[1], [-1]], [10], 1, 10)
        self.assertEqual(out, [mx, -mx])
        self.assertEqual(apply_shape_correction([0.0], [[1]], [1e-320], 1e-300, 1), [0.0])

    def test_intermediate_dot_overflow_may_cancel(self):
        mx = sys.float_info.max
        result = apply_shape_correction([0.0, 0.0], [[2, -2, 1], [2, 0, 0]],
                                        [mx, mx, 0.125], 1, 0.25)
        self.assertAlmostEqual(math.asinh(result[0]), 0.125)
        self.assertAlmostEqual(math.asinh(result[1]), 0.25)

    def test_rejects_invalid_values_even_when_disabled_or_absent(self):
        for args in [
            ([], [], None, 1, 0), ([None], [[math.inf]], None, 1, 0),
            ([None], [[True]], [1], 1, 0), ([None], [[1]], [2**53 + 1], 1, 0),
            ([math.nan], [[1]], None, 1, 0), ([0], [[1, 2]], [2], 1, 0),
            ([0], [[]], [], 1, 0), ([0, 1], [[1], [1, 2]], None, 1, 0),
            ([0], [[1]], [1], 0, 0), ([0], [[1]], [1], 1, -0.1),
            ([0], [[1]], None, 1, math.inf),
        ]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                apply_shape_correction(*args)


if __name__ == "__main__":
    unittest.main()
