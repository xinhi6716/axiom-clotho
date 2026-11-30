from fractions import Fraction as F
from itertools import product
import math
import unittest

from groupbench.metrics import paired_vector_projection_errors as score


class PairedVectorProjectionTest(unittest.TestCase):
    def test_scalar_gain_and_orthogonal_errors_have_different_causes(self):
        got = score([("v", "x", 2, 4, 2), ("v", "y", 0, 0, 2)],
                    expected_vectors={"v": ("g", ("x", "y"))})
        self.assertEqual(got["equal_group_absolute"], {"channel_mse_a": F(2), "channel_mse_b": F(2)})
        self.assertEqual(got["equal_group_nonzero_target"], {
            "relative_squared_error_a": F(1), "relative_squared_error_b": F(1),
            "amplitude_squared_error_a": F(1), "amplitude_squared_error_b": F(0),
            "orthogonal_squared_error_a": F(0), "orthogonal_squared_error_b": F(1),
        })

    def test_exact_decomposition_signed_vectors_and_extreme_binary64(self):
        for x, y, a, b in product((-1, 0, 1), repeat=4):
            if not (x or y):
                continue
            rows = [("v", "0", x, a, b), ("v", "1", y, b, a)]
            p = score(rows[::-1], expected_vectors={"v": ("g", ("0", "1"))})["equal_group_nonzero_target"]
            for label, out in (("a", (a,b)), ("b", (b,a))):
                factor = F(x*out[0] + y*out[1], x*x + y*y)
                perp = ((out[0]-factor*x)**2 + (out[1]-factor*y)**2) / (x*x + y*y)
                self.assertEqual(p[f"orthogonal_squared_error_{label}"], perp)
                self.assertEqual(p[f"amplitude_squared_error_{label}"], (factor-1)**2)
        tiny = math.ulp(0.0)
        p = score([("v", "0", tiny, 0, tiny)], expected_vectors={"v": ("g", ("0",))})
        self.assertEqual(p["equal_group_nonzero_target"]["relative_squared_error_a"], 1)
        self.assertEqual(p["equal_group_absolute"]["channel_mse_a"], F.from_float(tiny)**2)

    def test_equal_group_not_pooled_and_zero_energy_is_not_counted_as_perfect(self):
        plan = {"a": ("big", ("x",)), "b": ("big", ("x",)), "c": ("small", ("x",)),
                "d": ("only-zero", ("x",))}
        rows = [("a","x",1,3,1), ("b","x",0,4,0), ("c","x",1,1,1), ("d","x",0,2,0)]
        got = score(rows, expected_vectors=plan)
        self.assertEqual(got["zero_target_vectors"], 2)
        self.assertEqual(got["nonzero_target_groups"], 2)
        self.assertIsNone(got["by_group"]["only-zero"]["nonzero_target"])
        self.assertEqual(got["equal_group_nonzero_target"]["relative_squared_error_a"], 2)
        self.assertEqual(got["equal_group_absolute"]["channel_mse_a"], F(14, 3))
        with self.assertRaises(ValueError):
            score(rows[:-1] + [rows[0]], expected_vectors=plan)
        with self.assertRaises(ValueError):
            score(rows[:-1] + [("d", "x", 0, float("inf"), 0)], expected_vectors=plan)
