import unittest

from tools.iv_preread_voltage_basis import columns, encode_row


class VoltageBasisTest(unittest.TestCase):
    def test_exact_nested_columns_and_reference_encoding(self):
        branches = ["out", "return"]
        base = ["v_norm", "pre_0", "b_1"]
        rich = [*base, "b_1_v", "b_0_v3", "b_1_v3",
                "b_0_v_pre_0", "b_0_v3_pre_0", "b_1_v_pre_0", "b_1_v3_pre_0"]
        self.assertEqual(columns(1, 1, branches), base)
        self.assertEqual(columns(1, 3, branches), rich)
        self.assertEqual(encode_row(-1, "out", [4], 2, 1, branches), [-.5, 4, 0])
        self.assertEqual(encode_row(-1, "out", [4], 2, 3, branches),
                         [-.5, 4, 0, 0, -.125, 0, -2, -.5, 0, 0])
        self.assertEqual(encode_row(-1, "return", [4], 2, 3, branches),
                         [-.5, 4, 1, -.5, 0, -.125, 0, 0, -2, -.5])
        self.assertEqual(encode_row(0, "return", [4], 2, 3, branches),
                         [0, 4, 1, 0, 0, 0, 0, 0, 0, 0])

    def test_branch_specific_linear_and_cubic_magnitude_remain_signed(self):
        branches = ("return", "out")
        names = columns(2, 3, branches)
        def expected(v, branch, z):
            x = v / 2
            if branch == "return":
                return x + 2 * x**3 - x*z[0]
            return 3*x - x**3 + 5*x**3*z[1]
        coefficients = {"v_norm": 1, "b_1_v": 2, "b_0_v3": 2, "b_1_v3": -1,
                        "b_0_v_pre_0": -1, "b_1_v3_pre_1": 5}
        for branch in branches:
            for v in (-2, -1, 0, 1, 2):
                z = [4, -3]
                row = encode_row(v, branch, z, 2, 3, branches)
                self.assertEqual(len(row), len(names))
                scored = sum(coefficients.get(k, 0) * x for k, x in zip(names, row))
                self.assertEqual(scored, expected(v, branch, z))

    def test_single_branch_no_covariates_and_native_column_limit(self):
        self.assertEqual(columns(0, 3, ["onto"]), ["v_norm", "b_0_v3"])
        self.assertEqual(encode_row(2, "onto", [], 2, 3, ["onto"]), [1, 1])
        self.assertEqual(encode_row(-2, "onto", [], 2, 3, ["onto"]), [-1, -1])
        self.assertEqual(len(columns(19, 3, ["one", "two"])), 100)
        with self.assertRaisesRegex(ValueError, "column budget"):
            columns(20, 3, ["one", "two"])
        with self.assertRaisesRegex(ValueError, "column budget"):
            columns(99, 1, ["one", "two"])

    def test_rejects_invalid_schema_and_off_domain_or_nonfinite_inputs(self):
        valid = [-1, "out", [1], 2, 3, ["out", "return"]]
        cases = {
            0: (2.001, -2.001, float("nan"), float("inf"), True, "1"),
            1: ("", "unknown", 1),
            2: ([float("inf")], [True], ["1"], {"x": 1}, [10**3000]),
            3: (float("nan"), 0, -2, True, float("inf"), "2"),
            4: (0, 2, 3.0, True),
            5: (["out", "out"], [], [True], ["out and return"], "out"),
        }
        for index, values in cases.items():
            for value in values:
                clone = valid.copy()
                clone[index] = value
                with self.subTest(index=index), self.assertRaises(ValueError):
                    encode_row(*clone)
        with self.assertRaisesRegex(ValueError, "underflow"):
            encode_row(5e-324, "out", [1], 2, 1, ["out"])
