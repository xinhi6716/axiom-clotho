"""Verify exact zero and invisible numeric underflow in the Colab numeric view."""

import ast
import importlib.util
import json
from pathlib import Path
import unittest

NOTEBOOK = (Path(__file__).resolve().parents[1] / "apps" / "clotho-desktop"
            / "Clotho_CSV_ML_Colab.ipynb")


@unittest.skipUnless(importlib.util.find_spec("pandas"), "requires pandas")
class NumericRangeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import numpy as np
        import pandas as pd
        cls.np, cls.pd = np, pd
        doc = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        function = next(node for cell in doc["cells"] if cell["cell_type"] == "code"
                        for node in ast.parse("".join(cell["source"])).body
                        if isinstance(node, ast.FunctionDef) and node.name == "convert_numeric_column")
        scope = {"np": np, "pd": pd}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(NOTEBOOK), "exec"), scope)
        cls.convert = staticmethod(scope["convert_numeric_column"])

    def test_underflow_is_missing_but_representable_subnormals_survive(self):
        original = self.pd.Series(["1e-400", "-1e-400", "1e-324", "5e-324", "-1e-310"],
                                  dtype="string")
        values, underflow = self.convert(original)
        self.assertEqual(values.isna().tolist(), [True, True, True, False, False])
        self.assertEqual(underflow.tolist(), [True, True, True, False, False])
        self.assertGreater(values.iat[3], 0)
        self.assertLess(values.iat[4], 0)

    def test_exact_zeros_have_correct_sign_and_invalid_text_is_not_zero(self):
        original = self.pd.Series(["0", "-0.0", "0e999", "-0.0e999", "+.0e-999", "0e!",
                                   "17e999", "NaN", "no reading", self.pd.NA], dtype="string")
        values, underflow = self.convert(original)
        self.assertEqual(values.isna().tolist(), [False] * 5 + [True] * 5)
        self.assertEqual(self.np.signbit(values.iloc[:5]).tolist(), [False, True, False, True, False])
        self.assertFalse(underflow.any())

    def test_defaults_do_not_change_normal_readings(self):
        original = self.pd.Series(["35", "-2.0e-7", "4.2", "+12.05"], dtype="string")
        values, underflow = self.convert(original)
        self.np.testing.assert_array_equal(values, [35.0, -2e-7, 4.2, 12.05])
        self.assertFalse(underflow.any())


if __name__ == "__main__":
    unittest.main()
