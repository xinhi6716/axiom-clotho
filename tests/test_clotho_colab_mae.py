"""Run the classroom notebook's real scoring code on difficult numeric fixtures."""

import ast
import importlib.util
import json
from pathlib import Path
import unittest


NOTEBOOK = (Path(__file__).resolve().parents[1] / "apps" / "clotho-desktop"
            / "Clotho_CSV_ML_Colab.ipynb")


@unittest.skipUnless(importlib.util.find_spec("pandas"), "requires pandas")
class ColabMaeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import numpy as np
        import pandas as pd
        cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
        cls.cell = next(ast.parse("".join(cell["source"])) for cell in cells
                        if cell["cell_type"] == "code" and "def mae_table(" in "".join(cell["source"]))
        definitions = [node for node in cls.cell.body if isinstance(node, ast.FunctionDef)]
        scope = {"np": np, "pd": pd}
        exec(compile(ast.Module(body=definitions, type_ignores=[]), str(NOTEBOOK), "exec"), scope)
        cls.mae = staticmethod(scope["mae_table"])
        cls.np = np

    def test_finite_row_and_group_means_despite_overflowing_sums(self):
        table = self.mae([0., 0., 0.], {"extreme": [1e308, 1e308, 2e307]}, ["01", "01", "1"])
        self.assertAlmostEqual(table.at[0, "逐列 MAE"] / 1e307, 22/3)
        self.assertAlmostEqual(table.at[0, "等群組 MAE"] / 1e307, 6)

    def test_mean_of_identical_maximum_and_subnormal_values(self):
        for value in (self.np.finfo(float).max, 5e-324):
            for count in (2, 3, 7):
                with self.subTest(value=value, count=count):
                    table = self.mae([0.] * count, {"model": [value] * count}, ["a"] * count)
                    self.assertEqual(table.at[0, "逐列 MAE"], value)
                    self.assertEqual(table.at[0, "等群組 MAE"], value)

    def test_nonfinite_predictions_and_differences_fail_instead_of_dropping_rows(self):
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "bad-model.*非有限值"):
                    self.mae([0., 0.], {"baseline": [0., 0.], "bad-model": [bad, 0.]}, ["a", "b"])
        with self.assertRaisesRegex(ValueError, "model.*超出數值範圍"):
            self.mae([1e308, 0.], {"model": [-1e308, 0.]})

    def test_shape_and_group_integrity(self):
        with self.assertRaisesRegex(ValueError, "相同的非空測試列"):
            self.mae([0., 0.], {"model": [[0.], [0.]]})
        for groups in (["a"], ["a", None]):
            with self.assertRaisesRegex(ValueError, "群組 ID"):
                self.mae([0., 0.], {"model": [0., 0.]}, groups)

    def test_failed_evaluation_clears_previous_predictions_before_export(self):
        def fail():
            raise ValueError("new evaluation failed")

        executable = [node for node in self.cell.body if not isinstance(node, ast.FunctionDef)]
        scope = {"TARGET": "new_target", "fit_and_evaluate": fail, "predictions": "old results"}
        with self.assertRaisesRegex(ValueError, "new evaluation failed"):
            exec(compile(ast.Module(body=executable, type_ignores=[]), str(NOTEBOOK), "exec"), scope)
        self.assertIsNone(scope["predictions"])


if __name__ == "__main__":
    unittest.main()
