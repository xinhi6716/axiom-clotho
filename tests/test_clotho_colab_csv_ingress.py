"""Verify the notebook upload boundary without requiring a hosted Colab session."""

import ast
import csv
import importlib.util
import io
import json
from pathlib import Path
import unittest

NOTEBOOK = (Path(__file__).resolve().parents[1] / "apps" / "clotho-desktop"
            / "Clotho_CSV_ML_Colab.ipynb")


@unittest.skipUnless(importlib.util.find_spec("pandas"), "requires optional notebook dependency pandas")
class ColabCsvIngressTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import pandas as pd

        cls.pd = pd
        notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        tree = ast.parse("".join(notebook["cells"][2]["source"]))
        function = next(node for node in tree.body
                        if isinstance(node, ast.FunctionDef) and node.name == "read_uploaded_csv")
        scope = {"csv": csv, "io": io, "pd": pd}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(NOTEBOOK), "exec"), scope)
        cls.parse = staticmethod(scope["read_uploaded_csv"])

    def read(self, text, *, encoding="utf-8-sig", delimiter=","):
        return self.parse(text.encode(encoding), encoding=encoding, delimiter=delimiter)

    def test_duplicate_or_empty_headings_are_rejected_not_autorenamed(self):
        for text in ("V,I,I\n1,2,3\n", 'V,I," I "\n1,2,3\n',
                     "V,,I\n1,2,3\n", 'V," ",I\n1,2,3\n'):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, "欄名"):
                self.read(text)

    def test_ragged_records_never_shift_a_column_or_guess_missing_data(self):
        for text, line in (("V,I\n1,2,3\n4,5,6\n", 2),
                           ("V,I\n1,2\n3\n", 3),
                           ('V,I\n"multi\nline",2,3\n', 3)):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, f"第 {line} 行時欄數不符"):
                self.read(text)

    def test_real_delimiter_crlf_quoted_multiline_and_group_identity(self):
        frame = self.read('組別;說明;值\r\n001;"第一;欄\r\n重複 ""引號""";-0.1\r\n'
                          '1;單列;\r\n', encoding="cp950", delimiter=";")
        self.assertEqual(frame.columns.tolist(), ["組別", "說明", "值"])
        self.assertEqual(frame.iloc[0].tolist(), ["001", '第一;欄\r\n重複 "引號"', "-0.1"])
        self.assertEqual(frame.iloc[1].tolist(), ["1", "單列", ""])

    def test_practice_fixture_keeps_original_column_values(self):
        data = (NOTEBOOK.parent / "samples" / "Clotho_Practice_Synthetic.csv").read_bytes()
        actual = self.parse(data, encoding="utf-8-sig", delimiter=",")
        baseline = self.pd.read_csv(io.BytesIO(data), encoding="utf-8-sig",
                                   dtype="string", keep_default_na=False)
        self.pd.testing.assert_frame_equal(actual, baseline)

    def test_invalid_quoting_and_empty_upload(self):
        with self.assertRaisesRegex(ValueError, "格式無法解析"):
            self.read('V,I\n1,"2\n')
        with self.assertRaisesRegex(ValueError, "空的"):
            self.read("\n\n")
        with self.assertRaisesRegex(ValueError, "DELIMITER"):
            self.read("V,I", delimiter="||")


if __name__ == "__main__":
    unittest.main()
