"""Verify the notebook upload boundary without requiring a hosted Colab session."""

import ast
import codecs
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
        scope = {"codecs": codecs, "csv": csv, "io": io, "pd": pd}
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

    def test_bom_marked_utf16_both_endiannesses_preserve_text_and_validate_rows(self):
        tsv = '組別\t說明\t值\r\n001\t"第一\r\n行"\t2\r\n1\t單列\t\r\n'
        for bom, encoding in ((codecs.BOM_UTF16_LE, "utf-16-le"),
                              (codecs.BOM_UTF16_BE, "utf-16-be")):
            with self.subTest(encoding=encoding):
                frame = self.parse(bom + tsv.encode(encoding), encoding="auto", delimiter="\t")
                expected = [["001", "第一\r\n行", "2"], ["1", "單列", ""]]
                self.assertEqual(frame.columns.tolist(), ["組別", "說明", "值"])
                self.assertEqual(frame.values.tolist(), expected)
                malformed = (tsv + "2\t缺整格\r\n").encode(encoding)
                with self.assertRaisesRegex(ValueError, "欄數不符"):
                    self.parse(bom + malformed, encoding="auto", delimiter="\t")

    def test_auto_keeps_utf8_and_rejects_ambiguous_or_corrupt_payloads(self):
        for encoded in (b"device,value\n001,1\n", codecs.BOM_UTF8 + b"device,value\n001,1\n"):
            frame = self.parse(encoded, encoding="auto", delimiter=",")
            self.assertEqual(frame.iloc[0].tolist(), ["001", "1"])
        for encoded, error in ((codecs.BOM_UTF16_BE + b"a", "FILE_ENCODING"),
                               ("a,b\n1,2".encode("utf-16-le"), "NUL"),
                               ("a,b\n1,2".encode("utf-32"), "UTF-32")):
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                self.parse(encoded, encoding="auto", delimiter=",")

    def test_cleanup_keeps_explicit_device_ids_that_resemble_missing_markers(self):
        import numpy as np

        # Identical records at different devices must not collapse as duplicates.
        # A genuinely blank group is excluded, but NA, N/A, NULL, and ? are IDs.
        identifiers = ["NA", "N/A", "NULL", "?", "001", "1", " "]
        text = "device_id,voltage_V,anneal_C,pulse_us,recipe,current_uA\n"
        text += "".join(f"{device},{step},100,5,A,{step + 1}\n"
                        for device in identifiers for step in range(5))
        notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        scope = {"pd": self.pd, "np": np, "raw": self.read(text),
                 "display": lambda *args: None}
        exec("".join(notebook["cells"][4]["source"]), scope)
        split_ids = scope["split_fields"]["device_id"]
        self.assertEqual(len(split_ids), 35)
        self.assertEqual(split_ids.dropna().value_counts().to_dict(),
                         {device: 5 for device in identifiers[:-1]})
        self.assertEqual(int(split_ids.isna().sum()), 5)

    @unittest.skipUnless(importlib.util.find_spec("sklearn"), "requires scikit-learn")
    def test_model_never_excludes_a_group_just_because_it_is_named_null(self):
        import numpy as np

        # The threshold of four groups catches the old behavior even when some
        # groups have different outcomes and therefore survive deduplication.
        records = [
            (device, step, 100, 5, "A", step + group + 1)
            for group, device in enumerate(("NA", "NULL", "N/A", "?"))
            for step in range(8)
        ]
        text = "device_id,voltage_V,anneal_C,pulse_us,recipe,current_uA\n"
        text += "".join(",".join(map(str, record)) + "\n" for record in records)
        notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        scope = {"pd": self.pd, "np": np, "raw": self.read(text),
                 "display": lambda *args: None}
        for index in (4, 8):
            exec("".join(notebook["cells"][index]["source"]), scope)
        predictions = scope["predictions"]
        self.assertEqual(len(predictions), 8)
        self.assertEqual(predictions["device_id"].nunique(), 1)
        self.assertIn(predictions["device_id"].iloc[0], {"NA", "NULL", "N/A", "?"})

    def test_invalid_quoting_and_empty_upload(self):
        with self.assertRaisesRegex(ValueError, "格式無法解析"):
            self.read('V,I\n1,"2\n')
        with self.assertRaisesRegex(ValueError, "空的"):
            self.read("\n\n")
        with self.assertRaisesRegex(ValueError, "DELIMITER"):
            self.read("V,I", delimiter="||")


if __name__ == "__main__":
    unittest.main()
