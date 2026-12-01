import csv
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.read_easyexpert_tagged import read_export


class EasyExpertTaggedTests(unittest.TestCase):
    def test_preserves_curve_direction_unrelated_sparse_scalars_and_units(self):
        # Invented example matches the documented By Row structure, not instrument data.
        report = read_export(StringIO('TestParameter,"setup, note"\n'
                                      'Dimension1,4,4,1,4\nDimension2,1,1,1,1\n'
                                      'Data Name,Vg,Id,Vth,Custom\nData Unit,V,A,V,\n'
                                      'Data Value,0,2.6E-082,0.75,XV\n'
                                      'Data Value,1,-0,,\nData Value,0,1e-400\nData Value,,,,\n'))
        self.assertEqual(report["columns"][1]["unit"], "A")
        self.assertIsNone(report["columns"][-1]["unit"])
        self.assertEqual(report["columns"][2]["dimension1"], 1)
        self.assertEqual(report["preamble"], [
            {"source_line_end": 1, "fields": ["TestParameter", "setup, note"]}])
        self.assertEqual([r["values"][0] for r in report["samples"]], ["0", "1", "0", ""])
        self.assertEqual(report["samples"][0]["values"][-1], "XV")
        self.assertEqual(report["samples"][2], {"source_line_end": 8,
                                               "values": ["0", "1e-400", "", ""]})

    def test_absent_units_are_unknown_and_quoted_cells_round_trip(self):
        report = read_export(StringIO('Data Name,Some voltage,"I, arbitrary"\r\n'
                                      'Data Value,"a""b","first\r\nsecond"\r\n'))
        self.assertEqual([c["unit"] for c in report["columns"]], [None, None])
        self.assertEqual(report["samples"], [
            {"source_line_end": 3, "values": ['a"b', "first\r\nsecond"]}])

    def test_refuses_ambiguous_and_untagged_dialects(self):
        for fixture in (
            "V,I\n0,1\n",
            "Dimension1,Dimension2,Data Name,Data Unit,Data Value\n3,1,V,V,0\n",
            "Data Name,V,I\nData Value,0,1\nData Name,V,I\nData Value,1,2\n",
            "Data Name,V,V\nData Value,0,1\n",
            "Data Name,V,I\nData Value,0,1,2\n",
            "Dimension2,2,1\nData Name,V,I\nData Value,0,1\n",
            "Data Value,0,1\n",
            "Data Name,V,I\nData Unit,V,A,extra\nData Value,0,1\n",
        ):
            with self.subTest(fixture=fixture), self.assertRaises(ValueError):
                read_export(StringIO(fixture))
        with self.assertRaises(csv.Error):
            read_export(StringIO('Data Name,V,I\nData Value,"bad\n'))

    def test_cli_explicit_tab_and_bom(self):
        tool = Path(__file__).resolve().parents[1] / "tools/read_easyexpert_tagged.py"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic.txt"
            path.write_text("Data Name\t電壓\tI\nData Unit\tV\tA\nData Value\t0\t0\n", encoding="utf-8-sig")
            proc = subprocess.run([sys.executable, str(tool), str(path), "--delimiter", "tab"],
                                  capture_output=True, check=True)
            self.assertEqual(json.loads(proc.stdout)["columns"][0]["name"], "電壓")
            proc = subprocess.run([sys.executable, str(tool), str(path), "--delimiter", "comma"],
                                  capture_output=True)
            self.assertEqual(proc.returncode, 2)
            self.assertEqual(proc.stdout, b"")


if __name__ == "__main__":
    unittest.main()
