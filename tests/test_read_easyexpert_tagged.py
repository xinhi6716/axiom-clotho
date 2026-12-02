import codecs
import csv
import hashlib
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

    def test_structure_cli_distinguishes_explicit_unknown_and_truncated_extents(self):
        tool = Path(__file__).resolve().parents[1] / "tools/read_easyexpert_tagged.py"
        fixture = ('Setup,"private preamble"\nDimension1,2,4,,3\nDimension2,1,1,1,1\n'
                   'Data Name,V,I,clock,aux\nData Unit,V,A,s,\n'
                   'Data Value,0,"unique actual value",0,"first\nsecond"\n'
                   'Data Value,1,,1\nData Value,"  ",2,2\n')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic.csv"
            raw = fixture.encode("utf-16")
            path.write_bytes(raw)
            cli = [sys.executable, str(tool), str(path), "--delimiter", "comma"]
            proc = subprocess.run(cli + ["--structure-only", "--source-sha256",
                                           hashlib.sha256(raw).hexdigest()],
                                  capture_output=True, check=True)
            result = json.loads(proc.stdout)
            self.assertEqual(result["schema"], "clotho/easyexpert-tagged-structure/v1")
            self.assertEqual(result["data_value_rows"], 3)
            self.assertEqual(result["preamble_rows"], 1)
            self.assertEqual([(c["name"], c["unit"], c["populated_rows"], c["blank_rows"],
                               c["declared_slots_without_rows"], c["rows_beyond_declared_extent"])
                              for c in result["columns"]],
                             [("V", "V", 2, 0, 0, 1), ("I", "A", 2, 1, 1, 0),
                              ("clock", "s", 3, 0, None, None), ("aux", None, 1, 2, 0, 0)])
            for key in ("samples", "preamble"):
                self.assertNotIn(key, result)
            for value in (b"unique actual value", b"private preamble", b"first"):
                self.assertNotIn(value, proc.stdout)
            plain = subprocess.run(cli, capture_output=True, check=True)
            self.assertIn(b"unique actual value", plain.stdout)
            self.assertIn(b"private preamble", plain.stdout)

            for bad in (fixture.replace('"  "', 'outside'), fixture + 'Data Value,"unterminated'):
                path.write_text(bad, encoding="utf-8")
                proc = subprocess.run(cli + ["--structure-only"], capture_output=True)
                self.assertEqual(proc.returncode, 2)
                self.assertEqual(proc.stdout, b"")

    def test_coverage_runs_distinguish_missing_records_from_existing_blanks(self):
        tool = Path(__file__).resolve().parents[1] / "tools/read_easyexpert_tagged.py"
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "synthetic.txt"
            source.write_text(
                'Setup,"private setup"\nDimension1,4,9,,1\nData Name,V,I,T,Scalar\n'
                'Data Value,  ,,0,secret\nData Value,,,,\n'
                'Data Value,"nested\nrecord",1,2\nData Value,,2,3\n'
                'Data Value,,,4\nData Value,,3,5\nData Value,,,6\n',
                encoding="utf-8")
            cli = [sys.executable, str(tool), str(source), "--delimiter", "comma"]
            rejected = subprocess.run(cli + ["--coverage-runs"], capture_output=True, timeout=10)
            self.assertEqual((rejected.returncode, rejected.stdout), (2, b""))
            self.assertIn(b"requires --structure-only", rejected.stderr)
            args = cli + ["--structure-only"]
            default = json.loads(subprocess.run(args, capture_output=True, check=True,
                                                timeout=10).stdout)
            report = subprocess.run(args + ["--coverage-runs"], capture_output=True, check=True,
                                    timeout=10)
            for secret in (b"private setup", b"secret", b"nested"):
                self.assertNotIn(secret, report.stdout)
            detailed = json.loads(report.stdout)
            runs = [c.pop("blank_data_value_ordinal_runs") for c in detailed["columns"]]
            self.assertEqual(runs, [[[1, 2], [4, 4]], [[1, 2], [5, 5], [7, 7]], [[2, 2]], []])
            self.assertEqual(sum(end - begin + 1 for begin, end in runs[1]), 4)
            self.assertEqual(detailed["columns"][1]["declared_slots_without_rows"], 2)
            self.assertEqual(detailed["columns"][0]["rows_beyond_declared_extent"], 3)
            self.assertEqual(detailed, default)

    def test_cli_same_encoding_and_corruption_contract_as_converter(self):
        tools = Path(__file__).resolve().parents[1] / "tools"
        good = ('Setup,"機台,甲"\r\nData Name,電壓,I,旗標\r\n'
                'Data Unit,V,A,\r\nData Value,0,-0,"first\r\nsecond"\r\n')
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "synthetic.txt"
            output = Path(directory) / "normalized.csv"
            reader = [sys.executable, str(tools / "read_easyexpert_tagged.py"),
                      str(source), "--delimiter", "comma"]
            converter = [sys.executable, str(tools / "normalize_easyexpert_iv.py"),
                         str(source), str(output), "--delimiter", "comma",
                         "--voltage", "電壓", "--current", "I", "--status", "旗標"]
            baseline = None
            for bom, enc in ((b"", "utf-8"), (codecs.BOM_UTF8, "utf-8"),
                             (codecs.BOM_UTF16_LE, "utf-16-le"),
                             (codecs.BOM_UTF16_BE, "utf-16-be")):
                with self.subTest(encoding=enc, bom=bom):
                    original = bom + good.encode(enc)
                    source.write_bytes(original)
                    raw = subprocess.run(reader, capture_output=True, check=True).stdout
                    if baseline is None:
                        baseline = raw
                    self.assertEqual(raw, baseline)
                    self.assertEqual(json.loads(raw)["samples"], [
                        {"source_line_end": 5, "values": ["0", "-0", "first\r\nsecond"]}])
                    subprocess.run(converter, capture_output=True, check=True)
                    self.assertEqual(output.read_bytes(), b'index,voltage_V,current_A,status_raw\r\n'
                                                          b'0,0,-0,"first\r\nsecond"\r\n')
                    self.assertEqual(source.read_bytes(), original)
                    output.unlink()
            for corrupt, error in (
                    (good.replace("機台", "機\0台").encode("utf-8"), b"line 1: NUL"),
                    (good.replace("second", "sec\0ond").encode("utf-16"), b"line 5: NUL"),
                    (good.encode("utf-32"), b"UTF-32"),
                    (good.encode("utf-16-be"), None)):
                with self.subTest(error=error):
                    source.write_bytes(corrupt)
                    for command in (reader, converter):
                        bad = subprocess.run(command, capture_output=True)
                        self.assertEqual(bad.returncode, 2)
                        self.assertEqual(bad.stdout, b"")
                        if error is not None:
                            self.assertIn(error, bad.stderr)
                        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
