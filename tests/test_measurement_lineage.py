import csv
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


TOOLS = Path(__file__).resolve().parents[1] / "tools"


class MeasurementLineageTests(unittest.TestCase):
    def run_cli(self, script, raw, args):
        with tempfile.TemporaryDirectory() as tmp:
            source, output = (Path(tmp, name) for name in ("source.txt", "normalized.csv"))
            source.write_bytes(raw)
            result = subprocess.run([sys.executable, str(TOOLS / script), str(source),
                                     str(output), *args, "--source-sha256",
                                     hashlib.sha256(raw).hexdigest()],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            with output.open(encoding="utf-8", newline="") as fp:
                return list(csv.reader(fp))

    def test_plain_source_utf16_blank_line_and_multiline_record(self):
        raw = ('V,I,flag\r\n\r\n0,0,"first\r\nsecond"\r\n'
               '1,,open\r\n').encode("utf-16")
        args = ["--voltage", "V", "--voltage-unit", "V", "--current", "I",
                "--current-unit", "A", "--status", "flag"]
        report = self.run_cli("normalize_iv_csv.py", raw, [*args, "--source-line-end"])
        basic = self.run_cli("normalize_iv_csv.py", raw, args)
        self.assertEqual([r[:-1] for r in report], basic)
        self.assertEqual(report[0][-1], "source_line_end")
        self.assertEqual([r[-1] for r in report[1:]], ["4", "5"])
        self.assertEqual(report[1][3], "first\r\nsecond")
        self.assertEqual([r[0] for r in report[1:]], ["0", "1"])

    def test_tagged_source_locations_are_not_adapter_line_numbers(self):
        raw = ('Origin,EasyEXPERT\r\nDimension1,2,2,3\r\n'
               'Data Name,V,I,S\r\nData Unit,V,A,\r\n\r\n'
               'Data Value,0,0,"first\r\nsecond"\r\n'
               'Data Value,1,,open\r\nData Value,,,auxiliary tail\r\n').encode()
        args = ["--delimiter", "comma", "--voltage", "V", "--current", "I", "--status", "S"]
        report = self.run_cli("normalize_easyexpert_iv.py", raw, [*args, "--source-line-end"])
        basic = self.run_cli("normalize_easyexpert_iv.py", raw, args)
        self.assertEqual([r[:-1] for r in report], basic)
        self.assertEqual(report[0][-1], "source_line_end")
        self.assertEqual([r[-1] for r in report[1:]], ["7", "8"])
        self.assertEqual(report[1][3], "first\r\nsecond")
        self.assertEqual([r[0] for r in report[1:]], ["0", "1"])
