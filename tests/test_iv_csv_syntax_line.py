"""Malformed CSV reports the physical source span via the public entry points."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


TOOLS = Path(__file__).resolve().parents[1] / "tools"


class IVCSVSyntaxLineTests(unittest.TestCase):
    def test_plain_reports_broken_quoted_record_without_creating_output(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "input.csv"
            output = Path(folder) / "plot.csv"
            command = [sys.executable, str(TOOLS / "normalize_iv_csv.py"), str(source), str(output),
                       "--voltage", "V", "--voltage-unit", "V", "--current", "I",
                       "--current-unit", "uA"]
            cases = [
                ('V,I,F\r\n0,1,good\r\n\r\n2,3,"two\r\nlines"x\r\n', b"lines 4-5"),
                ('V,I,F\r1,2,good\r3,4,"unclosed\rfurther', b"lines 3-4"),
                ('V,I,F\n0,1,"bad"x\n', b"line 2"),
                ('"unclosed,V,I', b"line 1"),
            ]
            for source_text, position in cases:
                with self.subTest(position=position):
                    source.write_bytes(source_text.encode("utf-16"))
                    check = subprocess.run(command, capture_output=True, timeout=10)
                    self.assertEqual((check.returncode, check.stdout), (2, b""))
                    self.assertIn(position + b": malformed CSV record", check.stderr)
                    self.assertFalse(output.exists())
                    self.assertEqual(list(Path(folder).iterdir()), [source])

    def test_raw_tagged_reader_reports_syntax_error_in_nonselected_source_field(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "raw.csv"
            source.write_bytes(b'"quoted\r\npreamble",raw\r\nData Name,V,I,F\r\n'
                               b'Data Value,1,2,"good"\r\n\r\n'
                               b'Data Value,3,4,"unclosed\r\ncontinued')
            check = subprocess.run([sys.executable, str(TOOLS / "read_easyexpert_tagged.py"),
                                    str(source), "--delimiter", "comma"], capture_output=True, timeout=10)
            self.assertEqual((check.returncode, check.stdout), (2, b""))
            self.assertIn(b"lines 6-7: malformed CSV record", check.stderr)
