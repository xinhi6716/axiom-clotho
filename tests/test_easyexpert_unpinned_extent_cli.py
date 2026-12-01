import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

TOOLS = Path(__file__).resolve().parents[1] / "tools"


class EasyExpertUndeclaredExtentTests(unittest.TestCase):
    def test_other_channels_cannot_silently_extend_undeclared_iv_roster(self):
        for use_dimension, status in ((False, False), (False, True), (True, False)):
            with self.subTest(use_dimension=use_dimension, status=status), tempfile.TemporaryDirectory() as tmp:
                src, out = Path(tmp) / "input.csv", Path(tmp) / "output.csv"
                header = (("Dimension1,,,5\n" if use_dimension else "") +
                          "Data Name,V,I,Flag\nData Unit,V,uA,\n")
                anchored = 'Data Value,0,0,start\nData Value,,,inside\nData Value,1,,partial\n'
                ambiguous = 'Data Value, ,,"end\nor padding"\nData Value,,,\n'
                src.write_text(header + anchored + ambiguous, encoding="utf-8")
                reader = [sys.executable, str(TOOLS / "read_easyexpert_tagged.py"),
                          str(src), "--delimiter", "comma"]
                convert = [sys.executable, str(TOOLS / "normalize_easyexpert_iv.py"),
                           str(src), str(out), "--delimiter", "comma", "--voltage", "V",
                           "--current", "I", "--source-line-end"]
                if status:
                    convert += ["--status", "Flag"]
                raw = subprocess.run(reader, check=True, capture_output=True, timeout=10)
                self.assertEqual(len(json.loads(raw.stdout)["samples"]), 5)
                bad = subprocess.run(convert, capture_output=True, timeout=10)
                self.assertEqual((bad.returncode, bad.stdout), (2, b""))
                self.assertIn(f"line {7 + use_dimension}: ambiguous I/V extent".encode(), bad.stderr)
                self.assertFalse(out.exists())
                # Interior I/V blanks and explicit entirely blank suffix rows
                # remain; a known I/V extent also permits distal auxiliary rows.
                src.write_text(header + anchored + 'Data Value,,,\n', encoding="utf-8")
                subprocess.run(convert, check=True, capture_output=True, timeout=10)
                with out.open(encoding="utf-8", newline="") as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual([r["index"] for r in rows], ["0", "1", "2", "3"])
                self.assertEqual(rows[1]["voltage_V"], "")
                self.assertEqual(rows[2]["voltage_V"], "1")
                self.assertEqual(rows[-1]["current_A"], "")
                out.unlink()
                src.write_text("Dimension1,3,3,5\n" +
                               "Data Name,V,I,Flag\nData Unit,V,uA,\n" + anchored + ambiguous,
                               encoding="utf-8")
                subprocess.run(convert, check=True, capture_output=True, timeout=10)
                with out.open(encoding="utf-8", newline="") as f:
                    self.assertEqual(len(list(csv.DictReader(f))), 3)
