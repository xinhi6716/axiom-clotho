import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


TOOL = Path(__file__).resolve().parents[1] / "tools/normalize_easyexpert_iv.py"
HEADER = "Data Name,V,I,Flag,Other\nData Unit,V,uA,,\n"
ROWS = "Data Value,0,1,valid,a\nData Value,,,,b\nData Value,,,,c\n"


class StrictExtentTest(unittest.TestCase):
    def make_args(self, tmp, dimensions, *options, rows=ROWS):
        src, output = Path(tmp) / "source.csv", Path(tmp) / "out.csv"
        src.write_text(dimensions + HEADER + rows, encoding="utf-8")
        return output, [sys.executable, str(TOOL), str(src), str(output),
                        "--delimiter", "comma", "--voltage", "V", "--current", "I",
                        *options]

    def test_missing_declaration_or_unmatched_status_does_not_publish(self):
        for dim, extra, token in (
            ("Dimension1,,3,,3\n", (), b"'V' must declare Dimension1"),
            ("Dimension1,3,,,3\n", (), b"'I' must declare Dimension1"),
            ("Dimension1,3,3,,3\n", ("--status", "Flag"), b"'Flag' must declare Dimension1"),
            ("Dimension1,3,3,2,3\n", ("--status", "Flag"), b"'Flag' declares Dimension1 2"),
            ("Dimension1,3,2,,3\n", (), b"'I' declares Dimension1 2"),
        ):
            with self.subTest(dim=dim), tempfile.TemporaryDirectory() as tmp:
                out, args = self.make_args(tmp, dim, *extra, "--require-declared-extent")
                r = subprocess.run(args, capture_output=True, timeout=10)
                self.assertEqual((r.returncode, r.stdout), (2, b""))
                self.assertIn(token, r.stderr)
                self.assertFalse(out.exists())

    def test_distal_unselected_vector_and_blank_record_are_preserved_as_designed(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, args = self.make_args(tmp, "Dimension1,2,2,2,3\n", "--status", "Flag")
            subprocess.run(args, check=True, capture_output=True, timeout=10)
            prior_output = out.read_bytes()
            out.unlink()
            subprocess.run(args + ["--require-declared-extent"], check=True, capture_output=True,
                           timeout=10)
            self.assertEqual(prior_output, out.read_bytes())
            with out.open(newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["index"] for r in rows], ["0", "1"])
            self.assertEqual(rows[1]["voltage_V"], "")

    def test_truncated_shared_declaration_still_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, args = self.make_args(tmp, "Dimension1,4,4,4,4\n", "--require-declared-extent")
            r = subprocess.run(args, capture_output=True, timeout=10)
            self.assertEqual((r.returncode, r.stdout), (2, b""))
            self.assertIn(b"only 3 Data Value rows", r.stderr)
            self.assertFalse(out.exists())
