import csv
from decimal import Decimal
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


TOOL = Path(__file__).resolve().parents[1] / "tools/normalize_easyexpert_iv.py"
FLAGS = ("--require-declared-extent", "--reference-current", "Return",
         "--reference-current-polarity", "opposite", "--max-current-disagreement-a")
ROWS = (("2", "-2000"), ("-3", "3100"), ("-0e-999999999", "+0"))


class PairedCurrentTests(unittest.TestCase):
    def run_gate(self, root, rows=ROWS, options=FLAGS + ("1e-7",),
                 units="nA", ref_size="3"):
        source, output = Path(root) / "capture.txt", Path(root) / "out.csv"
        source.write_text(
            f"Dimension1,3,3,{ref_size},4\nData Name,V,I,Return,Aux\nData Unit,mV,uA,{units},\n"
            + "".join(f"Data Value,100,{i},{ref},\n" for i, ref in rows)
            + "Data Value,,,,tail\n", encoding="utf-16")
        proc = subprocess.run([sys.executable, str(TOOL), str(source), str(output),
                               "--delimiter", "comma", "--voltage", "V", "--current", "I",
                               *options], capture_output=True, timeout=10)
        return proc, output

    def test_mixed_units_signed_inclusive_gate_leaves_output_schema_unchanged(self):
        for options, rows in ((FLAGS + ("1e-7",), ROWS),
                              (FLAGS[:4] + ("same",) + FLAGS[5:] + ("0",),
                               (("2", "2000"), ("-3", "-3000"), ("-0", "-0e-999999999")))):
            with self.subTest(options=options), tempfile.TemporaryDirectory() as root:
                result, output = self.run_gate(root, rows, options)
                self.assertEqual(result.returncode, 0, result.stderr)
                with output.open(newline="") as stream:
                    reader = csv.DictReader(stream)
                    self.assertEqual(len(reader.fieldnames), 3)
                    self.assertEqual([Decimal(row["current_A"]) for row in reader],
                                     [Decimal("2e-6"), Decimal("-3e-6"), Decimal(0)])

    def test_missing_or_signed_mismatch_on_interior_never_publishes(self):
        for pair, error in (
            (("-3", "3100.000000000000000000000000001"), b"disagree by more than"),
            (("-3", "-3000"), b"disagree by more than"),
            (("", "3100"), b"I: missing measured current"),
            (("-3", " "), b"Return: missing measured current"),
            (("-3", "NaN"), b"Return: expected a finite decimal"),
        ):
            with self.subTest(pair=pair), tempfile.TemporaryDirectory() as root:
                result, output = self.run_gate(root, (ROWS[0], pair, ROWS[2]))
                self.assertEqual(result.returncode, 2)
                self.assertIn(b"line 5", result.stderr)
                self.assertIn(error, result.stderr)
                self.assertFalse(output.exists())

    def test_explicit_polarity_declared_extent_and_independent_column_required(self):
        for options, unit, n, error in (
            (FLAGS[1:] + ("1e-7",), "nA", "3", b"current agreement requires"),
            (FLAGS[:3] + FLAGS[5:] + ("1e-7",), "nA", "3", b"current agreement requires"),
            (FLAGS[:-1], "nA", "3", b"current agreement requires"),
            (FLAGS[:2] + ("I",) + FLAGS[3:] + ("0",), "nA", "3", b"different columns"),
            (FLAGS[:-1] + ("--max-current-disagreement-a=-1e-7",), "nA", "3", b"nonnegative"),
            (FLAGS + ("1e-7",), "mV", "3", b"Data Unit for 'Return'"),
            (FLAGS + ("1e-7",), "nA", "", b"must declare Dimension1"),
            (FLAGS + ("1e-7",), "nA", "4", b"not the selected voltage Dimension1"),
        ):
            with self.subTest(options=options, unit=unit, extent=n), tempfile.TemporaryDirectory() as root:
                result, output = self.run_gate(root, options=options, units=unit, ref_size=n)
                self.assertEqual(result.returncode, 2)
                self.assertIn(error, result.stderr)
                self.assertFalse(output.exists())
