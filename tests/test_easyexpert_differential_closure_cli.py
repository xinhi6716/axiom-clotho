import csv
from decimal import Decimal
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


TOOL = Path(__file__).resolve().parents[1] / "tools/normalize_easyexpert_iv.py"
FLAGS = ("--differential-high", "High", "--differential-low", "Low",
         "--max-differential-residual-v", "0.001")
BASELINE = ("--terminal-voltage-center-v", "0.1", "--terminal-voltage-tolerance-v", "0.2",
            "--time-channel", "Time", "--commanded-voltage", "Command",
            "--max-terminal-deviation-v", "0")
ROWS = (("100", "1100", "1000"), ("-100", "7899", "8000"), ("0", "-3", "-3"))


class DifferentialClosureTests(unittest.TestCase):
    def run_case(self, root, rows=ROWS, options=FLAGS, unit="mV", low_size="3", extent=True):
        source, output = (Path(root) / name for name in ("data.txt", "result.csv"))
        source.write_text(
            f"Dimension1,3,3,3,{low_size},3,3,4\n"
            f"Data Name,Terminal,I,High,Low,Time,Command,Aux\nData Unit,mV,uA,mV,{unit},ms,mV,\n"
            + "".join(f"Data Value,{terminal},2,{high},{low},{i},{terminal},\n"
                      for i, (terminal, high, low) in enumerate(rows))
            + "Data Value,,,,,,,tail\n", encoding="utf-16")
        run = subprocess.run(
            [sys.executable, str(TOOL), str(source), str(output), "--delimiter", "comma",
             "--voltage", "Terminal", "--current", "I",
             *(("--require-declared-extent",) if extent else ()), *options],
            capture_output=True, timeout=10)
        return run, output

    def test_exact_mixed_units_boundary_signed_values_and_export_schema(self):
        base_bytes = None
        shifted = (("100", "1100", "1"), ("-100", "7899", "8"), ("0", "-3", "-0.003"))
        for flags in (BASELINE, BASELINE + FLAGS):
            with self.subTest(flags=flags), tempfile.TemporaryDirectory() as root:
                run, out = self.run_case(root, rows=shifted, options=flags, unit="V")
                self.assertEqual(run.returncode, 0, run.stderr)
                with out.open(newline="") as stream:
                    found = list(csv.DictReader(stream))
                    self.assertEqual([Decimal(row["voltage_V"]) for row in found],
                                     [Decimal("0.1"), Decimal("-0.1"), Decimal(0)])
                    self.assertNotIn("High", found[0])
                    self.assertNotIn("Low", found[0])
                payload = out.read_bytes()
                if base_bytes is None:
                    base_bytes = payload
                else:
                    self.assertEqual(payload, base_bytes)

    def test_closure_detects_fault_even_when_command_and_fixed_window_pass(self):
        rows = (ROWS[0], ("-100", "7898.999999999999999999999999999", "8000"), ROWS[2])
        for flags, passing in ((BASELINE, True), (BASELINE + FLAGS, False)):
            with self.subTest(flags=flags), tempfile.TemporaryDirectory() as root:
                run, out = self.run_case(root, rows=rows, options=flags)
                self.assertEqual(run.returncode, 0 if passing else 2, run.stderr)
                self.assertEqual(out.exists(), passing)
                if not passing:
                    self.assertIn(b"line 5: measured differential residual", run.stderr)

    def test_swapped_or_missing_leg_and_bad_units_or_extents_fail_closed(self):
        for opts, row, unit, size, extent, error in (
            (FLAGS, ("-100", "8000", "7899"), "mV", "3", True, b"measured differential residual"),
            (FLAGS, ("-100", "", "8000"), "mV", "3", True, b"High: missing measured voltage"),
            (FLAGS, ("-100", "7899", ""), "mV", "3", True, b"Low: missing measured voltage"),
            (FLAGS, ("", "7899", "8000"), "mV", "3", True, b"Terminal: missing measured voltage"),
            (FLAGS, ("-100", "NaN", "8000"), "mV", "3", True, b"High: expected a finite decimal"),
            (FLAGS[:-2] + ("--max-differential-residual-v=-1",), ROWS[1], "mV", "3", True,
             b"must be nonnegative"),
            (FLAGS, ROWS[1], "mA", "3", True, b"Data Unit for 'Low'"),
            (FLAGS, ROWS[1], "mV", "4", True, b"declares Dimension1 4"),
            (FLAGS, ROWS[1], "mV", "", True, b"must declare Dimension1"),
            (FLAGS, ROWS[1], "mV", "3", False, b"differential closure requires"),
            (FLAGS[:2], ROWS[1], "mV", "3", True, b"differential closure requires"),
            (("--differential-high", "Terminal") + FLAGS[2:], ROWS[1], "mV", "3", True,
             b"different columns"),
        ):
            with self.subTest(row=row, opts=opts, unit=unit, size=size), tempfile.TemporaryDirectory() as root:
                run, out = self.run_case(root, (ROWS[0], row, ROWS[2]), opts, unit, size, extent)
                self.assertEqual(run.returncode, 2, run.stderr)
                self.assertIn(error, run.stderr)
                self.assertFalse(out.exists())
