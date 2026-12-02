import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


TOOL = Path(__file__).resolve().parents[1] / "tools/normalize_easyexpert_iv.py"


class TaggedTimeProjectionTests(unittest.TestCase):
    def run_converter(self, folder, record, *flags):
        source, out = (Path(folder) / name for name in ("record.txt", "out.csv"))
        source.write_bytes(record.encode("utf-16"))
        run = subprocess.run(
            [sys.executable, str(TOOL), str(source), str(out), "--delimiter", "comma",
             "--voltage", "V", "--current", "I", "--source-line-end", *flags],
            capture_output=True, text=True, timeout=10)
        return run, out

    def test_only_explicit_aligned_time_is_projected_without_reordering(self):
        record = ("ExportDate,2026-12-01\r\n"
                  "Dimension1,4,4,4\r\nData Name,V,I,Timer\r\nData Unit,V,A,ms\r\n"
                  "Data Value,0,1,001.00\r\nData Value,0,2,\r\n"
                  "Data Value,0,3,0.1\r\nData Value,0,4,0.1\r\n")
        with tempfile.TemporaryDirectory() as folder:
            run, out = self.run_converter(folder, record)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(out.read_text().splitlines()[0], "index,voltage_V,current_A,source_line_end")
            out.unlink()
            run, out = self.run_converter(folder, record, "--time-channel", "Timer")
            self.assertEqual(run.returncode, 0, run.stderr)
            with out.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([(r["source_line_end"], r["time_raw"], r["time_unit"], r["time_s"]) for r in rows],
                             [("5", "001.00", "ms", "0.00100"), ("6", "", "ms", ""),
                              ("7", "0.1", "ms", "0.0001"), ("8", "0.1", "ms", "0.0001")])

    def test_bad_timing_never_publishes_partial_output(self):
        for extent, unit, value, channel, expected in [
            ("", "s", "2", "Timer", "matching the selected I/V rows"),
            ("3", "s", "2", "Timer", "matching the selected I/V rows"),
            ("2", "", "2", "Timer", "Data Unit"),
            ("2", "V", "2", "Timer", "Data Unit"),
            ("2", "s", "NaN", "Timer", "line 6, Timer"),
            ("2", "s", "2", "ExportDate", "Data Name does not contain"),
            ("2", "s", "2", "V", "different columns"),
        ]:
            with self.subTest(extent=extent, unit=unit, value=value, channel=channel):
                with tempfile.TemporaryDirectory() as folder:
                    record = ("ExportDate,2026-12-01\n"
                              f"Dimension1,2,2,{extent}\nData Name,V,I,Timer\nData Unit,V,A,{unit}\n"
                              f"Data Value,0,1,1\nData Value,0,2,{value}\n")
                    run, out = self.run_converter(folder, record, "--time-channel", channel)
                    self.assertEqual(run.returncode, 2, run.stderr)
                    self.assertIn(expected, run.stderr)
                    self.assertFalse(out.exists())
