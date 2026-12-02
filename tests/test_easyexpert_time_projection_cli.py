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

    def test_frozen_clock_is_complete_and_compared_exactly_in_record_order(self):
        fixture = ("Dimension1,3,3,3,4\nData Name,V,I,Timer,Audit\nData Unit,V,A,ms,\n"
                   'Data Value,0,1,-1.0,"setup\ncomment"\n'
                   "Data Value,,,1.000000000000000000000000000001\n"
                   "Data Value,0,2,{last}\nData Value,,,,auxiliary only\n")
        strict = "--require-complete-increasing-time"
        flags = ("--time-channel", "Timer", strict)
        for last, expected in (
            ("1.000000000000000000000000000002", None),
            ("1.0000000000000000000000000000010", "strictly increasing"),
            ("1.000000000000000000000000000000", "strictly increasing"),
            ("  ", "missing required pointwise timestamp"),
            ("1e-999", "outside the workbench numeric range"),
        ):
            with self.subTest(last=last), tempfile.TemporaryDirectory() as folder:
                run, out = self.run_converter(folder, fixture.format(last=last), *flags)
                if expected is not None:
                    self.assertEqual((run.returncode, run.stdout), (2, ""))
                    self.assertIn("line 7, Timer", run.stderr)
                    self.assertIn(expected, run.stderr)
                    self.assertFalse(out.exists())
                else:
                    self.assertEqual(run.returncode, 0, run.stderr)
                    with out.open(newline="", encoding="utf-8") as f:
                        rows = list(csv.DictReader(f))
                    self.assertEqual([row["source_line_end"] for row in rows], ["5", "6", "7"])
                    self.assertEqual((rows[1]["voltage_V"], rows[1]["current_A"]), ("", ""))
                    self.assertEqual(float(rows[1]["time_s"]), float(rows[2]["time_s"]))
        with tempfile.TemporaryDirectory() as folder:
            run, out = self.run_converter(folder, fixture.format(last="2"), strict)
            self.assertEqual((run.returncode, run.stdout), (2, ""))
            self.assertIn("requires --time-channel", run.stderr)
            self.assertFalse(out.exists())

    def test_pointwise_gap_uses_exact_seconds_between_selected_records(self):
        fixture = ("Dimension1,3,3,3,4\nData Name,V,I,Timer,Audit\nData Unit,V,A,ms,\n"
                   'Data Value,0,1,1000000000000000000000,"setup\ncomment"\n'
                   "Data Value,,,1000000000000000000001\n"
                   "Data Value,0,2,{last}\nData Value,,,,auxiliary only\n")
        for last, offender in [
            ("1000000000000000000002", None),
            ("1000000000000000000002.0000000000000000000001", "gap from preceding line 6"),
            ("1000000000000000000001", "strictly increasing"),
            ("", "missing required pointwise timestamp"),
        ]:
            with self.subTest(last=last), tempfile.TemporaryDirectory() as folder:
                run, out = self.run_converter(folder, fixture.format(last=last),
                                              "--time-channel", "Timer",
                                              "--max-pointwise-gap-s", "1e-3")
                if offender is None:
                    self.assertEqual(run.returncode, 0, run.stderr)
                    with out.open(newline="", encoding="utf-8") as f:
                        rows = list(csv.DictReader(f))
                    self.assertEqual([r["source_line_end"] for r in rows], ["5", "6", "7"])
                    self.assertEqual(len({float(r["time_s"]) for r in rows}), 1)
                else:
                    self.assertEqual((run.returncode, run.stdout), (2, ""))
                    self.assertIn("line 7, Timer", run.stderr)
                    self.assertIn(offender, run.stderr)
                    self.assertFalse(out.exists())
        for time_flags, bound, message in [
            ((), "0.1", "requires --time-channel"),
            (("--time-channel", "Timer"), "0", "must be strictly positive"),
            (("--time-channel", "Timer"), "nan", "expected a finite decimal"),
        ]:
            with self.subTest(bound=bound), tempfile.TemporaryDirectory() as folder:
                run, out = self.run_converter(folder, fixture.format(last="1000000000000000000002"),
                                              *time_flags, "--max-pointwise-gap-s", bound)
                self.assertEqual(run.returncode, 2)
                self.assertIn(message, run.stderr)
                self.assertFalse(out.exists())

    def test_pointwise_span_is_exact_inclusive_and_independent_of_gap_and_padding(self):
        fixture = ("Dimension1,3,3,3,4\nData Name,V,I,Timer,Audit\nData Unit,V,A,ms,\n"
                   "Data Value,0,1,1000000000000000000000\n"
                   "Data Value,,,1000000000000000000001\n"
                   "Data Value,0,2,{last}\nData Value,,,,auxiliary only\n")
        for last, message in [
            ("1000000000000000000002", None),
            ("1000000000000000000001.99999999999999999999", "lines 4–6, Timer"),
            ("", "missing required pointwise timestamp"),
            ("1000000000000000000001", "strictly increasing"),
        ]:
            with self.subTest(last=last), tempfile.TemporaryDirectory() as folder:
                run, out = self.run_converter(folder, fixture.format(last=last), "--time-channel", "Timer",
                                              "--max-pointwise-gap-s", "0.001", "--min-pointwise-span-s", "0.002")
                if message:
                    self.assertEqual((run.returncode, run.stdout), (2, ""))
                    self.assertIn(message, run.stderr)
                    self.assertFalse(out.exists())
                else:
                    self.assertEqual(run.returncode, 0, run.stderr)
                    with out.open(newline="", encoding="utf-8") as f:
                        rows = list(csv.DictReader(f))
                    self.assertEqual([row["source_line_end"] for row in rows], ["4", "5", "6"])
                    self.assertEqual(len({float(row["time_s"]) for row in rows}), 1)

    def test_pointwise_span_requires_positive_bound_and_at_least_two_clock_records(self):
        fixture = ("Dimension1,1,1,1\nData Name,V,I,Timer\nData Unit,V,A,s\n"
                   "Data Value,0,1,-1\n")
        for timed, val, message in [
            (False, "1", "requires --time-channel"),
            (True, "0", "must be strictly positive"),
            (True, "-1", "must be strictly positive"),
            (True, "Inf", "expected a finite decimal"),
            (True, "1", "at least two selected timed records"),
        ]:
            with self.subTest(timed=timed, val=val), tempfile.TemporaryDirectory() as folder:
                flags = ("--time-channel", "Timer") if timed else ()
                run, out = self.run_converter(folder, fixture, *flags, "--min-pointwise-span-s", val)
                self.assertEqual(run.returncode, 2)
                self.assertIn(message, run.stderr)
                self.assertFalse(out.exists())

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
