import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


TOOL = Path(__file__).resolve().parents[1] / "tools/normalize_easyexpert_iv.py"


class CommandProjection(unittest.TestCase):
    def run_cli(self, path, record, *flags):
        source, out = (Path(path) / name for name in ("record.txt", "converted.csv"))
        source.write_bytes(record.encode("utf-16"))
        run = subprocess.run(
            [sys.executable, str(TOOL), str(source), str(out), "--delimiter", "comma",
             "--voltage", "Sense", "--current", "I", "--status", "Status",
             "--source-line-end", *flags],
            capture_output=True, text=True, timeout=10)
        return run, out

    def test_preserved_independent_terminal_drive_and_missing_fields(self):
        record = (
            "Dimension1,3,3,3,3,3,4\r\nData Name,Sense,I,Status,T,Set,Aux\r\n"
            "Data Unit,V,A,,ms,mV,\r\n"
            'Data Value,0.9,1,ok,001,+1000.,a\r\nData Value,,2,limit,002,1000,b\r\n'
            'Data Value,0,3,"line\r\nend",003,,c\r\nData Value,,,,,,d\r\n')
        with tempfile.TemporaryDirectory() as path:
            run, out = self.run_cli(path, record)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(out.read_text().splitlines()[0],
                             "index,voltage_V,current_A,status_raw,source_line_end")
            out.unlink()
            run, out = self.run_cli(path, record, "--commanded-voltage", "Set", "--time-channel", "T")
            self.assertEqual(run.returncode, 0, run.stderr)
            with out.open(newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([(r["source_line_end"], r["voltage_V"], r["commanded_voltage_raw"],
                               r["commanded_voltage_unit"], r["commanded_voltage_V"], r["time_s"])
                              for r in rows],
                             [("4", "0.9", "+1000.", "mV", "1.000", "0.001"),
                              ("5", "", "1000", "mV", "1.000", "0.002"),
                              ("7", "0", "", "mV", "", "0.003")])
            self.assertEqual(rows[-1]["status_raw"], "line\r\nend")

    def test_unverified_or_invalid_command_never_publishes(self):
        for extent, unit, value, label, message in [
            ("", "V", "1", "Set", "must declare Dimension1 2"),
            ("3", "V", "1", "Set", "must declare Dimension1 2"),
            ("2", "", "1", "Set", "Data Unit"),
            ("2", "A", "1", "Set", "Data Unit"),
            ("2", "V", "Inf", "Set", "line 5, Set"),
            ("2", "V", "1", "Sense", "different columns"),
            ("2", "V", "1", "Force", "Data Name does not contain"),
        ]:
            with self.subTest(extent=extent, unit=unit, value=value, label=label):
                record = (f"Dimension1,2,2,2,{extent}\nData Name,Sense,I,Status,Set\n"
                          f"Data Unit,V,A,,{unit}\nData Value,1,1,ok,1\n"
                          f"Data Value,0.8,2,limit,{value}\n")
                with tempfile.TemporaryDirectory() as path:
                    run, out = self.run_cli(path, record, "--commanded-voltage", label)
                    self.assertEqual(run.returncode, 2, run.stderr)
                    self.assertIn(message, run.stderr)
                    self.assertFalse(out.exists())

    def test_terminal_minus_command_uses_only_complete_timed_rows(self):
        record = (
            "Dimension1,6,6,6,6,6\nData Name,Sense,I,Status,T,Set\n"
            "Data Unit,V,A,,ms,mV\n"
            "Data Value,0.9,1,ok,0,1000\n"
            "Data Value,1.0000000000000000000000000000001,1,ok,1,1000\n"
            "Data Value,1,1,ok,,800\n"
            "Data Value,,2,limit,2,1000\n"
            "Data Value,0,3,ok,3,\n"
            "Data Value,0,,limit,3,100\n")
        with tempfile.TemporaryDirectory() as path:
            run, out = self.run_cli(path, record, "--commanded-voltage", "Set", "--time-channel", "T",
                                    "--terminal-minus-command")
            self.assertEqual(run.returncode, 0, run.stderr)
            with out.open(newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["terminal_minus_command_V"] for r in rows],
                             ["-0.100", "1E-31", "", "", "", "-0.100"])
            self.assertEqual([r["time_s"] for r in rows],
                             ["0.000", "0.001", "", "0.002", "0.003", "0.003"])

    def test_terminal_minus_command_requires_roles_and_fails_closed(self):
        record = ("Dimension1,1,1,1,1,1\nData Name,Sense,I,Status,T,Set\n"
                  "Data Unit,V,A,,s,V\nData Value,1e308,1,ok,0,-1e308\n")
        complete = ("--commanded-voltage", "Set", "--time-channel", "T")
        for flags, message in [
            ((), "requires --time-channel and --commanded-voltage"),
            (complete[:2], "requires --time-channel and --commanded-voltage"),
            (complete[2:], "requires --time-channel and --commanded-voltage"),
            (complete, "line 4, terminal minus command: outside"),
        ]:
            with self.subTest(flags=flags), tempfile.TemporaryDirectory() as path:
                run, out = self.run_cli(path, record, "--terminal-minus-command", *flags)
                self.assertEqual(run.returncode, 2, run.stderr)
                self.assertIn(message, run.stderr)
                self.assertFalse(out.exists())

    def test_exact_terminal_deviation_gate_preserves_outputs(self):
        record = (
            "Dimension1,2,2,2,2,2,3\r\nData Name,Sense,I,Status,T,Set,Aux\r\n"
            "Data Unit,V,A,,s,mV,\r\n"
            'Data Value,0.9,1,"line\r\nend",-1,1000,a\r\n'
            'Data Value,-0.9,,missing I,-1,-1000,b\r\n'
            'Data Value,,,,,,extra auxiliary\r\n')
        roles = ("--commanded-voltage", "Set", "--time-channel", "T")
        with tempfile.TemporaryDirectory() as path:
            old, out = self.run_cli(path, record, *roles)
            self.assertEqual(old.returncode, 0, old.stderr)
            expected = out.read_bytes()
            out.unlink()
            same, out = self.run_cli(path, record, *roles, "--max-terminal-deviation-v", "0.1")
            self.assertEqual(same.returncode, 0, same.stderr)
            self.assertEqual(out.read_bytes(), expected)
            out.unlink()
            bad, out = self.run_cli(path, record.replace("-0.9,", "-0.8999999999999999999999999999999,"),
                                    *roles, "--max-terminal-deviation-v", "0.1")
            self.assertEqual(bad.returncode, 2, bad.stderr)
            self.assertIn("line 6: absolute terminal/command difference", bad.stderr)
            self.assertFalse(out.exists())

    def test_terminal_deviation_rejects_invalid_or_incomplete_pairs(self):
        header = ("Dimension1,1,1,1,1,1\nData Name,Sense,I,Status,T,Set\n"
                  "Data Unit,V,A,,s,mV\n")
        roles = ("--commanded-voltage", "Set", "--time-channel", "T")
        for row, flags, limit, reason in [
            ("1,,ok,0,1000", roles, "0", None),
            ("0e-999999999,,ok,0,-0e-999999999", roles, "0e-999999999", None),
            ("1,,ok,0,1000", (), "0", "requires --time-channel and --commanded-voltage"),
            ("1,,ok,0,1000", roles, "-0.1", "must be nonnegative"),
            ("1,,ok,0,1000", roles, "Inf", "expected a finite decimal number"),
            ("1,,ok,0,1000", roles, "", "must be nonnegative"),
            ("1,,ok,,1000", roles, "1", "line 4, T: missing required pointwise timestamp"),
            (",,ok,0,1000", roles, "1", "line 4: terminal and commanded voltages required"),
            ("1,,ok,0,", roles, "1", "line 4: terminal and commanded voltages required"),
        ]:
            with self.subTest(row=row, flags=flags, limit=limit), tempfile.TemporaryDirectory() as path:
                run, out = self.run_cli(path, header + "Data Value," + row + "\n",
                                        *flags, "--max-terminal-deviation-v", limit)
                if reason is None:
                    self.assertEqual(run.returncode, 0, run.stderr)
                    self.assertTrue(out.exists())
                else:
                    self.assertEqual(run.returncode, 2, run.stderr)
                    self.assertIn(reason, run.stderr)
                    self.assertFalse(out.exists())
