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
