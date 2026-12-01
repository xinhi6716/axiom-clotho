import csv
from decimal import Decimal
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.normalize_iv_csv import normalize


class IVNormalization(unittest.TestCase):
    def run_conversion(self, text, **overrides):
        dst = io.StringIO(newline="")
        options = dict(voltage="Voltage", current="Current", voltage_unit="mV",
                       current_unit="uA", status="Flag", delimiter=";")
        count = normalize(io.StringIO(text, newline=""), dst, **(options | overrides))
        return count, list(csv.DictReader(io.StringIO(dst.getvalue(), newline="")))

    def test_sweep_order_blanks_true_zero_and_raw_status(self):
        count, rows = self.run_conversion(
            'Flag;Current;Voltage\r\n" raw;one ";.25;1000\r\n'
            '"state\nflag";;2000\r\n\r\nN;0;1000\r\nUnknown;-2.5;1000\r\n'
        )
        self.assertEqual(count, 4)
        self.assertEqual([r["index"] for r in rows], ["0", "1", "2", "3"])
        self.assertEqual([Decimal(r["voltage_V"]) for r in rows], [1, 2, 1, 1])
        self.assertEqual([r["status_raw"] for r in rows], [" raw;one ", "state\nflag", "N", "Unknown"])
        self.assertEqual(rows[1]["current_A"], "")
        self.assertEqual(Decimal(rows[2]["current_A"]), 0)
        self.assertEqual(Decimal(rows[0]["current_A"]), Decimal("2.5e-7"))
        self.assertEqual(Decimal(rows[3]["current_A"]), Decimal("-2.5e-6"))

    def test_export_without_status_and_exact_si_scale(self):
        digits = "0.123456789012345678901234567890123456789"
        count, rows = self.run_conversion(f"Voltage,Current\n1,{digits}\n", status=None,
                                          delimiter=",", voltage_unit="µV", current_unit="pA")
        self.assertEqual(count, 1)
        self.assertNotIn("status_raw", rows[0])
        self.assertEqual(Decimal(rows[0]["voltage_V"]), Decimal("1e-6"))
        self.assertEqual(Decimal(rows[0]["current_A"]), Decimal(digits + "e-12"))

    def test_rejects_extra_fields_missing_or_conflicting_columns_bad_values(self):
        for bad, diagnostic in [
                ("Voltage;Current;Current;Flag\n1;2;3;4", "distinct"),
                ("Voltage;Current;Other\n1;2;3", "not found"),
                ("Voltage;Current;Flag\n1;2;3;4", "expected 3 fields"),
                ("Voltage;Current;Flag\n1;NaN;X", "finite decimal"),
                ("Voltage;Current;Flag\n1;1e-400;X", "numeric range"),
                ("Voltage;Current;Flag\n1;1e400;X", "numeric range"),
                ("Voltage;Current;Flag\n", "no measurement")]:
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, diagnostic):
                self.run_conversion(bad)
        with self.assertRaisesRegex(ValueError, "different columns"):
            self.run_conversion("Voltage;Current;Flag\n1;2;3", status="Voltage")

    def test_cli_bom_no_overwrite_no_output_on_late_parse_error(self):
        tool = Path(__file__).resolve().parents[1] / "tools/normalize_iv_csv.py"
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "raw.csv"
            output = Path(directory) / "plot.csv"
            source.write_text("Voltage,Current\n3,-4\n5,Invalid\n", encoding="utf-8-sig")
            command = [sys.executable, str(tool), str(source), str(output),
                       "--voltage", "Voltage", "--current", "Current",
                       "--voltage-unit", "V", "--current-unit", "nA"]
            failure = subprocess.run(command, capture_output=True)
            self.assertEqual(failure.returncode, 2)
            self.assertIn(b"line 3", failure.stderr)
            self.assertFalse(output.exists())
            source.write_text("Voltage,Current\n3,-4\n", encoding="utf-8-sig")
            subprocess.run(command, check=True, capture_output=True)
            self.assertEqual(output.read_bytes(), b"index,voltage_V,current_A\r\n0,3,-4E-9\r\n")
            self.assertEqual(subprocess.run(command, capture_output=True).returncode, 2)
            self.assertEqual(output.read_bytes(), b"index,voltage_V,current_A\r\n0,3,-4E-9\r\n")

    def test_cli_reports_nul_in_unselected_header_or_late_multiline_record(self):
        tool = Path(__file__).resolve().parents[1] / "tools/normalize_iv_csv.py"
        with tempfile.TemporaryDirectory() as directory:
            source, output = Path(directory) / "raw.csv", Path(directory) / "plot.csv"
            command = [sys.executable, str(tool), str(source), str(output),
                       "--voltage", "Voltage", "--current", "Current",
                       "--voltage-unit", "V", "--current-unit", "nA"]
            for bad, line in (("Voltage,Current,Ext\0ra\n3,4,ok\n", 1),
                              ('Voltage,Current,Extra\n3,4,ok\n5,6,"start\nend\0"\n', 4)):
                with self.subTest(line=line):
                    source.write_text(bad, encoding="utf-8")
                    failure = subprocess.run(command, capture_output=True)
                    self.assertEqual(failure.returncode, 2)
                    self.assertIn(f"line {line}: NUL".encode(), failure.stderr)
                    self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
