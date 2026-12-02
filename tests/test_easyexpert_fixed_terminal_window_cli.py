import csv
from decimal import Decimal
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


TOOL = Path(__file__).resolve().parents[1] / "tools/normalize_easyexpert_iv.py"
DECL = (
    "Dimension1,3,3,3,3,4\nData Name,V,I,T,Command,Aux\nData Unit,mV,uA,ms,mV,\n"
)
DEFAULT_FLAGS = ["--require-declared-extent", "--terminal-voltage-center-v=-0.1",
                 "--terminal-voltage-tolerance-v=0.001"]


class FixedTerminalWindowTests(unittest.TestCase):
    def invoke(self, root, values, flags=DEFAULT_FLAGS, commands=None):
        source, output = Path(root) / "native.txt", Path(root) / "normalized.csv"
        commands = values if commands is None else commands
        rows = "".join(f"Data Value,{v},2,{n},{cmd},\n"
                       for n, (v, cmd) in enumerate(zip(values, commands)))
        source.write_text(DECL + rows + "Data Value,,,,,tail\n", encoding="utf-16")
        proc = subprocess.run([sys.executable, str(TOOL), str(source), str(output),
                               "--delimiter", "comma", "--voltage", "V", "--current", "I",
                               *flags], capture_output=True, timeout=10)
        return proc, output

    def test_signed_exact_inclusive_window_and_no_auxiliary_tail(self):
        with tempfile.TemporaryDirectory() as root:
            result, out = self.invoke(root, ["-101", "-100", "-99"])
            self.assertEqual(result.returncode, 0, result.stderr)
            with out.open(newline="") as stream:
                got = [Decimal(row["voltage_V"]) for row in csv.DictReader(stream)]
            self.assertEqual(got, list(map(Decimal, ("-.101", "-.100", "-.099"))))

    def test_tiny_excess_reversed_sign_and_missing_voltage_fail_before_publication(self):
        for raw, error in [
            ("-101.0000000000000000000000001", b"outside the fixed terminal-voltage window"),
            ("-98.9999999999999999999999999", b"outside the fixed terminal-voltage window"),
            ("100", b"outside the fixed terminal-voltage window"),
            (" ", b"missing measured voltage"),
        ]:
            with self.subTest(token=raw), tempfile.TemporaryDirectory() as root:
                result, out = self.invoke(root, ["-101", raw, "-99"])
                self.assertEqual(result.returncode, 2)
                self.assertIn(b"line 5, V", result.stderr)
                self.assertIn(error, result.stderr)
                self.assertFalse(out.exists())

    def test_agreement_with_command_does_not_pass_fixed_bias_gate(self):
        command_flags = ["--require-declared-extent", "--time-channel", "T",
                         "--commanded-voltage", "Command", "--max-terminal-deviation-v=0"]
        with tempfile.TemporaryDirectory() as root:
            result, _ = self.invoke(root, ["-100", "-60", "-100"], command_flags)
            self.assertEqual(result.returncode, 0, result.stderr)
        with tempfile.TemporaryDirectory() as root:
            flags = command_flags + DEFAULT_FLAGS[1:]
            result, out = self.invoke(root, ["-100", "-60", "-100"], flags)
            self.assertEqual(result.returncode, 2)
            self.assertIn(b"outside the fixed terminal-voltage window", result.stderr)
            self.assertFalse(out.exists())

    def test_exact_zero_radius_and_explicit_options(self):
        zeros = ["-0", "0e-999999999", "+0.000"]
        with tempfile.TemporaryDirectory() as root:
            flags = ["--require-declared-extent", "--terminal-voltage-center-v=0",
                     "--terminal-voltage-tolerance-v=0"]
            result, out = self.invoke(root, zeros, flags)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(out.exists())
        for flags, error in [(DEFAULT_FLAGS[:2], b"must be used together"),
                             (DEFAULT_FLAGS[1:], b"must be used together"),
                             (DEFAULT_FLAGS[:2] + ["--terminal-voltage-tolerance-v=-1"], b"nonnegative")]:
            with self.subTest(flags=flags), tempfile.TemporaryDirectory() as root:
                result, out = self.invoke(root, zeros, flags)
                self.assertEqual(result.returncode, 2)
                self.assertIn(error, result.stderr)
                self.assertFalse(out.exists())
