import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from test_easyexpert_complete_iv_cli import TOOL


class TerminalSecantTest(unittest.TestCase):
    def invoke(self, voltages, times, options):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "source.txt", Path(tmp) / "out.csv"
            n = len(times)
            rows = [f"Dimension1,{n},{n},{n}", "Data Name,V,I,T", "Data Unit,mV,uA,ms"]
            rows.extend(f"Data Value,{v},1,{t}" for v, t in zip(voltages, times))
            src.write_text("\n".join(rows) + "\n", encoding="utf-16")
            result = subprocess.run([sys.executable, str(TOOL), str(src), str(dst),
                                     "--voltage", "V", "--current", "I", "--delimiter", "comma",
                                     "--time-channel", "T", *options], capture_output=True, timeout=10)
            return result, dst.exists()

    def check(self, voltages, times, bound, code, message):
        result, published = self.invoke(voltages, times, [
            "--require-declared-extent", "--require-complete-iv",
            "--max-terminal-secant-v-per-s", bound])
        self.assertEqual(result.returncode, code, result.stderr)
        self.assertEqual(published, code == 0)
        self.assertIn(message, result.stderr)

    def test_native_time_distinguishes_equal_variation_sequences(self):
        for sign in ("", "-"):
            with self.subTest(sign=sign):
                vs = ["0", sign + "20", "0"]
                self.check(vs, ["0", "2", "4"], "10", 0, b"")
                self.check(vs, ["0", "1", "4"], "10", 2, b"line 5")
                self.check(vs, ["0", "2", "4"], "9.9999999999999999999999999999", 2,
                           b"recorded terminal secant")
                self.check(vs, ["1000000000000000000000000", "1000000000000000000000002",
                                "1000000000000000000000004"], "10", 0, b"")

    def test_no_clock_inference_or_vacuous_single_row_pass(self):
        vs = ["0", "0"]
        self.check(vs, ["0", "2"], "0", 0, b"")
        self.check(vs, ["0", ""], "1", 2, b"missing required pointwise timestamp")
        self.check(vs, ["0", "0"], "1", 2, b"strictly increasing")
        self.check(vs, ["1", "0"], "1", 2, b"strictly increasing")
        self.check(vs, ["0", "1"], "-1", 2, b"must be nonnegative")
        self.check(["0"], ["0"], "1", 2, b"at least two")
        out, published = self.invoke(vs, ["0", "2"], ["--max-terminal-secant-v-per-s", "1"])
        self.assertFalse(published)
        self.assertIn(b"requires --time-channel, --require-complete-iv", out.stderr)
