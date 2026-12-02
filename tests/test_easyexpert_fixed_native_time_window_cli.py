from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


TOOL = Path(__file__).resolve().parents[1] / "tools/normalize_easyexpert_iv.py"
WINDOW = ("--time-window-min-s=-0.001", "--time-window-max-s=0.001")
TIMED_SPAN = ("--min-pointwise-span-s=0.002", "--max-pointwise-gap-s=0.001")


class NativeTimeWindowTests(unittest.TestCase):
    def run_cli(self, root, ticks, flags=WINDOW, *, extent=True, timed=True, size=3, unit="ms"):
        source = Path(root) / "native.txt"
        output = Path(root) / "output.csv"
        source.write_text(
            f"Dimension1,3,3,{size},4\nData Name,V,I,Tick,Unrelated\nData Unit,V,mA,{unit},\n"
            + "".join(f"Data Value,0.1,2,{tick},\n" for tick in ticks)
            + "Data Value,,,,auxiliary tail\n", encoding="utf-8")
        result = subprocess.run(
            [sys.executable, str(TOOL), str(source), str(output), "--delimiter", "comma",
             "--voltage", "V", "--current", "I",
             *(("--time-channel", "Tick") if timed else ()),
             *(("--require-declared-extent",) if extent else ()), *flags],
            capture_output=True, timeout=10)
        return result, output

    def test_native_boundaries_and_normalized_bytes_unchanged(self):
        with tempfile.TemporaryDirectory() as root:
            actual, output = self.run_cli(root, ("-1", "0", "1"), TIMED_SPAN)
            self.assertEqual(actual.returncode, 0, actual.stderr)
            expected = output.read_bytes()
            output.unlink()
            actual, output = self.run_cli(root, ("-1", "0", "1"), WINDOW + TIMED_SPAN)
            self.assertEqual(actual.returncode, 0, actual.stderr)
            self.assertEqual(output.read_bytes(), expected)
            self.assertEqual(len(expected.splitlines()), 4)
            self.assertIn(b"-0.001", expected)

    def test_equal_span_wrong_origin_and_preserves_existing_output(self):
        with tempfile.TemporaryDirectory() as root:
            # Translating every timestamp preserves relative gap and duration.
            actual, output = self.run_cli(root, ("0", "1", "2"), TIMED_SPAN)
            self.assertEqual(actual.returncode, 0, actual.stderr)
            previous = output.read_bytes()
            actual, output = self.run_cli(root, ("0", "1", "2"), WINDOW + TIMED_SPAN)
            self.assertEqual(actual.returncode, 2, actual.stderr)
            self.assertIn(b"line 6, Tick: timestamp is outside", actual.stderr)
            self.assertEqual(output.read_bytes(), previous)

    def test_validation_missing_nonmonotone_and_exact_precision(self):
        cases = [
            (("-1", "", "1"), WINDOW, True, True, 3, "ms", b"missing required pointwise timestamp"),
            (("-1", "0", "0"), WINDOW, True, True, 3, "ms", b"strictly increasing"),
            (("-1", "0", "1.0000000000000000000000000001"), WINDOW, True, True, 3, "ms", b"outside"),
            (("-1.0000000000000000000000000001", "0", "1"), WINDOW, True, True, 3, "ms", b"outside"),
            (("-1", "0", "1"), WINDOW[:1], True, True, 3, "ms", b"fixed time window requires"),
            (("-1", "0", "1"), WINDOW, False, True, 3, "ms", b"fixed time window requires"),
            (("-1", "0", "1"), WINDOW, True, False, 3, "ms", b"fixed time window requires"),
            (("-1", "0", "1"), WINDOW, True, True, 4, "ms", b"declares Dimension1 4"),
            (("-1", "0", "1"), WINDOW, True, True, 3, "V", b"Data Unit for 'Tick'"),
            (("-1", "0", "1"), ("--time-window-min-s=1", "--time-window-max-s=0"), True, True, 3, "ms", b"cannot exceed"),
            (("-1", "0", "1"), WINDOW+("--max-pointwise-gap-s=0.0005",), True, True, 3, "ms", b"exceeds --max-pointwise-gap-s 0.0005"),
        ]
        for ticks, flags, extent, timed, size, unit, msg in cases:
            with self.subTest(msg=msg), tempfile.TemporaryDirectory() as root:
                actual, output = self.run_cli(root, ticks, flags, extent=extent, timed=timed, size=size, unit=unit)
                self.assertEqual(actual.returncode, 2, actual.stderr)
                self.assertIn(msg, actual.stderr)
                self.assertFalse(output.exists())
