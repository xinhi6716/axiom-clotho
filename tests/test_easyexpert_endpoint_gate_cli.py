import csv
from pathlib import Path
from subprocess import run
import sys
from tempfile import TemporaryDirectory
import unittest


TOOL = Path(__file__).resolve().parents[1] / "tools/normalize_easyexpert_iv.py"
HEADER = "Dimension1,3,3,3,4\nData Name,Measured,I,Time,Aux\nData Unit,mV,µA,ms,\n"
DATA = ("Data Value,-100,-5,0,a\nData Value,,,1,b\n"
        "Data Value,-101,-6,2,c\nData Value,,,,aux-only\n")
V = "--max-endpoint-voltage-difference-v"
I = "--max-endpoint-current-difference-a"
TIME = ("--time-channel", "Time")


class Endpoints(unittest.TestCase):
    def cli(self, data, *flags):
        with TemporaryDirectory() as d:
            src, dst = (Path(d) / n for n in ("input", "output"))
            src.write_bytes(data.encode("utf-16"))
            result = run([sys.executable, str(TOOL), str(src), str(dst), "--delimiter",
                          "comma", "--voltage", "Measured", "--current", "I",
                          "--source-line-end", *flags], capture_output=True, text=True, timeout=10)
            return result, dst.read_bytes() if dst.exists() else None

    def test_exact_inclusive_unit_bound_with_mask_and_auxiliary_tail(self):
        args = TIME + (V, ".001", I, "1e-6")
        normal, raw = self.cli(HEADER + DATA, *TIME)
        result, gated = self.cli(HEADER + DATA, *args)
        self.assertEqual(normal.returncode, 0, normal.stderr)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(gated, raw)
        rows = list(csv.DictReader(gated.decode().splitlines()))
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[1]["current_A"], "")

    def test_bad_anchors_do_not_export_partial_output(self):
        for data, args, expected in [
            (DATA.replace("-101,-6", "-101,-6.000000000000000000001"), TIME + (V, ".001", I, "1e-6"), I),
            (DATA.replace("-101,-6", "101,-6"), TIME + (V, ".001", I, "1e-6"), V),
            (DATA.replace("-101,-6", "-101,6"), TIME + (V, ".001", I, "1e-6"), I),
            (DATA.replace("-101,-6", "-101,"), TIME + (V, ".001", I, "1e-6"), "line 6, I: missing"),
            (DATA.replace(",,,1,b", ",,,0,b"), TIME + (V, ".001", I, "1e-6"), "strictly increasing"),
            (DATA, (V, ".001", I, "1e-6"), "requires --time-channel and both"),
            (DATA, TIME + (V, ".001"), "requires --time-channel and both"),
            (DATA, TIME + (V, "-.001", I, "1e-6"), "must be nonnegative"),
        ]:
            with self.subTest(data=data, args=args):
                result, out = self.cli(HEADER + data, *args)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn(expected, result.stderr)
                self.assertIsNone(out)

    def test_one_record_cannot_supply_two_endpoint_observations(self):
        header = HEADER.replace("3,3,3,4", "1,1,1,1")
        result, out = self.cli(header + "Data Value,0,0,0,a\n", *TIME, V, "0", I, "0")
        self.assertEqual(result.returncode, 2)
        self.assertIn("at least two selected timed records", result.stderr)
        self.assertIsNone(out)
