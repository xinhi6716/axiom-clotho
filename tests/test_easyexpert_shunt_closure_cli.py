from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


TOOL = Path(__file__).resolve().parents[1] / "tools/normalize_easyexpert_iv.py"
FLAGS = ("--shunt-high", "SensePlus", "--shunt-low", "SenseMinus",
         "--shunt-resistance-ohm", "100", "--max-shunt-residual-v", "0.001")
ROWS = (("2", "101.2", "101000"), ("-2", "101.799", "102000"), ("0", "101", "101000"))


class ShuntClosureTests(unittest.TestCase):
    def run_case(self, root, rows=ROWS, options=FLAGS, unit="mV", size="3", extent=True):
        source, output = (Path(root) / name for name in ("data.txt", "result.csv"))
        source.write_text(
            f"Dimension1,3,3,3,{size},4\nData Name,Terminal,I,SensePlus,SenseMinus,Aux\n"
            f"Data Unit,V,mA,V,{unit},\n"
            + "".join(f"Data Value,0.1,{current},{high},{low},\n" for current, high, low in rows)
            + "Data Value,,,,,tail\n", encoding="utf-16")
        result = subprocess.run(
            [sys.executable, str(TOOL), str(source), str(output), "--delimiter", "comma",
             "--voltage", "Terminal", "--current", "I",
             *(("--require-declared-extent",) if extent else ()), *options],
            capture_output=True, timeout=10)
        return result, output

    def test_exact_signed_boundary_mixed_units_and_unchanged_export(self):
        with tempfile.TemporaryDirectory() as root:
            actual, out = self.run_case(root, options=())
            self.assertEqual(actual.returncode, 0, actual.stderr)
            baseline = out.read_bytes()
            out.unlink()
            audited, out = self.run_case(root)
            self.assertEqual(audited.returncode, 0, audited.stderr)
            self.assertEqual(out.read_bytes(), baseline)
            self.assertNotIn(b"SensePlus", baseline)
            self.assertEqual(len(baseline.splitlines()), 4)

    def test_reject_one_subdecimal_beyond_boundary_without_replacing_output(self):
        broken = (ROWS[0], ("-2", "101.79899999999999999999999999999", "102000"), ROWS[2])
        with tempfile.TemporaryDirectory() as root:
            out = Path(root) / "result.csv"
            out.write_bytes(b"previous exported evidence\n")
            result, _ = self.run_case(root, rows=broken)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn(b"line 5: measured shunt residual", result.stderr)
            self.assertEqual(out.read_bytes(), b"previous exported evidence\n")
            out.unlink()
            baseline, _ = self.run_case(root, rows=broken, options=())
            self.assertEqual(baseline.returncode, 0, baseline.stderr)

    def test_wiring_missing_unit_extent_and_option_regressions(self):
        cases = (
            (FLAGS, ("2", "101.799", "102000"), "mV", "3", True, b"measured shunt residual"),
            (FLAGS, ("-2", "101.799", ""), "mV", "3", True, b"SenseMinus: missing measured value"),
            (FLAGS, ("", "101.799", "102000"), "mV", "3", True, b"I: missing measured value"),
            (FLAGS, ROWS[1], "mA", "3", True, b"Data Unit for 'SenseMinus'"),
            (FLAGS, ROWS[1], "mV", "4", True, b"declares Dimension1 4"),
            (FLAGS, ROWS[1], "mV", "3", False, b"shunt closure requires"),
            (FLAGS[:2], ROWS[1], "mV", "3", True, b"shunt closure requires"),
            (FLAGS[:4] + ("--shunt-resistance-ohm", "0") + FLAGS[6:],
             ROWS[1], "mV", "3", True, b"must be strictly positive"),
            (FLAGS[:-2] + ("--max-shunt-residual-v=-0.01",),
             ROWS[1], "mV", "3", True, b"must be nonnegative"),
            (("--shunt-high", "Terminal") + FLAGS[2:],
             ROWS[1], "mV", "3", True, b"different columns"),
        )
        for options, row, unit, size, extent, expected in cases:
            with self.subTest(options=options, row=row, unit=unit, size=size, extent=extent), \
                    tempfile.TemporaryDirectory() as root:
                result, out = self.run_case(root, (ROWS[0], row, ROWS[2]), options, unit, size, extent)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn(expected, result.stderr)
                self.assertFalse(out.exists())

    def test_resistance_interval_requires_one_shared_value_and_accepts_exact_touch(self):
        options = FLAGS[:4] + ("--shunt-resistance-lower-ohm", "90",
                               "--shunt-resistance-upper-ohm", "110") + FLAGS[6:]
        first = ("2", "101.200", "101000")
        touch = ("-2", "101.798", "102000")
        split = ("-2", "101.79799999999999999999999999999", "102000")
        with tempfile.TemporaryDirectory() as root:
            passed, out = self.run_case(root, (first, touch, ROWS[2]), options)
            self.assertEqual(passed.returncode, 0, passed.stderr)
            baseline = out.read_bytes()
            failed, _ = self.run_case(root, (first, split, ROWS[2]), options)
            self.assertEqual(failed.returncode, 2)
            self.assertIn(b"line 5: no shared shunt resistance", failed.stderr)
            self.assertEqual(out.read_bytes(), baseline)
            out.unlink()
            individual, _ = self.run_case(root, (split, split, ROWS[2]), options)
            self.assertEqual(individual.returncode, 0, individual.stderr)

    def test_interval_zero_current_and_option_validation(self):
        bounds = ("--shunt-resistance-lower-ohm", "100", "--shunt-resistance-upper-ohm", "100")
        options = FLAGS[:4] + bounds + FLAGS[6:]
        with tempfile.TemporaryDirectory() as root:
            good, _ = self.run_case(root, (ROWS[0], ROWS[1], ("0", "101.001", "101000")), options)
            self.assertEqual(good.returncode, 0, good.stderr)
            bad, _ = self.run_case(root, (ROWS[0], ROWS[1], ("0", "101.00101", "101000")), options)
            self.assertEqual(bad.returncode, 2)
            self.assertIn(b"line 6: no shared shunt resistance", bad.stderr)
            for flags, msg in (
                    (FLAGS + bounds, b"supply both"),
                    (FLAGS[:4] + bounds[:2] + FLAGS[6:], b"supply both"),
                    (FLAGS[:4] + bounds[:3] + ("99",) + FLAGS[6:], b"cannot exceed"),
                    (FLAGS[:4] + (bounds[0], "0") + bounds[2:] + FLAGS[6:], b"strictly positive")):
                with self.subTest(flags=flags):
                    invalid, _ = self.run_case(root, options=flags)
                    self.assertEqual(invalid.returncode, 2)
                    self.assertIn(msg, invalid.stderr)
