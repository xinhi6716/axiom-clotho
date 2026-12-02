"""Check actual inverse-path fixture launch and fail-closed parsing."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

TOOL = Path(__file__).resolve().parents[1] / "tools" / "check_inverse_iv_path.py"
sys.path.insert(0, str(TOOL.parent))
from check_inverse_iv_path import CURRENTS, parse_result  # noqa: E402


class InversePathTest(unittest.TestCase):
    def test_parser_requires_measured_and_commanded_current_coordinates(self):
        with TemporaryDirectory() as d:
            f = Path(d) / "result.txt"
            header = " i-sweep i(Vsense) v(t) v(d)\n"
            values = [f"{i:g} {i:g} 0.3 0.1" for i in CURRENTS]
            f.write_text(header + "\n".join(values) + "\n", encoding="ascii")
            self.assertEqual(parse_result(f), ([.3]*3, [.1]*3))
            for bad in ("5e-5 5.1e-5 0.3 0.1", "4.9e-5 5e-5 0.3 0.1", "5e-5 5e-5 nan 0.1"):
                f.write_text(header + "\n".join([values[0], bad, values[2]]) + "\n", encoding="ascii")
                with self.assertRaises(ValueError):
                    parse_result(f)
            f.write_text(header + "\n".join([values[1], values[0], values[2]]) + "\n", encoding="ascii")
            with self.assertRaisesRegex(ValueError, "unmatched"):
                parse_result(f)

    @unittest.skipUnless(shutil.which("ngspice"), "requires ngspice")
    def test_real_ngspice_distinguishes_affine_and_quadratic_paths(self):
        r = subprocess.run([sys.executable, str(TOOL)], capture_output=True, text=True, timeout=90)
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        report = json.loads(r.stdout)
        self.assertTrue(report["synthetic"])
        self.assertTrue(report["quadratic_detected"])
        self.assertAlmostEqual(report["affine_contrast_shift_v"], 0, places=12)
        self.assertAlmostEqual(report["quadratic_contrast_shift_v"], .00625, places=12)
        self.assertAlmostEqual(report["cases"]["short"]["terminal_contrast_v"], -.006543002404, places=12)
        self.assertTrue(all(case["points_passed"] for case in report["cases"].values()))
