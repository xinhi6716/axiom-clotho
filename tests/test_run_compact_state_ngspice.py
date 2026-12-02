"""Exercise native fixed-deck separation and normalized ngspice column ordering."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import json

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from run_compact_state_ngspice import netlist, transcode  # noqa: E402


class NativeCompactFixtureTest(unittest.TestCase):
    def test_deck_excludes_state_branch_from_current(self):
        deck = netlist(2e-6)
        self.assertIn("Eport d 0 p 0 1", deck)
        self.assertIn("Bdevice d 0", deck)
        self.assertIn("let idev = -i(eport)", deck)
        self.assertNotIn(" UIC", deck.upper())
        self.assertNotIn(" INTERP", deck.upper())
        self.assertIn(".tran 5u 0.00303 0 2e-06", deck)

    def test_preserve_tokens_and_reject_bad_wrdata_header_or_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            src, dst = work / "native.txt", work / "out.csv"
            src.write_text("time  v(d)  v(x)  idev\n"
                           "3.02999999999999971e-3  +1.00  0.2  -1e-9\n")
            transcode(src, dst)
            self.assertEqual(dst.read_text().splitlines()[1],
                             "3.02999999999999971e-3,+1.00,0.2,-1e-9")
            for raw in ("time v(x) v(d) idev\n",
                        "time v(d) time v(x) time idev\n",
                        "time v(d) v(x) idev\n0 1 2\n"):
                src.write_text(raw)
                with self.subTest(raw=raw), self.assertRaises(ValueError):
                    transcode(src, dst)

    def test_missing_executable_does_not_fall_back(self):
        proc = subprocess.run([sys.executable, str(ROOT / "tools/run_compact_state_ngspice.py"),
                               "--ngspice", "/nonexistent/ngspice"], capture_output=True,
                              text=True)
        self.assertEqual(proc.returncode, 2)
        self.assertIn("binary not found", proc.stderr)
        self.assertEqual(proc.stdout, "")

    @unittest.skipUnless(shutil.which("ngspice"), "optional ngspice executable not on PATH")
    def test_actual_native_cli(self):
        proc = subprocess.run([sys.executable, str(ROOT / "tools/run_compact_state_ngspice.py")],
                              capture_output=True, text=True, timeout=120)
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        out = json.loads(proc.stdout)
        self.assertEqual(out["backend"], "native-ngspice-rc")
        self.assertEqual(len(out["cases"]), 3)
        for trial in out["cases"]:
            self.assertGreater(trial["samples"], 600)
            self.assertTrue(trial["passed"])
