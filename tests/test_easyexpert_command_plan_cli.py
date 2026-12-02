import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


TOOL = Path(__file__).resolve().parents[1] / "tools/normalize_easyexpert_iv.py"
PLAN = b"index,planned_command_V\n0,-0.125\n1,0\n2,-0.125\n"


class CommandPlanTest(unittest.TestCase):
    def invoke(self, root, *, reading="0", planned=PLAN, tolerance="0",
               pinned=PLAN, flags=True, strict=True):
        name, output, plan = (root / n for n in ("source.txt", "output.csv", "plan.csv"))
        name.write_text(
            "Data Name,V,I,Force,T\nData Unit,mV,uA,mV,ms\nDimension1,3,3,3,3\n"
            f"Data Value,-125,1,-125,0\nData Value,{reading},1,{reading},1\n"
            "Data Value,-125,1,-125,2\n",
            encoding="utf-8",
        )
        plan.write_bytes(planned)
        args = [sys.executable, str(TOOL), str(name), str(output),
                "--voltage", "V", "--current", "I", "--delimiter", "comma",
                "--commanded-voltage", "Force", "--time-channel", "T"]
        if reading:
            # Demonstrate that local agreement alone accepts a jointly shifted point.
            args += ["--max-terminal-deviation-v", "0"]
        if strict:
            args += ["--require-declared-extent"]
        if flags:
            args += ["--command-plan", str(plan),
                     "--command-plan-sha256", hashlib.sha256(pinned).hexdigest(),
                     "--max-command-plan-error-v", tolerance]
        return subprocess.run(args, capture_output=True, timeout=10), output

    def assert_rejected(self, result, output, message):
        self.assertEqual((result.returncode, result.stdout), (2, b""))
        self.assertIn(message, result.stderr)
        self.assertFalse(output.exists())

    def test_agreement_can_hide_wrong_interior_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            result, out = self.invoke(base, reading="5", flags=False)
            self.assertEqual(result.returncode, 0, result.stderr)
            out.unlink()
            result, out = self.invoke(base, reading="5")
            self.assert_rejected(result, out, b"voltage at index 1 exceeds")

    def test_exact_inclusive_tolerance_and_no_output_schema_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            result, out = self.invoke(base, reading="-5", flags=False)
            self.assertEqual(result.returncode, 0, result.stderr)
            baseline = out.read_bytes()
            out.unlink()
            result, out = self.invoke(base, reading="-5", tolerance=".005")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(out.read_bytes(), baseline)
            out.unlink()
            result, out = self.invoke(base, reading="-5", tolerance=".004999999999999999999")
            self.assert_rejected(result, out, b"voltage at index 1 exceeds")

    def test_changed_bytes_reject_even_when_numeric_values_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            result, out = self.invoke(Path(tmp), planned=PLAN.replace(b"\n", b"\r\n"))
            self.assert_rejected(result, out, b"command plan: source SHA-256 mismatch")

    def test_pinned_but_malformed_plan_is_not_admitted(self):
        for planned, message in (
            (b"index,planned_command_mV\n", b"expected exact header"),
            (PLAN.replace(b"1,0", b"0,0"), b"expected exact zero-based index 1"),
            (PLAN.replace(b"1,0\n", b""), b"expected exact zero-based index 1"),
            (PLAN.replace(b"1,0", b"1,"), b"missing planned command"),
            (PLAN.replace(b"1,0", b"1,nan"), b"expected a finite decimal number"),
            (PLAN + b"3,0\n", b"more than 3"),
            (PLAN.rsplit(b"2,", 1)[0], b"expected 3 rows, got 2"),
        ):
            with self.subTest(planned=planned), tempfile.TemporaryDirectory() as tmp:
                result, out = self.invoke(Path(tmp), planned=planned, pinned=planned)
                self.assert_rejected(result, out, message)

    def test_missing_observation_and_missing_extent_both_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            result, out = self.invoke(Path(tmp), reading="")
            self.assert_rejected(result, out, b"missing exported command voltage")
            result, out = self.invoke(Path(tmp), strict=False)
            self.assert_rejected(result, out, b"--require-declared-extent")
