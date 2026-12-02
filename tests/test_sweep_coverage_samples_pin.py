import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

TOOL = Path(__file__).resolve().parents[1] / "tools/check_sweep_coverage.py"


class SweepSamplesPinTests(unittest.TestCase):
    def test_value_and_interleaving_edits_cannot_reuse_capture_pin(self):
        with tempfile.TemporaryDirectory() as folder:
            plan, samples = Path(folder) / "plan.csv", Path(folder) / "samples.csv"
            plan.write_bytes(b"sub_sweep_id,expected_points,termination\nx,2,completed\ny,1,completed\n")
            header = b"\xef\xbb\xbfsub_sweep_id,ordinal,current_status,current_A\r\n"
            x1 = b"x,1,observed,0\r\n"
            x2 = b"x,2,observed,.25\r\n"
            y1 = b"y,1,observed,1\r\n"
            captured = header + x1 + y1 + x2
            samples.write_bytes(captured)
            pd = hashlib.sha256(plan.read_bytes()).hexdigest()
            sd = hashlib.sha256(captured).hexdigest()
            cmd = [sys.executable, str(TOOL), str(plan), str(samples), "--require-complete",
                   "--acquisition-order", "--plan-sha256", pd]

            def run(*opts):
                return subprocess.run(cmd + list(opts), capture_output=True, text=True, timeout=10)

            r = run("--samples-sha256", sd)
            self.assertEqual(r.returncode, 0, r.stderr)
            report = json.loads(r.stdout)
            self.assertEqual(report.pop("samples_sha256"), sd)
            self.assertEqual(report["plan_sha256"], pd)
            for mutated in (captured.replace(b".25", b".35"), header + y1 + x1 + x2):
                with self.subTest(mutated=mutated):
                    samples.write_bytes(mutated)
                    ordinary = run()
                    self.assertEqual(ordinary.returncode, 0, ordinary.stderr)
                    self.assertEqual(json.loads(ordinary.stdout), report)
                    rejected = run("--samples-sha256", sd)
                    self.assertEqual((rejected.returncode, rejected.stdout), (2, ""))
                    self.assertIn("samples SHA-256 mismatch", rejected.stderr)
            samples.write_bytes(b"\xff")
            rejected = run("--samples-sha256", sd)
            self.assertEqual((rejected.returncode, rejected.stdout), (2, ""))
            self.assertIn("samples SHA-256 mismatch", rejected.stderr)
            invalid = run("--samples-sha256", "not-a-digest")
            self.assertEqual((invalid.returncode, invalid.stdout), (2, ""))
            self.assertIn("lowercase 64-digit samples SHA-256", invalid.stderr)
