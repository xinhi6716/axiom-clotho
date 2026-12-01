import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

TOOL = Path(__file__).resolve().parents[1] / "tools/check_sweep_coverage.py"


class SweepPlanPinTests(unittest.TestCase):
    def test_shortened_roster_changes_eligibility_but_cannot_reuse_original_pin(self):
        with tempfile.TemporaryDirectory() as folder:
            plan = Path(folder) / "plan.csv"
            samples = Path(folder) / "samples.csv"
            header = b"\xef\xbb\xbfsub_sweep_id,expected_points,termination\r\n"
            first = b"first,1,completed\r\n"
            frozen = header + first + b"not_captured,1,completed\r\n"
            samples.write_bytes(b"sub_sweep_id,ordinal,current_status,current_A\nfirst,1,observed,.2\n")
            plan.write_bytes(frozen)
            digest = hashlib.sha256(frozen).hexdigest()
            cmd = [sys.executable, str(TOOL), str(plan), str(samples), "--require-complete"]
            def run(*args):
                return subprocess.run(cmd + list(args), text=True, capture_output=True, timeout=10)
            r = run("--plan-sha256", digest)
            self.assertEqual(r.returncode, 1, r.stderr)
            self.assertEqual(json.loads(r.stdout)["plan_sha256"], digest)
            plan.write_bytes(header + first)
            r = run()
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertNotIn("plan_sha256", json.loads(r.stdout))
            for candidate, diagnostic in ((digest, "mismatch"), (digest.upper(), "lowercase")):
                r = run("--plan-sha256", candidate)
                self.assertEqual((r.returncode, r.stdout), (2, ""))
                self.assertIn(diagnostic, r.stderr)
