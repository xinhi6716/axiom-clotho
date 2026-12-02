"""Real CLI coverage checks for physically grouped frozen reference limits."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "tools/audit_device_shared_offset.py"
REFS = (b"reference,failure_unit,offset_lower,offset_upper\n"
        b"left_a,L,-2,-1\nleft_b,L,-2,0\nright,R,1,1\n"
        b"bad_a,B,-1,0\nbad_b,B,1,2\n")


class GroupedCoverageTests(unittest.TestCase):
    def run_case(self, *args):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            roster = (b"device,slot,prediction\nA,1,-1.875\nA,2,-1.875\n"
                      b"B,1,-1.125\nC,1,1\nHULL,1,0\n")
            (root / "pred.csv").write_bytes(roster)
            (root / "read.csv").write_text("device,slot,reading\nA,1,0\nA,2,0\n"
                                           "B,1,0\nC,1,0\nHULL,1,0\n")
            (root / "refs.csv").write_bytes(REFS)
            cmd = [sys.executable, str(SCRIPT), "pred.csv", "read.csv",
                   "--roster-sha256", hashlib.sha256(roster).hexdigest(),
                   "--radius", "0.125", "--witness-devices"]
            substitutions = {"<sha>": hashlib.sha256(REFS).hexdigest()}
            return subprocess.run(cmd + [substitutions.get(x, x) for x in args],
                                  cwd=root, capture_output=True, text=True, timeout=20)

    def test_open_cell_and_singleton_with_inconsistent_physical_unit(self):
        got = self.run_case("--offset-low", "-2", "--offset-high", "2",
                            "--references", "refs.csv", "--references-sha256", "<sha>",
                            "--max-invalid", "2", "--grouped-fault-units")
        self.assertEqual(got.returncode, 0, got.stderr)
        out = json.loads(got.stdout)
        self.assertEqual(out["offset_support_exact"], [["-2", "-1"], ["1", "1"]])
        self.assertEqual(out["covered_device_count_bounds"], [0, 1])
        self.assertEqual(out["witness_offsets_exact"], ["-3/2", "-2"])
        self.assertEqual(out["witness_devices"]["upper_covered_for_some_allowed_residuals"], ["A"])
        self.assertEqual(out["fault_count_unit"], "failure_unit")
        self.assertEqual(out["failure_unit_count"], 3)
        self.assertEqual(out["internally_inconsistent_failure_unit_count"], 1)
        self.assertEqual(out["max_invalid_failure_units"], 2)
        self.assertNotIn("max_invalid_references", out)

    def test_rejects_empty_budget_wrong_mode_and_unpinned_grouping(self):
        scalar = ("--offset-low", "-2", "--offset-high", "2")
        pinned = ("--references", "refs.csv", "--references-sha256", "<sha>")
        grouped = ("--grouped-fault-units",)
        cases = [
            (scalar + pinned + ("--max-invalid", "1") + grouped, "empty"),
            (scalar + pinned + ("--max-invalid", "4") + grouped, "failure unit count"),
            (scalar + pinned + ("--max-invalid", "2"), "expected header"),
            (scalar + grouped, "require scalar"),
            (pinned + grouped + ("--max-invalid", "2", "--epochs", "absent.csv",
                                 "--epochs-sha256", "0" * 64), "require scalar"),
            (scalar + grouped + ("--references", "refs.csv", "--references-sha256", "0"*64,
                                 "--max-invalid", "2"), "SHA-256"),
        ]
        for args, phrase in cases:
            with self.subTest(args=args):
                got = self.run_case(*args)
                self.assertEqual((got.returncode, got.stdout), (2, ""), got.stderr)
                self.assertIn(phrase, got.stderr)
