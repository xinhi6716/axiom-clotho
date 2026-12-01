"""Real CLI tests for disconnected common-offset certificate support."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "tools/audit_device_shared_offset.py"
REFS = b"reference,offset_lower,offset_upper\nleft,-2,-1\nright,1,1\n"


class SharedOffsetReferenceCliTests(unittest.TestCase):
    def run_case(self, predictions, *extra):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = ("device,slot,prediction\n"
                    + "".join(f"{device},1,{p}\n" for device, p in predictions)).encode()
            (root / "pred.csv").write_bytes(data)
            (root / "read.csv").write_text("device,slot,reading\n"
                                           + "".join(f"{device},1,0\n" for device, _ in predictions))
            (root / "refs.csv").write_bytes(REFS)
            command = [sys.executable, str(SCRIPT), "pred.csv", "read.csv",
                       "--roster-sha256", hashlib.sha256(data).hexdigest(), "--radius", "0.125",
                       "--offset-low", "-2", "--offset-high", "2", "--witness-devices"]
            expanded = [hashlib.sha256(REFS).hexdigest() if x == "<sha>" else x for x in extra]
            return subprocess.run(command + expanded, cwd=root, capture_output=True, text=True, timeout=20)

    def test_convex_hull_can_invent_covering_offset(self):
        predictions = [("gap", "0")]
        hull = self.run_case(predictions)
        result = self.run_case(predictions, "--references", "refs.csv", "--references-sha256",
                               "<sha>", "--max-invalid", "1")
        self.assertEqual((hull.returncode, result.returncode), (0, 0), result.stderr)
        legacy, sharp = map(json.loads, (hull.stdout, result.stdout))
        self.assertEqual(legacy["covered_device_count_bounds"], [0, 1])
        self.assertNotIn("offset_support_exact", legacy)
        self.assertEqual(sharp["covered_device_count_bounds"], [0, 0])
        self.assertEqual(sharp["offset_support_exact"], [["-2", "-1"], ["1", "1"]])
        self.assertEqual(sharp["references_sha256"], hashlib.sha256(REFS).hexdigest())

    def test_open_cell_and_isolated_point_are_both_examined(self):
        result = self.run_case([("left_a", "-1.875"), ("left_b", "-1.125"), ("point", "1")],
                               "--references", "refs.csv", "--references-sha256", "<sha>",
                               "--max-invalid", "1")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["coverage_bounds_exact"], ["0", "1/3"])
        self.assertEqual(report["witness_offsets_exact"][0], "-3/2")
        self.assertEqual(report["witness_devices"]["lower_covered_for_all_allowed_residuals"], [])
        result = self.run_case([("point", "1")], "--references", "refs.csv", "--references-sha256",
                               "<sha>", "--max-invalid", "1")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["witness_offsets_exact"][1], "1")
        self.assertEqual(report["witness_devices"]["upper_covered_for_some_allowed_residuals"], ["point"])

    def test_invalid_frozen_certificate_request_fails_closed(self):
        for args, phrase in (
            (["--references", "refs.csv"], "require scalar offsets and each other"),
            (["--references", "refs.csv", "--references-sha256", "0"*64, "--max-invalid", "1"], "SHA-256"),
            (["--references", "refs.csv", "--references-sha256", "<sha>", "--max-invalid", "0"], "empty"),
            (["--references", "refs.csv", "--references-sha256", "<sha>", "--max-invalid", "1",
              "--epochs", "missing.csv"], "require scalar offsets and each other"),
        ):
            with self.subTest(args=args):
                result = self.run_case([("gap", "0")], *args)
                self.assertEqual((result.returncode, result.stdout), (2, ""), result.stderr)
                self.assertIn(phrase, result.stderr)
