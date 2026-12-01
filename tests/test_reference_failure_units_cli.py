"""CLI regressions for hash-pinned certificate failure units."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

CLI = Path(__file__).resolve().parents[1] / "tools/audit_calibration_reference_support.py"
GROUPED = b"reference,failure_unit,offset_lower,offset_upper\n"
LEGACY = b"reference,offset_lower,offset_upper\n"


class ReferenceFailureUnitTests(unittest.TestCase):
    def invoke(self, data, budget, *, grouped=True, digest=None):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "references.csv"
            path.write_bytes(data)
            args = [sys.executable, str(CLI), "--references", str(path), "--references-sha256",
                    digest or hashlib.sha256(data).hexdigest(), "--offset-low", "-3",
                    "--offset-high", "3", "--max-invalid", str(budget)]
            if grouped:
                args.append("--grouped-fault-units")
            return subprocess.run(args, text=True, capture_output=True, timeout=10)

    def report(self, *args, **kwargs):
        completed = self.invoke(*args, **kwargs)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        return json.loads(completed.stdout)

    def test_shared_replicates_do_not_outvote_other_fault_units(self):
        data = GROUPED + b"a,p,-2,-1\nb,p,-2,-1\nc,q,1,2\n"
        report = self.report(data, 1)
        self.assertEqual(report["offset_support_exact"], [["-2", "-1"], ["1", "2"]])
        self.assertEqual(report["fault_count_unit"], "failure_unit")
        self.assertEqual(report["failure_unit_count"], 2)
        self.assertEqual(report["reference_count"], 3)
        self.assertEqual(report["required_failure_unit_count"], 1)
        legacy = self.report(LEGACY + b"a,-2,-1\nb,-2,-1\nc,1,2\n", 1, grouped=False)
        self.assertEqual(legacy["offset_support_exact"], [["-2", "-1"]])
        self.assertEqual(legacy["required_reference_count"], 2)
        self.assertNotIn("fault_count_unit", legacy)

    def test_any_violation_consumes_one_unit_and_touching_bounds_are_closed(self):
        data = GROUPED + b"a,p,-2,0\nb,p,0,1\nc,q,1,2\n"
        self.assertEqual(self.report(data, 1)["offset_support_exact"], [["0", "0"], ["1", "2"]])
        conflict = data.replace(b"b,p,0,1", b"b,p,1,1")
        self.assertEqual(self.report(conflict, 0)["status"], "EMPTY_REFERENCE_SUPPORT")
        result = self.report(conflict, 1)
        self.assertEqual(result["offset_support_exact"], [["1", "2"]])
        self.assertEqual(result["internally_inconsistent_failure_unit_count"], 1)
        all_conflict = conflict + b"d,q,0,0\n"
        self.assertEqual(self.report(all_conflict, 2)["offset_support_exact"], [["-3", "3"]])

    def test_grouping_is_explicit_frozen_and_validated(self):
        data = GROUPED + b"a,p,-2,-1\nb,p,-2,-1\n"
        for result, clue in (
            (self.invoke(data, 1, grouped=False), "expected header"),
            (self.invoke(data.replace(b"b,p", b"b,q"), 1,
                         digest=hashlib.sha256(data).hexdigest()), "SHA-256 mismatch"),
            (self.invoke(data, 2), "failure unit count"),
            (self.invoke(data.replace(b"b,p", b"b,"), 0), "invalid failure unit ID"),
            (self.invoke(data.replace(b"b,p", b"a,q"), 0), "duplicate reference ID"),
        ):
            self.assertEqual((result.returncode, result.stdout), (2, ""))
            self.assertIn(clue, result.stderr)
