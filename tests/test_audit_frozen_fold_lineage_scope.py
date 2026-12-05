import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tools.audit_frozen_fold_lineage_scope import audit


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encoded(obj):
    return json.dumps(obj, sort_keys=True).encode()


class TestPairedFoldOwnerExposure(unittest.TestCase):
    def setUp(self):
        self.plan = {"arms": ["A", "B"], "rows": []}
        for fold in ["f1", "f2"]:
            for role, row, device, exposure in [
                ("TRAIN", "r1", "D1", "low"), ("TEST", "r2", "D2", "high")
            ]:
                self.plan["rows"].append(dict(fold_id=fold, role=role, row_id=row,
                                               device_id=device, exposure_id=exposure))
        self.rows = [dict(row, arm_id=arm) for arm in self.plan["arms"] for row in self.plan["rows"]]

    def check(self):
        plan, receipt = encoded(self.plan), encoded({"rows": self.rows})
        return audit(plan, receipt, digest(plan), digest(receipt))

    def test_row_order_does_not_change_verdict(self):
        self.rows.reverse()
        result = self.check()
        self.assertEqual(result["status"], "MATCH")
        self.assertEqual(result["required_arm_rows"], 8)

    def test_equal_exposure_inventory_wrong_ownership(self):
        self.rows[0]["exposure_id"], self.rows[1]["exposure_id"] = "high", "low"
        result = self.check()
        self.assertEqual(result["status"], "CONTRADICTED")
        self.assertEqual([x["row_id"] for x in result["contradicted_fields"]], ["r2", "r1"])

    def test_unknown_or_missing_does_not_pass(self):
        self.rows[0]["device_id"] = None
        self.rows.pop()
        result = self.check()
        self.assertEqual(result["status"], "HOLD_INCOMPLETE")
        self.assertEqual(result["unresolved_fields"][0]["field"], "device_id")
        self.assertEqual(result["missing_arm_rows"][0]["arm_id"], "B")

    def test_changed_role_is_extra_and_missing_not_hold(self):
        self.rows[0]["role"] = "TEST"
        result = self.check()
        self.assertEqual(result["status"], "CONTRADICTED")
        self.assertEqual(result["extra_arm_rows"][0]["role"], "TEST")
        self.assertEqual(result["missing_arm_rows"][0]["role"], "TRAIN")

    def test_duplicate_role_alias_rejected(self):
        self.rows.append(dict(self.rows[0], role="TEST"))
        with self.assertRaisesRegex(ValueError, "more than once"):
            self.check()

    def test_outcome_fields_and_unresolved_plan_rejected(self):
        self.rows[0]["target"] = 0
        with self.assertRaisesRegex(ValueError, "fields"):
            self.check()
        del self.rows[0]["target"]
        self.plan["rows"][0]["device_id"] = "UNKNOWN"
        with self.assertRaisesRegex(ValueError, "resolved"):
            self.check()

    def test_pin_and_cli(self):
        p, r = encoded(self.plan), encoded({"rows": self.rows})
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            audit(p, r, digest(r), digest(r))
        tool = Path(__file__).resolve().parents[1] / "tools/audit_frozen_fold_lineage_scope.py"
        with tempfile.TemporaryDirectory() as temp:
            pp, rp = Path(temp) / "p.json", Path(temp) / "r.json"
            pp.write_bytes(p)
            rp.write_bytes(r)
            out = subprocess.run([sys.executable, str(tool), str(pp), str(rp),
                                  "--expected-plan-sha256", digest(p),
                                  "--expected-receipt-sha256", digest(r)],
                                 capture_output=True, text=True)
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertEqual(json.loads(out.stdout)["status"], "MATCH")
