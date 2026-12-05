import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_prediction_only_roster import RECEIPT_FORMAT, ROSTER_FORMAT, audit


PIN = "a" * 64
CLI = Path(__file__).resolve().parents[1] / "tools" / "audit_prediction_only_roster.py"


def plan(*groups):
    return {"format": ROSTER_FORMAT,
            "groups": [{"group_id": g, "row_ids": list(rows)} for g, rows in groups]}


def receipt(*batches, pin=PIN):
    return {"format": RECEIPT_FORMAT, "roster_sha256": pin,
            "batches": [{"batch_id": b, "row_ids": list(rows)} for b, rows in batches]}


class PredictionRosterTest(unittest.TestCase):
    def setUp(self):
        self.roster = plan(("01", ["slot1", "unobserved"]), ("001", ["slot3"]))

    def test_complete_permuted_and_group_preserving_calls(self):
        for batches in (
            receipt(("b", ["unobserved", "slot3", "slot1"])),
            receipt(("c", ["slot3"]), ("b", ["unobserved", "slot1"])),
        ):
            result = audit(self.roster, batches, PIN)
            self.assertEqual(result["status"], "COMPLETE")
            self.assertEqual(result["planned_groups"], 2)
            self.assertEqual(result["planned_rows"], 3)

    def test_equal_counts_wrong_membership(self):
        result = audit(self.roster, receipt(("b", ["slot1", "slot3", "impostor"])), PIN)
        self.assertEqual(result["status"], "HOLD")
        self.assertEqual(result["submitted_rows"], result["planned_rows"])
        self.assertEqual(result["missing_row_ids"], ["unobserved"])
        self.assertEqual(result["unexpected_row_ids"], ["impostor"])

    def test_exact_membership_split_across_calls(self):
        result = audit(self.roster, receipt(("b", ["slot1", "slot3"]), ("c", ["unobserved"])), PIN)
        self.assertEqual(result["status"], "HOLD")
        self.assertEqual(result["missing_row_ids"], [])
        self.assertEqual(result["split_group_ids"], ["01"])

    def test_duplicate_and_wholly_missing_submissions(self):
        result = audit(self.roster, receipt(("b", ["slot1", "slot3", "slot1"])), PIN)
        self.assertEqual(result["duplicate_row_ids"], ["slot1"])
        self.assertEqual(result["missing_row_ids"], ["unobserved"])
        self.assertEqual(audit(self.roster, receipt(), PIN)["status"], "HOLD")

    def test_malformed_roster_or_receipt_is_not_hold(self):
        for p, r in (
            (plan(("A", ["row1"]), ("B", ["row1"])), receipt()),
            (plan(("A", ["row1"]), ("A", ["row2"])), receipt()),
            (self.roster, receipt(("b", ["slot1"]), ("b", ["slot3"]))),
            (self.roster, receipt(("b", []))),
            (self.roster, receipt(("b", [True]))),
            (dict(self.roster, targets=[]), receipt()),
            (self.roster, dict(receipt(), predictions=[])),
            (self.roster, receipt(pin="b" * 64)),
        ):
            with self.subTest(p=p, r=r), self.assertRaises(ValueError):
                audit(p, r, PIN)

    def test_cli_pins_formats_and_distinguishes_hold_from_invalid(self):
        with tempfile.TemporaryDirectory() as td:
            p, r = Path(td) / "plan.json", Path(td) / "receipt.json"
            p.write_text(json.dumps(self.roster), encoding="utf-8")
            pdig = hashlib.sha256(p.read_bytes()).hexdigest()

            def run(spec, bad_pin=False):
                r.write_text(spec, encoding="utf-8")
                rdig = hashlib.sha256(r.read_bytes()).hexdigest()
                return subprocess.run([
                    sys.executable, str(CLI), str(p), str(r),
                    "--expected-roster-sha256", pdig,
                    "--expected-receipt-sha256", PIN if bad_pin else rdig,
                ], capture_output=True, text=True, check=False)

            result = run(json.dumps(receipt(("b", ["slot1", "unobserved", "slot3"]), pin=pdig)))
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)["roster_sha256"], pdig)
            result = run(json.dumps(receipt(pin=pdig)))
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertEqual(len(json.loads(result.stdout)["missing_row_ids"]), 3)
            self.assertEqual(run(json.dumps(receipt(pin=pdig)), bad_pin=True).returncode, 2)
            self.assertEqual(run(json.dumps(receipt(pin=pdig))[:-1] + ', "batches":[]}').returncode, 2)


if __name__ == "__main__":
    unittest.main()
