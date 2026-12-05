import hashlib
from itertools import permutations
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_frozen_inference_order import audit

PLAN = {"format": "prediction-roster-v1", "groups": [
    {"group_id": "A", "row_ids": ["negative-A", "anchor-A", "positive-A"]},
    {"group_id": "B", "row_ids": ["early-B", "late-B"]},
]}
PRAW = json.dumps(PLAN).encode()
PIN = hashlib.sha256(PRAW).hexdigest()
ORDERED = ["negative-A", "early-B", "anchor-A", "late-B", "positive-A"]


def receipt(*batches):
    return {"format": "inference-calls-v1", "roster_sha256": PIN, "batches": [
        {"batch_id": f"B{i}", "row_ids": list(rows)} for i, rows in enumerate(batches)]}


class FrozenInferenceOrderTest(unittest.TestCase):
    def test_all_permutations_of_same_members(self):
        passed = 0
        for rows in permutations(ORDERED):
            result = audit(PLAN, receipt(rows), PIN)
            expect = (rows.index("negative-A") < rows.index("anchor-A") < rows.index("positive-A")
                      and rows.index("early-B") < rows.index("late-B"))
            self.assertEqual(result["status"], "MATCH" if expect else "HOLD")
            self.assertEqual(result["membership"]["status"], "COMPLETE")
            passed += expect
        self.assertEqual(passed, 10)

    def test_reversed_group_has_exact_position_witness(self):
        rows = ["early-B", "positive-A", "anchor-A", "late-B", "negative-A"]
        result = audit(PLAN, receipt(rows), PIN)
        self.assertEqual(result["order_uncheckable_group_ids"], [])
        self.assertEqual(result["order_mismatches"], [{
            "group_id": "A", "batch_id": "B0", "first_mismatch_group_slot_1based": 1,
            "actual_call_row_1based": 2, "expected_row_id": "negative-A",
            "actual_row_id": "positive-A",
        }])

    def test_split_and_missing_and_duplicate_not_misnamed_reordering(self):
        a, b = (v["row_ids"] for v in PLAN["groups"])
        self.assertEqual(audit(PLAN, receipt(b, a), PIN)["status"], "MATCH")
        for actual in (receipt(a[:1], a[1:] + b), receipt(a[:2] + [a[0]] + b), receipt(b)):
            result = audit(PLAN, actual, PIN)
            self.assertEqual(result["status"], "HOLD")
            self.assertEqual(result["order_uncheckable_group_ids"], ["A"])
            self.assertEqual(result["order_mismatches"], [])
        result = audit(PLAN, receipt(ORDERED + ["foreign"]), PIN)
        self.assertEqual(result["status"], "HOLD")
        self.assertEqual(result["membership"]["unexpected_row_ids"], ["foreign"])

    def test_pinned_cli_match_hold_and_invalid(self):
        with tempfile.TemporaryDirectory() as d:
            p, r = Path(d, "plan.json"), Path(d, "receipt.json")
            p.write_bytes(PRAW)
            cmd = [sys.executable, "-m", "tools.audit_frozen_inference_order", str(p), str(r),
                   "--expected-roster-sha256", PIN, "--expected-receipt-sha256"]
            for rows, expected in ((ORDERED, 0), (ORDERED[::-1], 1)):
                raw = json.dumps(receipt(rows)).encode()
                r.write_bytes(raw)
                actual = subprocess.run(cmd + [hashlib.sha256(raw).hexdigest()], capture_output=True)
                self.assertEqual(actual.returncode, expected, actual.stderr)
            bad = subprocess.run(cmd + ["a" * 64], capture_output=True)
            self.assertEqual(bad.returncode, 2)
            self.assertFalse(bad.stdout)


if __name__ == "__main__":
    unittest.main()
