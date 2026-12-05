from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_frozen_anchor_batch_invariance import audit


PLAN = {"anchors": ["001", "01"], "absolute_tolerance": "1e-24"}


def rows(*predictions):
    return [{"anchor_id": anchor, "prediction": value}
            for anchor, value in zip(PLAN["anchors"], predictions)]


RECEIPT = {
    "singleton": rows("1", "1"),
    "full_planned": list(reversed(rows("1.000000000000000000000001", "0.999999999999999999999999"))),
    "group_preserving": rows("1", "1"),
}


class AnchorAudit(unittest.TestCase):
    def test_exact_decimal_boundary_and_id_join(self):
        out = audit(PLAN, RECEIPT)
        self.assertEqual(out["status"], "PASS")
        step = "1/1000000000000000000000000"
        self.assertEqual(out["comparisons"]["full_planned"],
                         {"compared_anchors": 2, "min_signed_delta": "-" + step,
                          "max_signed_delta": step, "max_absolute_delta": step})

    def test_above_tolerance_from_signed_drift(self):
        rec = deepcopy(RECEIPT)
        rec["group_preserving"] = rows("0.9999999999999999999999989", "1")
        out = audit(PLAN, rec)
        self.assertEqual(out["status"], "HOLD")
        self.assertEqual(out["violations"][0]["signed_delta"], "-11/10000000000000000000000000")
        self.assertEqual(out["violations"][0]["anchor_id"], "001")

    def test_null_absent_invalid_and_unplanned_are_not_agreement(self):
        rec = {"singleton": rows(None, "NaN"), "full_planned": rows("1"),
               "group_preserving": [{"anchor_id": "1", "prediction": "1"}]}
        out = audit(PLAN, rec)
        self.assertEqual(out["status"], "HOLD")
        self.assertEqual(len(out["missing"]), 4)
        self.assertEqual(len(out["invalid"]), 1)
        self.assertEqual(len(out["unplanned"]), 1)
        self.assertEqual(out["comparisons"]["full_planned"]["compared_anchors"], 0)
        self.assertIsNone(out["comparisons"]["full_planned"]["max_absolute_delta"])

    def test_duplicate_and_changed_schema_rejected(self):
        rec = deepcopy(RECEIPT)
        rec["singleton"] += rows("1")
        with self.assertRaises(ValueError):
            audit(PLAN, rec)
        rec = deepcopy(RECEIPT)
        rec["singleton"][0]["target"] = 1
        with self.assertRaises(ValueError):
            audit(PLAN, rec)
        with self.assertRaises(ValueError):
            audit({**PLAN, "absolute_tolerance": "-1"}, RECEIPT)

    def test_cli_pin_and_hold(self):
        with tempfile.TemporaryDirectory() as d:
            plan, receipt = [Path(d) / n for n in ("plan.json", "receipt.json")]
            plan.write_text(json.dumps(PLAN))
            receipt.write_text(json.dumps({**RECEIPT, "singleton": []}))
            cmd = [sys.executable, "-m", "tools.audit_frozen_anchor_batch_invariance",
                   str(plan), str(receipt), "--plan-sha256", sha256(plan.read_bytes()).hexdigest(),
                   "--receipt-sha256", sha256(receipt.read_bytes()).hexdigest()]
            held = subprocess.run(cmd, capture_output=True)
            self.assertEqual(held.returncode, 1)
            self.assertEqual(json.loads(held.stdout)["status"], "HOLD")
            receipt.write_bytes(receipt.read_bytes() + b" ")
            self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 2)


if __name__ == "__main__":
    unittest.main()
