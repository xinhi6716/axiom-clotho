from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.audit_frozen_transform_fit_scope import audit

FIT = {"fold_id": "f", "transform_id": "scaler", "mode": "TRAIN_FIT", "reference_sha256": None}
FIXED = {"fold_id": "f", "transform_id": "geometry", "mode": "FIXED_PHYSICAL", "reference_sha256": "a"*64}

PLAN = {"clock": "epoch-A", "folds": [
    {"fold_id": "f", "train_rows": ["001", "01", "reserve"], "held_rows": ["1"], "origin_tick": 5}
], "transforms": [{**FIT, "fit_rows": ["001", "01"]}, {**FIXED, "fit_rows": []}]}
RECEIPT = {"clock": "epoch-A", "transforms": [
    {**FIXED, "rows": []},
    {**FIT, "rows": [{"row_id": "01", "max_source_tick": 5}, {"row_id": "001", "max_source_tick": -20}]}
]}


class TransformFitScopeTest(unittest.TestCase):
    def setUp(self):
        self.plan = deepcopy(PLAN)
        self.receipt = deepcopy(RECEIPT)

    def witness(self, status, reasons):
        r = audit(self.plan, self.receipt)
        self.assertEqual(r["status"], status)
        self.assertCountEqual([w["reason"] for w in r["witnesses"]], reasons)
        return r["witnesses"]

    def test_positive_exact_origin_and_reordered_rows(self):
        self.witness("PASS", [])

    def test_equal_count_substituting_held_unlabeled_row(self):
        self.receipt["transforms"][1]["rows"][0]["row_id"] = "1"
        self.witness("CONTRADICTED", ["HELD_FIT_ROW", "MISSING_FIT_ROW"])

    def test_train_id_does_not_admit_future_max(self):
        self.receipt["transforms"][1]["rows"][0]["max_source_tick"] = 6
        w, = self.witness("CONTRADICTED", ["POST_ORIGIN_SOURCE"])
        self.assertEqual((w["max_source_tick"], w["origin_tick"], w["row_id"]), (6, 5, "01"))

    def test_missing_evidence_not_contradiction(self):
        self.receipt["transforms"].pop(0)
        self.receipt["transforms"][0]["rows"][0]["max_source_tick"] = None
        self.receipt["transforms"][0]["rows"].pop()
        self.witness("HOLD", ["MISSING_TRANSFORM", "UNKNOWN_SOURCE_HORIZON", "MISSING_FIT_ROW"])

    def test_fixed_reference_mismatch_and_fit_row(self):
        self.receipt["transforms"][0]["reference_sha256"] = "b"*64
        self.receipt["transforms"][0]["rows"] = [{"row_id": "reserve", "max_source_tick": 1}]
        self.witness("CONTRADICTED", ["WRONG_REFERENCE", "FIT_ROW_FOR_FIXED_REFERENCE"])

    def test_malformed_fold_and_clock(self):
        self.plan["folds"][0]["train_rows"].append("1")
        with self.assertRaises(ValueError):
            audit(self.plan, self.receipt)
        self.plan = deepcopy(PLAN)
        self.receipt["clock"] = "epoch-B"
        with self.assertRaises(ValueError):
            audit(self.plan, self.receipt)

    def test_cli_external_pins(self):
        with TemporaryDirectory() as root:
            p, r = (Path(root) / name for name in ("plan.json", "receipt.json"))
            p.write_text(json.dumps(self.plan), encoding="utf-8")
            r.write_text(json.dumps(self.receipt), encoding="utf-8")
            cmd = [sys.executable, "-m", "tools.audit_frozen_transform_fit_scope", str(p), str(r),
                   "--plan-sha256", sha256(p.read_bytes()).hexdigest(),
                   "--receipt-sha256", sha256(r.read_bytes()).hexdigest()]
            self.assertEqual(json.loads(subprocess.check_output(cmd))["status"], "PASS")
            r.write_bytes(r.read_bytes() + b" ")
            bad = subprocess.run(cmd, capture_output=True)
            self.assertEqual(bad.returncode, 2)
            self.assertIn(b"SHA-256 mismatch", bad.stderr)


if __name__ == "__main__":
    unittest.main()
