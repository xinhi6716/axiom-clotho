import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_asof_prefix_replay import audit

BASE = {"pair_id": "anchor-01", "horizon_tick": 4, "prefix_sha256": "a" * 64,
        "context_sha256": "b" * 64, "model_sha256": "c" * 64, "transform_sha256": "d" * 64}
A, B = "1" * 64, "2" * 64
PLAN = {"pairs": [{**BASE, "suffix_a_sha256": A, "suffix_b_sha256": B, "atol": "0.125"}]}


def receipts(first, second):
    return {"rows": [{**BASE, "side": "a", "suffix_sha256": A, "prediction": first},
                     {**BASE, "side": "b", "suffix_sha256": B, "prediction": second}]}


class ReplayTest(unittest.TestCase):
    def test_same_prefix_under_different_future_envelopes(self):
        self.assertEqual(audit(PLAN, receipts(4, 4))["status"], "PASS")
        # Early N=4; using the later max 8 versus 16 gives distinct outputs 4 versus 8.
        r = audit(PLAN, receipts(4, 8))
        self.assertEqual(r["pairs"][0]["delta_b_minus_a"], "4")
        self.assertEqual(r["counts"]["DIFFERENT"], 1)

    def test_exact_boundary_and_receipt_reordering(self):
        r = receipts("1.25", "1.125")
        r["rows"].reverse()
        self.assertEqual(audit(PLAN, r)["status"], "PASS")
        self.assertEqual(audit(PLAN, r)["pairs"][0]["delta_b_minus_a"], "-1/8")
        self.assertEqual(audit(PLAN, receipts("1.25", "1.1249999999999999"))["status"], "HOLD")

    def test_mismatched_horizon_prefix_checkpoint_transform_or_suffix_is_not_a_result(self):
        for field, wrong in (("horizon_tick", 5), ("prefix_sha256", "e" * 64),
                             ("context_sha256", "e" * 64), ("model_sha256", "e" * 64),
                             ("transform_sha256", "e" * 64), ("suffix_sha256", A)):
            with self.subTest(field=field):
                r = receipts(4, 8)
                r["rows"][1][field] = wrong
                item = audit(PLAN, r)["pairs"][0]
                self.assertEqual(item["status"], "INCOMPARABLE")
                self.assertIsNone(item["delta_b_minus_a"])
                self.assertEqual(item["context_mismatches"], {"b": [field]})

    def test_missing_null_extra_and_duplicates(self):
        for r in (receipts(4, None), {"rows": receipts(4, 4)["rows"][:1]}):
            self.assertEqual(audit(PLAN, r)["counts"]["MISSING"], 1)
        r = receipts(4, 4)
        r["rows"].append({**r["rows"][0], "pair_id": "outside"})
        self.assertEqual(audit(PLAN, r)["status"], "HOLD")
        r["rows"].append(r["rows"][0])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            audit(PLAN, r)
        with self.assertRaisesRegex(ValueError, "distinct"):
            audit({"pairs": [{**PLAN["pairs"][0], "suffix_b_sha256": A}]}, receipts(4, 4))

    def test_cli_independent_byte_pins_and_exit_codes(self):
        with tempfile.TemporaryDirectory() as d:
            p, q = [Path(d) / name for name in ("plan", "receipt")]
            p.write_text(json.dumps(PLAN), encoding="utf-8")
            q.write_text(json.dumps(receipts(4, 8)), encoding="utf-8")
            digest = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
            command = [sys.executable, "-m", "tools.audit_asof_prefix_replay", str(p), str(q),
                       "--plan-sha256", digest(p), "--receipt-sha256", digest(q)]
            r = subprocess.run(command, capture_output=True)
            self.assertEqual(r.returncode, 1, r.stderr)
            self.assertEqual(json.loads(r.stdout)["counts"]["DIFFERENT"], 1)
            q.write_bytes(q.read_bytes() + b" ")
            r = subprocess.run(command, capture_output=True)
            self.assertEqual(r.returncode, 2, r.stderr)
            self.assertIn(b"SHA-256 mismatch", r.stderr)


if __name__ == "__main__":
    unittest.main()
