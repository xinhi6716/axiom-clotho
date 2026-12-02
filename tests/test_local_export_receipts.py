"""Test scoped Classic/Application record cardinality and fail-closed joins."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

TOOL = Path(__file__).resolve().parents[1] / "tools/audit_local_export_receipts.py"
BASE = {
    "planned": [{"attempt_id": "c", "mode": "classic", "expected_result_count": 1},
                {"attempt_id": "a", "mode": "application", "expected_result_count": 2}],
    "observed": [{"attempt_id": x, "status": "completed"} for x in "ca"],
    "results": [{"result_id": a, "attempt_id": b, "record_id": c} for a, b, c in
                [("r1", "c", "w1"), ("r2", "a", "w2"), ("r3", "a", "w2")]],
    "exports": [{"result_id": x, "kind": kind, "file_name": f"{x}.{kind}",
                 "sha256": "a"*64} for x in ("r1", "r2", "r3") for kind in ("native", "csv")],
}


class ReceiptTest(unittest.TestCase):
    def cli(self, value):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"receipt.json"
            p.write_text(value if isinstance(value, str) else json.dumps(value))
            return subprocess.run([sys.executable, str(TOOL), str(p)], text=True, capture_output=True, timeout=15)

    def test_result_count_is_not_attempt_count(self):
        r = self.cli(BASE)
        self.assertEqual(r.returncode, 0, r.stderr)
        out = json.loads(r.stdout)
        self.assertEqual([out[k] for k in ("planned_attempts", "workspace_records",
                                           "logical_results", "export_format_receipts")], [2, 2, 3, 6])
        self.assertFalse(out["hash_bytes_verified"])

    def test_incomplete_receipts_keep_all_planned_attempts(self):
        d = deepcopy(BASE)
        d["observed"].pop()
        d["observed"][0]["status"] = "failed"
        d["exports"].pop()
        r = self.cli(d)
        self.assertEqual(r.returncode, 1, r.stderr)
        a, b = json.loads(r.stdout)["attempt_ledger"]
        self.assertEqual(a["problems"], ["failed_attempt"])
        self.assertEqual(b["problems"], ["missing_attempt_status", "export_format_missing"])
        self.assertEqual(b["missing"], [{"result_id": "r3", "missing_formats": ["csv"]}])
        d = deepcopy(BASE)
        d["results"].pop()
        d["exports"] = d["exports"][:-2]
        r = self.cli(d)
        self.assertEqual(r.returncode, 1)
        self.assertEqual(json.loads(r.stdout)["attempt_ledger"][1]["expected_logical_results"], 2)
        d = deepcopy(BASE)
        d["results"][-1]["record_id"] = "extra"
        self.assertEqual(self.cli(d).returncode, 1)

    def test_ambiguous_metadata_never_enters_reconciliation(self):
        for group, i, key, value in [
            ("planned", 0, "expected_result_count", True), ("planned", 0, "expected_result_count", 2),
            ("planned", 1, "expected_result_count", 0), ("exports", 1, "kind", "native"), ("exports", 1, "file_name", "R1.NATIVE"),
            ("exports", 1, "file_name", "../r1.csv"), ("exports", 1, "file_name", "Con.csv"), ("exports", 1, "sha256", "a"*63),
            ("exports", 1, "result_id", "orphan"), ("results", 1, "record_id", "w1"),
            ("results", 1, "result_id", "r1"), ("observed", 1, "attempt_id", "c"),
        ]:
            d = deepcopy(BASE)
            d[group][i][key] = value
            r = self.cli(d)
            self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
            self.assertEqual(r.stdout, "")
        self.assertEqual(self.cli('{"planned": [], "planned": []}').returncode, 2)
