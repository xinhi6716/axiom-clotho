"""Test scoped Classic/Application record cardinality and fail-closed joins."""

from copy import deepcopy
import hashlib
import json
import os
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
    def cli(self, value, *args):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"receipt.json"
            p.write_text(value if isinstance(value, str) else json.dumps(value))
            return subprocess.run([sys.executable, str(TOOL), str(p), *args], text=True, capture_output=True, timeout=15)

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

    @staticmethod
    def roster():
        d = deepcopy(BASE)
        d["planned"][0]["expected_result_ids"] = ["r1"]
        d["planned"][1]["expected_result_ids"] = ["r3", "r2"]
        return d

    def test_same_cardinality_substitution_cannot_pass_roster(self):
        d = self.roster()
        d["results"][-1]["result_id"] = "r4"
        for r in d["exports"][-2:]:
            r["result_id"] = "r4"
        result = self.cli(d)
        self.assertEqual(result.returncode, 1, result.stderr)
        report = json.loads(result.stdout)["attempt_ledger"][1]
        self.assertEqual(report["problems"], ["unexpected_logical_result_roster"])
        self.assertEqual(report["missing_expected_result_ids"], ["r3"])
        self.assertEqual(report["unexpected_result_ids"], ["r4"])
        for r in d["planned"]:
            del r["expected_result_ids"]
        self.assertEqual(self.cli(d).returncode, 0)

    def test_pin_is_independent_of_order_but_binds_attempt_assignment(self):
        d = self.roster()
        canonical = (
            '[{"attempt_id":"a","expected_result_count":2,"expected_result_ids":["r2","r3"],'
            '"mode":"application"},{"attempt_id":"c","expected_result_count":1,'
            '"expected_result_ids":["r1"],"mode":"classic"}]'
        )
        sha = hashlib.sha256(canonical.encode()).hexdigest()
        flag = "--expected-result-plan-sha256"
        for _ in range(2):
            result = self.cli(d, flag, sha)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)["result_plan_sha256"], sha)
            self.assertTrue(json.loads(result.stdout)["result_plan_hash_compared"])
            d["planned"].reverse()
            for r in d["planned"]:
                r["expected_result_ids"].reverse()
        d["planned"][0]["expected_result_ids"] = ["r2"]
        d["planned"][1]["expected_result_ids"] = ["r1", "r3"]
        swaps = {"r1": "r2", "r2": "r1", "r3": "r3"}
        for row in d["results"] + d["exports"]:
            row["result_id"] = swaps[row["result_id"]]
        self.assertEqual(self.cli(d).returncode, 0)
        self.assertEqual(self.cli(d, flag, sha).returncode, 2)
        self.assertEqual(self.cli(BASE, flag, sha).returncode, 2)

    def test_rosters_require_complete_unique_opaque_id_scope(self):
        malformed = [
            lambda d: d["planned"][0].pop("expected_result_ids"),
            lambda d: d["planned"][1].update(expected_result_ids=["r2", "r2"]),
            lambda d: d["planned"][1].update(expected_result_ids=["r1", "r3"]),
            lambda d: d["planned"][1].update(expected_result_ids=["r2"]),
            lambda d: d["planned"][1].update(expected_result_ids=["r2", False]),
            lambda d: d["planned"][1].update(expected_result_ids=["r2", "../r3"]),
            lambda d: d["planned"][1].update(expected_result_ids="r2,r3"),
        ]
        for change in malformed:
            d = self.roster()
            change(d)
            self.assertEqual(self.cli(d).returncode, 2)

    def test_count_only_pin_is_order_independent_and_does_not_bind_result_identity(self):
        canonical = ('[{"attempt_id":"a","expected_result_count":2,"mode":"application"},'
                     '{"attempt_id":"c","expected_result_count":1,"mode":"classic"}]')
        digest = hashlib.sha256(canonical.encode("ascii")).hexdigest()
        flag = "--expected-attempt-count-plan-sha256"
        d = deepcopy(BASE)
        d["planned"].reverse()
        d["results"][-1]["result_id"] = "generated-after-acquisition"
        for row in d["exports"][-2:]:
            row["result_id"] = "generated-after-acquisition"
        r = self.cli(d, flag, digest)
        self.assertEqual(r.returncode, 0, r.stderr)
        report = json.loads(r.stdout)
        self.assertEqual(report["attempt_count_plan_sha256"], digest)
        self.assertEqual(report["attempt_count_plan_scope"],
                         "ATTEMPT_ID_MODE_AND_COUNT_NOT_LOGICAL_RESULT_IDENTITY")
        self.assertNotIn("result_plan_sha256", report)
        self.assertNotIn("attempt_count_plan_sha256", json.loads(self.cli(d).stdout))

        # A self-consistent smaller manifest can pass reconciliation, but not the frozen plan.
        d["planned"][0]["expected_result_count"] = 1
        d["results"].pop()
        del d["exports"][-2:]
        self.assertEqual(self.cli(d).returncode, 0)
        result = self.cli(d, flag, digest)
        self.assertEqual(result.returncode, 2)
        self.assertIn("count plan SHA-256", result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertEqual(self.cli(BASE, flag, "x"*64).returncode, 2)

    def test_count_only_pin_does_not_weaken_identity_pin_or_skip_failed_attempts(self):
        canonical = ('[{"attempt_id":"a","expected_result_count":2,"mode":"application"},'
                     '{"attempt_id":"c","expected_result_count":1,"mode":"classic"}]')
        digest = hashlib.sha256(canonical.encode("ascii")).hexdigest()
        count_pin = ("--expected-attempt-count-plan-sha256", digest)
        d = self.roster()
        ids_sha = json.loads(self.cli(d).stdout)["result_plan_sha256"]
        both_pins = (*count_pin, "--expected-result-plan-sha256", ids_sha)
        self.assertEqual(self.cli(d, *both_pins).returncode, 0)
        d["observed"][0]["status"] = "failed"
        result = self.cli(d, *both_pins)
        self.assertEqual(result.returncode, 1, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["attempt_count_plan_sha256"], digest)
        self.assertIn("failed_attempt", report["attempt_ledger"][0]["problems"])
        d["planned"][1]["expected_result_ids"] = ["r2", "different"]
        self.assertEqual(self.cli(d, *both_pins).returncode, 2)
        self.assertEqual(self.cli(d, *count_pin).returncode, 1)


    @unittest.skipUnless(hasattr(os, "mkfifo"), "named pipes unavailable on this platform")
    def test_manifest_fifo_with_no_writer_fails_without_hanging(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "receipt.json"
            os.mkfifo(path)
            p = subprocess.run([sys.executable, str(TOOL), str(path)],
                               text=True, capture_output=True, timeout=3)
            self.assertEqual(p.returncode, 2, p.stderr)
            self.assertIn("must be a regular file", p.stderr)
            self.assertEqual(p.stdout, "")

    def test_regular_manifest_at_budget_preserves_utf8_bom(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "receipt.json"
            data = json.dumps(BASE).encode("utf-8-sig")
            path.write_bytes(data.ljust(64 * 1024))
            cmd = [sys.executable, str(TOOL), str(path)]
            good = subprocess.run(cmd, text=True, capture_output=True, timeout=3)
            self.assertEqual(good.returncode, 0, good.stderr)
            self.assertTrue(json.loads(good.stdout)["complete"])
            path.write_bytes(data.ljust(64 * 1024 + 1))
            bad = subprocess.run(cmd, text=True, capture_output=True, timeout=3)
            self.assertEqual(bad.returncode, 2, bad.stderr)
            self.assertIn("exceeds 64 KiB", bad.stderr)
            self.assertEqual(bad.stdout, "")
