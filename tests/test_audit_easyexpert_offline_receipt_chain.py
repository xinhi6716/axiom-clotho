import codecs
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_easyexpert_offline_receipt_chain import audit


TAGGED = (
    "TestParameter,example\n"
    "Dimension1,3,3,3,3\n"
    "Data Name,V,I,Flags,Ts\n"
    "Data Unit,mV,nA,,ms\n"
    'Data Value,500,-2,"unknown, vendor raw",0\n'
    "Data Value,1000,,,3\n"
    'Data Value,-500,2,"multi\nline",7\n'
)
OUT = (
    "index,voltage_V,current_A,status_raw,source_line_end,time_raw,time_unit,time_s\r\n"
    '0,0.500,-2E-9,"unknown, vendor raw",5,0,ms,0.000\r\n'
    "1,1.000,,,6,3,ms,0.003\r\n"
    '2,-0.500,2E-9,"multi\nline",8,7,ms,0.007\r\n'
).encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


class OfflineChainTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.native = self.dir / "example.ztr"
        self.source = self.dir / "tagged.csv"
        self.output = self.dir / "projected.csv"
        self.raw = codecs.BOM_UTF16_LE + TAGGED.encode("utf-16-le")
        self.native.write_bytes(b"some opaque native bytes")
        self.source.write_bytes(self.raw)
        self.output.write_bytes(OUT)
        self.receipt = {
            "planned": [{"attempt_id": "attempt-1", "mode": "classic", "expected_result_count": 1}],
            "observed": [{"attempt_id": "attempt-1", "status": "completed"}],
            "results": [{"attempt_id": "attempt-1", "result_id": "result-1", "record_id": "record-9"}],
            "exports": [{"result_id": "result-1", "kind": k, "file_name": p.name,
                         "sha256": sha(p.read_bytes())}
                        for k, p in (("native", self.native), ("csv", self.source))]
        }

    def run_audit(self, *, pin=None, result_id="result-1", **kwargs):
        options = dict(voltage="V", current="I", status="Flags", time_channel="Ts")
        options.update(kwargs)
        return audit(self.dir, self.receipt, result_id, self.output.name,
                     sha(OUT) if pin is None else pin, **options)

    def test_exact_chain_keeps_signed_units_order_line_identity_and_unknown_status(self):
        result = self.run_audit()
        self.assertEqual(result["status"], "VERIFIED")
        self.assertTrue(result["ordered_projection_verified"])
        self.assertFalse(result["native_archive_parsed"])
        self.assertEqual((result["attempt_id"], result["record_id"]), ("attempt-1", "record-9"))
        self.assertEqual(result["selected_rows"], 3)
        self.assertEqual(result["status_rows_unknown"], 1)

    def frozen_plan(self):
        return {
            "contract": "clotho/easyexpert-tagged-si-declared-extent-source-line-end/v1",
            "attempt_id": "attempt-1", "result_id": "result-1", "record_id": "record-9",
            "voltage": "V", "current": "I", "delimiter": ",", "status": "Flags",
            "time_channel": "Ts",
        }

    def test_identical_projection_bytes_do_not_verify_wrong_frozen_channel(self):
        augmented = (TAGGED.replace("3,3,3,3", "3,3,3,3,3")
                     .replace("Data Name,V,I,Flags,Ts", "Data Name,V,I,Flags,Ts,Vaux")
                     .replace("Data Unit,mV,nA,,ms", "Data Unit,mV,nA,,ms,mV")
                     .replace('vendor raw",0', 'vendor raw",0,500')
                     .replace("1000,,,3", "1000,,,3,1000")
                     .replace('line",7', 'line",7,-500'))
        raw = codecs.BOM_UTF16_LE + augmented.encode("utf-16-le")
        self.source.write_bytes(raw)
        self.receipt["exports"][1]["sha256"] = sha(raw)
        legacy = self.run_audit(voltage="Vaux")
        self.assertEqual((legacy["status"], legacy["projection_plan_status"]),
                         ("VERIFIED", "NOT_PROVIDED"))
        matched = self.run_audit(frozen_projection=self.frozen_plan())
        self.assertEqual((matched["status"], matched["projection_recipe"], matched["projection_plan_status"]),
                         ("VERIFIED", self.frozen_plan(), "MATCH"))
        bad = self.run_audit(voltage="Vaux", frozen_projection=self.frozen_plan())
        self.assertEqual((bad["status"], bad["projection_plan_status"]), ("CONTRADICTED", "MISMATCH"))
        self.assertFalse(bad["ordered_projection_verified"])
        self.assertEqual(bad["issues"], [{"stage": "projection_plan",
                         "reason": "FROZEN_PROJECTION_MISMATCH", "fields": ["voltage"]}])

    def test_projection_plan_binds_every_setting_and_identity(self):
        changes = {"attempt_id": "attempt-2", "result_id": "result-2", "record_id": "record-2",
                   "voltage": "OtherV", "current": "OtherI", "status": None,
                   "time_channel": None, "delimiter": "\t", "contract": "other-release"}
        for key, val in changes.items():
            with self.subTest(key=key):
                result = self.run_audit(frozen_projection={**self.frozen_plan(), key: val})
                self.assertEqual(result["issues"][0]["fields"], [key])
        with self.assertRaisesRegex(ValueError, "identifier"):
            self.run_audit(frozen_projection={**self.frozen_plan(), "record_id": 1})

    def test_rehashed_derivative_with_same_roster_wrong_values_fails_replay(self):
        forged = OUT.replace(b"0.500,-2E-9", b"0.500,2E-9")
        self.output.write_bytes(forged)
        result = self.run_audit(pin=sha(forged))
        self.assertEqual(result["status"], "CONTRADICTED")
        self.assertFalse(result["ordered_projection_verified"])
        self.assertEqual(result["issues"], [
            {"stage": "replay", "reason": "NORMALIZED_BYTES_DIFFER_FROM_REPLAY"}
        ])

    def test_reordered_rows_or_forged_source_line_end_rejected_even_with_new_digest(self):
        rows = list(csv.reader(io.StringIO(OUT.decode(), newline=""), strict=True))
        reorder = [rows[0], rows[1], rows[3], rows[2]]
        forged_ids = [r[:] for r in rows]
        forged_ids[3][4] = "7"
        for edited in (reorder, forged_ids):
            with self.subTest(edited=edited):
                stream = io.StringIO(newline="")
                csv.writer(stream).writerows(edited)
                forged = stream.getvalue().encode()
                self.output.write_bytes(forged)
                self.assertEqual(self.run_audit(pin=sha(forged))["issues"][0]["reason"],
                                 "NORMALIZED_BYTES_DIFFER_FROM_REPLAY")

    def test_missing_and_case_mismatch_are_different_from_ambiguity(self):
        self.native.unlink()
        result = self.run_audit()
        self.assertEqual(result["status"], "HOLD")
        self.assertEqual(result["issues"], [{"stage": "native", "reason": "PATH_MISSING"}])
        case = self.dir / "Example.ztr"
        case.write_bytes(b"some opaque native bytes")
        result = self.run_audit()
        self.assertEqual(result["issues"], [{"stage": "native", "reason": "PATH_CASE_MISMATCH"}])
        if self.native.exists():  # Case-insensitive filesystem: no distinct alias names.
            self.skipTest("cannot create a case-fold collision on this filesystem")
        self.native.write_bytes(b"some opaque native bytes")
        result = self.run_audit()
        self.assertEqual(result["issues"], [{"stage": "native", "reason": "CASEFOLD_AMBIGUOUS_PATH"}])

    def test_receipt_and_snapshot_fail_closed(self):
        self.source.write_bytes(self.raw + b"other")
        result = self.run_audit()
        self.assertEqual(result["status"], "CONTRADICTED")
        self.assertEqual(result["issues"], [{"stage": "csv", "reason": "SHA256_MISMATCH"}])
        self.assertEqual(self.run_audit(result_id="result-X")["issues"],
                         [{"stage": "receipt", "reason": "RESULT_NOT_DECLARED"}])
        self.receipt["exports"].pop()
        result = self.run_audit()
        self.assertEqual(result["status"], "HOLD")
        self.assertEqual([i["reason"] for i in result["issues"]],
                         ["ATTEMPT_UNRECONCILED", "EXPORT_NOT_DECLARED"])

    def test_hardlink_cannot_supply_two_independent_paths(self):
        self.native.unlink()
        try:
            os.link(self.source, self.native)
        except OSError as exc:
            self.skipTest(f"hard links unavailable: {exc}")
        self.receipt["exports"][0]["sha256"] = sha(self.raw)
        result = self.run_audit()
        self.assertEqual(result["status"], "CONTRADICTED")
        self.assertEqual(result["issues"], [
            {"stage": "csv", "reason": "RAW_OR_DERIVATIVE_ALIASED", "other_stage": "native"}
        ])

    def test_without_status_all_rows_unknown(self):
        stripped = (
            "index,voltage_V,current_A,source_line_end,time_raw,time_unit,time_s\r\n"
            "0,0.500,-2E-9,5,0,ms,0.000\r\n"
            "1,1.000,,6,3,ms,0.003\r\n"
            "2,-0.500,2E-9,8,7,ms,0.007\r\n"
        ).encode()
        self.output.write_bytes(stripped)
        result = self.run_audit(pin=sha(stripped), status=None)
        self.assertEqual((result["status"], result["status_rows_unknown"]), ("VERIFIED", 3))

    def test_cli_independently_pins_receipt_and_rejects_wrong_hash(self):
        path = self.dir / "receipt.json"
        raw = json.dumps(self.receipt).encode()
        path.write_bytes(raw)
        cli = Path(__file__).resolve().parents[1] / "tools" / "audit_easyexpert_offline_receipt_chain.py"
        command = [sys.executable, str(cli), str(path), str(self.dir),
                   "--result-id", "result-1", "--normalized-file-name", self.output.name,
                   "--normalized-sha256", sha(OUT), "--delimiter", "comma", "--voltage", "V",
                   "--current", "I", "--status", "Flags", "--time-channel", "Ts", "--receipt-sha256"]
        good = subprocess.run(command + [sha(raw)], capture_output=True, check=True)
        self.assertEqual(json.loads(good.stdout)["status"], "VERIFIED")
        bad = subprocess.run(command + ["0" * 64], capture_output=True)
        self.assertEqual(bad.returncode, 2)
        self.assertFalse(bad.stdout)
        self.assertIn(b"receipt SHA-256 mismatch", bad.stderr)
        plan_path = self.dir / "projection.json"
        plan_raw = json.dumps(self.frozen_plan()).encode()
        plan_path.write_bytes(plan_raw)
        base = command + [sha(raw), "--projection-plan", str(plan_path)]
        matched = subprocess.run(base + ["--projection-plan-sha256", sha(plan_raw)],
                                 capture_output=True, check=True)
        self.assertEqual(json.loads(matched.stdout)["projection_plan_status"], "MATCH")
        missing = subprocess.run(base, capture_output=True)
        self.assertEqual(missing.returncode, 2)
        self.assertIn(b"plan and independent pin", missing.stderr)
        bad_plan = subprocess.run(base + ["--projection-plan-sha256", "0" * 64], capture_output=True)
        self.assertEqual(bad_plan.returncode, 2)
        self.assertIn(b"projection plan SHA-256 mismatch", bad_plan.stderr)
        plan_path.write_bytes(plan_raw[:-1] + b', "voltage": "V"}')
        dup = subprocess.run(base + ["--projection-plan-sha256", sha(plan_path.read_bytes())],
                             capture_output=True)
        self.assertEqual(dup.returncode, 2)
        self.assertFalse(dup.stdout)
