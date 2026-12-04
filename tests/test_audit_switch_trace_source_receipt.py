from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.audit_switch_trace_source_receipt import audit


TOOL = Path(__file__).resolve().parents[1] / "tools" / "audit_switch_trace_source_receipt.py"


def receipt(n=3):
    params = {
        "source_uri": "https://archive.example.org/record/1234", "archive_sha256": "a"*64,
        "license_id": "CC-BY-NC-ND-4.0", "purpose": "PRIVATE_SCHEMA_PREFLIGHT",
        "license_review": "EXTERNALLY_APPROVED_FOR_PURPOSE",
        "expected_trace_ids": [f"trace{i}" for i in range(n)],
    }
    base = {
        "lot_id": "lot0", "wafer_id": "wafer0", "sample_id": "sample0", "chip_id": "chip0",
        "acquisition_index": 0, "order_basis": "VERIFIED_ACQUISITION_SEQUENCE",
        "member": "figure-data/current traces.csv", "byte_start": 0, "byte_end": 10,
        "trace_sha256": "b"*64, "time_unit": "ms", "voltage_unit": "mV", "current_unit": "uA",
        "time_basis": "VERIFIED_ACQUISITION_ELAPSED_TIME", "voltage_role": "SENSED_TERMINAL",
        "current_role": "MEASURED_TERMINAL",
    }
    rows = {k: dict(base, acquisition_index=i+1, byte_start=i*10, byte_end=i*10+10,
                    trace_sha256=sha256(k.encode()).hexdigest())
            for i, k in enumerate(params["expected_trace_ids"])}
    return params, {"archive_sha256": "a"*64, "traces": rows}


def encoded(p, m):
    pp, mm = (json.dumps(x, sort_keys=True).encode() for x in (p,m))
    return (pp, mm), {f"expected_{label}_sha256": sha256(raw).hexdigest()
                      for label, raw in (("policy", pp), ("manifest", mm))}


def run(p, m):
    blobs, pins = encoded(p, m)
    return audit(*blobs, **pins)


class SourceTraceReceipt(unittest.TestCase):
    def test_full_manifests_and_no_data_access(self):
        p,m = receipt()
        got = run(p,m)
        self.assertEqual(got["status"], "DECLARED_METADATA_PASS")
        self.assertEqual(got["metadata_eligible_before_global_checks"], 3)
        self.assertEqual(got["eligible_for_payload_verification_count"], 3)
        self.assertEqual(got["trace_hold_reasons"], {})
        # A manifest passing syntax is not a license opinion. A published
        # archive may still require an externally determined purpose review.
        p["license_review"] = "UNVERIFIED"
        m["archive_sha256"] = "c"*64
        got = run(p,m)
        self.assertEqual(got["status"], "HOLD_SOURCE")
        self.assertEqual(got["metadata_eligible_before_global_checks"], 3)
        self.assertEqual(got["eligible_for_payload_verification_count"], 0)
        self.assertEqual(got["source_hold_reasons"], ["PURPOSE_LICENSE_NOT_EXTERNALLY_APPROVED",
                                                       "ARCHIVE_DIGEST_MISMATCH"])

    def test_strict_roster_and_reported_subset(self):
        p,m = receipt()
        rows = m["traces"]
        rows["trace0"] = None
        rows["trace1"]["voltage_role"] = "COMMANDED_SETPOINT"
        rows["trace1"]["current_role"] = "COMMAND_LIMIT"
        rows["trace1"]["time_unit"] = None
        rows["trace1"]["order_basis"] = "ROW_ORDER_ASSUMED"
        got = run(p,m)
        self.assertEqual(got["status"], "HOLD_SOURCE")
        self.assertEqual(got["total_expected_trace_count"], 3)
        self.assertEqual(got["eligible_trace_ids"], ["trace2"])
        self.assertEqual(got["trace_hold_reasons"], {
            "trace0": ["UNDOCUMENTED_TRACE"],
            "trace1": ["CURRENT_NOT_MEASURED_TERMINAL", "UNVERIFIED_ACQUISITION_ORDER",
                       "UNVERIFIED_TIME_UNIT", "VOLTAGE_NOT_SENSED_TERMINAL"],
        })
        rows["substitute"] = rows.pop("trace0")
        got = run(p,m)
        self.assertEqual(got["source_hold_reasons"], ["MANIFEST_ROSTER_MISMATCH"])
        self.assertEqual(got["unexpected_trace_ids"], ["substitute"])
        self.assertEqual(got["trace_hold_reasons"]["trace0"], ["MISSING_MANIFEST_TRACE"])
        self.assertFalse(got["eligible_trace_ids"])

    def test_duplicate_regions_digests_and_lineage(self):
        p,m = receipt()
        rows = m["traces"]
        rows["trace1"].update(byte_start=8, acquisition_index=1, lot_id="wronglot")
        rows["trace2"] = deepcopy(rows["trace2"])
        rows["trace2"].update(member="other/file.csv", trace_sha256=rows["trace0"]["trace_sha256"])
        got = run(p,m)
        self.assertEqual(got["eligible_trace_ids"], [])
        self.assertIn("OVERLAPPING_ARCHIVE_REGION", got["trace_hold_reasons"]["trace0"])
        self.assertIn("OVERLAPPING_ARCHIVE_REGION", got["trace_hold_reasons"]["trace1"])
        self.assertNotIn("OVERLAPPING_ARCHIVE_REGION", got["trace_hold_reasons"]["trace2"])
        self.assertIn("REPEATED_TRACE_DIGEST", got["trace_hold_reasons"]["trace2"])
        self.assertIn("ACQUISITION_INDEX_COLLISION", got["trace_hold_reasons"]["trace0"])
        self.assertIn("WAFER_PARENT_CONFLICT", got["trace_hold_reasons"]["trace2"])
        self.assertIn("SAMPLE_PARENT_CONFLICT", got["trace_hold_reasons"]["trace1"])
        self.assertIn("CHIP_PARENT_CONFLICT", got["trace_hold_reasons"]["trace1"])

    def test_independent_region_oracle(self):
        rng = random.Random(4121962)
        for _ in range(600):
            p,m = receipt(rng.randint(1,12))
            rows = m["traces"]
            for row in rows.values():
                a = rng.randint(0,90)
                row.update(member=f"part{rng.randrange(3)}.csv",
                           byte_start=a, byte_end=a+rng.randint(1,15))
            got = run(p,m)
            want = set()
            for k,a in rows.items():
                for l,b in rows.items():
                    if k != l and a["member"] == b["member"] and max(
                            a["byte_start"],b["byte_start"]) < min(a["byte_end"],b["byte_end"]):
                        want.add(k)
            self.assertEqual(set(got["trace_hold_reasons"]), want)
            self.assertEqual(got["eligible_for_payload_verification_count"], len(rows)-len(want))

    def test_cli_pass_hold_and_failed_external_digest(self):
        p,m = receipt()
        with TemporaryDirectory() as d:
            def cli(docs, pins):
                files = [Path(d)/name for name in ("policy.json", "manifest.json")]
                for path, raw in zip(files, docs):
                    path.write_bytes(raw)
                cmd = [sys.executable, str(TOOL), *map(str,files)]
                for k,v in pins.items():
                    cmd += ["--"+k.replace("_","-"), v]
                return subprocess.run(cmd, capture_output=True, text=True)
            blobs,pins = encoded(p,m)
            r = cli(blobs,pins)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(json.loads(r.stdout), run(p,m))
            m["traces"]["trace2"]["member"] = "../unexpected.csv"
            changed, changed_pins = encoded(p,m)
            r = cli(changed, changed_pins)
            self.assertEqual(r.returncode, 1, r.stderr)
            self.assertIn("INVALID_ARCHIVE_REGION", r.stdout)
            r = cli(changed,pins)
            self.assertEqual(r.returncode, 2, r.stderr)
            self.assertIn("SHA-256", r.stderr)


if __name__ == "__main__":
    unittest.main()
