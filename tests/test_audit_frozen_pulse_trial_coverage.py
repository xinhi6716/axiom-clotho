import hashlib
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_frozen_pulse_trial_coverage import audit


P = {"slots": [
    {"attempt_id": "try01", "slot_id": "01", "owner": "d01", "phase": "PRE",
     "role": "TERMINAL_V_SIGNED", "channel": "sense-voltage"},
    {"attempt_id": "try01", "slot_id": "02", "owner": "d01", "phase": "TRIGGER",
     "role": "TRIGGER_MARKER", "channel": "trig"},
    {"attempt_id": "try01", "slot_id": "03", "owner": "d01", "phase": "POST",
     "role": "TERMINAL_I_SIGNED", "channel": "sense-current"},
]}


def valid():
    return [{**row, "status": "VALID"} for row in P["slots"]]


class FrozenPulseCoverageTests(unittest.TestCase):
    def test_complete_does_not_require_receipt_row_order(self):
        r = audit(P, {"slots": valid()[::-1]})
        self.assertEqual((r["status"], r["planned_slots"], r["planned_attempts"]), ("COMPLETE", 3, 1))
        self.assertEqual(r["dispositions"], {"VALID": 3})

    def test_same_count_wrong_phase_owner_and_channel(self):
        rows = valid()
        rows[1].update(phase="PRE", channel="sense-voltage", owner="d02")
        out = audit(P, {"slots": rows})
        self.assertEqual((out["status"], out["planned_slots"], out["received_rows"]), ("HOLD", 3, 3))
        self.assertEqual(set(out["issues"][0]["mismatches"]), {"phase", "channel", "owner"})

    def test_absent_duplicate_and_impostor(self):
        rows = valid()
        out = audit(P, {"slots": [rows[0], rows[0], {**rows[1], "slot_id": "2"}]})
        self.assertEqual(out["dispositions"], {"DUPLICATE_RECEIPT": 1, "MISSING_RECEIPT": 2})
        self.assertEqual({x["reason"] for x in out["issues"]},
                         {"DUPLICATE_RECEIPT", "MISSING_RECEIPT", "UNEXPECTED_SLOT"})

    def test_all_status_combinations_keep_full_denominator(self):
        states = ("VALID", "FATAL", "UNRESOLVED", "NOT_CAPTURED", None)
        for statuses in product(states, repeat=3):
            rows = [{**r, "status": s} for r, s in zip(P["slots"], statuses) if s is not None]
            out = audit(P, {"slots": rows})
            self.assertEqual(out["status"] == "COMPLETE", statuses == ("VALID",) * 3)
            self.assertEqual(sum(out["dispositions"].values()), 3)
            self.assertEqual(out["dispositions"].get("MISSING_RECEIPT", 0), statuses.count(None))

    def test_reject_inconsistent_plan(self):
        for delta in ({"owner": "d02"}, {"slot_id": "01"}, {"channel": "sense-voltage"}):
            rows = [P["slots"][0], {**P["slots"][1], **delta}]
            with self.assertRaises(ValueError):
                audit({"slots": rows}, {"slots": []})

    def test_pinned_cli(self):
        with tempfile.TemporaryDirectory() as d:
            paths = [Path(d, n) for n in ("plan", "receipt")]
            payloads = [json.dumps(x).encode() for x in (P, {"slots": valid()})]
            for path, raw in zip(paths, payloads):
                path.write_bytes(raw)
            cmd = [sys.executable, "-m", "tools.audit_frozen_pulse_trial_coverage", *map(str, paths)]
            for name, raw in zip(("plan", "receipt"), payloads):
                cmd.extend((f"--expected-{name}-sha256", hashlib.sha256(raw).hexdigest()))
            v = subprocess.run(cmd, capture_output=True, check=True)
            self.assertEqual(json.loads(v.stdout)["status"], "COMPLETE")
            paths[1].write_bytes(payloads[1] + b" ")
            self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 2)
