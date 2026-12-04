from fractions import Fraction as Q
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_shared_trigger_channel_skew import audit


def fixture():
    return ({"events": [{"event_id": "e1", "trigger_id": "t1", "epoch_s": [10, 20],
                         "voltage_residual_s": ["-1/10", "1/10"],
                         "current_residual_s": ["0", "1/10"], "max_abs_skew_s": "3/10"}]},
            {"rows": [{"event_id": "e1", "voltage": {"tag_s": 2, "trigger_id": "t1"},
                       "current": {"tag_s": "21/10", "trigger_id": "t1"}}]})


class SharedTriggerSkew(unittest.TestCase):
    def test_shared_epoch_cancels_entirely(self):
        plan, data = fixture()
        event = audit(plan, data)["events"][0]
        self.assertEqual(event["skew_s"], ["0", "3/10"])
        self.assertEqual(event["independent_epoch_comparator_s"], ["-10", "103/10"])
        self.assertEqual(event["status"], "WITHIN_BOUND")

    def test_exhaustive_paired_and_marginal_corner_oracles(self):
        p, d = fixture()
        event = p["events"][0]
        for w, u, v, b, c in product((0, 1, 2), repeat=5):
            offsets_v = (Q(-u, 3), Q(v, 3))
            offsets_i = (Q(-b, 3), Q(c, 3))
            epochs = (10, 10 + w)
            event.update(epoch_s=list(epochs), voltage_residual_s=list(map(str, offsets_v)),
                         current_residual_s=list(map(str, offsets_i)))
            x = audit(p, d)["events"][0]
            sharp = [(e + Q(21, 10) + i) - (e + 2 + v)
                     for e, i, v in product(epochs, offsets_i, offsets_v)]
            naive = [(a + Q(21, 10) + i) - (b + 2 + v)
                     for a, b, i, v in product(epochs, epochs, offsets_i, offsets_v)]
            self.assertEqual(list(map(Q, x["skew_s"])), [min(sharp), max(sharp)])
            self.assertEqual(list(map(Q, x["independent_epoch_comparator_s"])),
                             [min(naive), max(naive)])

    def test_missing_mismatched_partial_and_outside_are_not_passes(self):
        plan, data = fixture()
        self.assertEqual(audit(plan, {"rows": []})["events"][0]["status"], "HOLD_MISSING_CHANNEL")
        data["rows"][0]["current"]["trigger_id"] = "not-the-same"
        r = audit(plan, data)
        self.assertEqual(r["status"], "HOLD")
        self.assertIsNone(r["events"][0]["skew_s"])
        self.assertEqual(r["events"][0]["status"], "HOLD_TRIGGER_MISMATCH")
        data["rows"][0]["current"]["trigger_id"] = "t1"
        plan["events"][0]["max_abs_skew_s"] = "1/10"
        self.assertEqual(audit(plan, data)["events"][0]["status"], "HOLD_PARTIAL_OVERLAP")
        data["rows"][0]["current"]["tag_s"] = "4"
        self.assertEqual(audit(plan, data)["events"][0]["status"], "OUTSIDE_BOUND")

    def test_invalid_intervals_and_wrong_roster_are_rejected(self):
        plan, data = fixture()
        with self.assertRaises(ValueError):
            audit(plan, {"rows": [{"event_id": "different", "voltage": None, "current": None}]})
        plan["events"][0]["epoch_s"] = [2, 1]
        with self.assertRaises(ValueError):
            audit(plan, data)

    def test_cli_checks_actual_external_pins(self):
        p, d = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp)/"plan.json", Path(tmp)/"evidence.json"
            for path, value in ((a, p), (b, d)):
                path.write_text(json.dumps(value))
            cmd = [sys.executable, "-m", "tools.audit_shared_trigger_channel_skew", str(a), str(b),
                   "--expected-plan-sha256", sha256(a.read_bytes()).hexdigest(),
                   "--expected-evidence-sha256", sha256(b.read_bytes()).hexdigest()]
            self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
            b.write_bytes(b.read_bytes() + b" ")
            self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 2)


if __name__ == "__main__":
    unittest.main()
