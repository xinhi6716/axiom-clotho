import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_feature_availability_at_origin import audit

CLOCK = "epoch-a"
K = {"origin_id": "0001", "feature_id": "recipe"}
P = {"clock": CLOCK, "cells": [{**K, "origin_tick": 7}]}


class AvailabilityTest(unittest.TestCase):
    def evaluate(self, win):
        return audit(P, {"clock": CLOCK, "cells": [{**K, "available": win}]})

    def test_inclusive_cutoff_and_ambiguous_commit(self):
        for lo in range(4, 11):
            for hi in range(lo, 11):
                result = self.evaluate([lo, hi])
                times = range(lo, hi + 1)
                expect = ("AT_OR_BEFORE" if all(t <= 7 for t in times) else
                          "AFTER" if all(t > 7 for t in times) else "STRADDLES_ORIGIN")
                self.assertEqual(result["counts"][expect], 1)
                self.assertEqual(result["status"], "PASS" if expect == "AT_OR_BEFORE" else "HOLD")

    def test_missing_is_not_null_and_unplanned_is_not_match(self):
        self.assertEqual(self.evaluate(None)["witnesses"][0]["reason"], "UNKNOWN")
        r = audit(P, {"clock": CLOCK, "cells": [{**K, "origin_id": "001", "available": [-1, 0]}]})
        self.assertEqual(r["counts"]["MISSING"], 1)
        self.assertEqual(r["counts"]["UNPLANNED"], 1)

    def test_bad_evidence_not_ordinary_hold(self):
        row = {**K, "available": [0, 7]}
        for rec in ({"clock": "epoch-b", "cells": [row]},
                    {"clock": CLOCK, "cells": [row, row]},
                    {"clock": CLOCK, "cells": [{**row, "value": 0}]}):
            with self.assertRaises(ValueError):
                audit(P, rec)
        for win in ([7, 0], [False, 7], [0, 2**63], ["0", 7]):
            with self.assertRaises(ValueError):
                self.evaluate(win)

    def test_cli_pin_required_and_checked(self):
        with tempfile.TemporaryDirectory() as d:
            plan, rec = (Path(d) / n for n in ("plan.json", "receipt.json"))
            shas = []
            for p, data in ((plan, P), (rec, {"clock": CLOCK, "cells": [{**K, "available": [7, 7]}]})):
                raw = json.dumps(data).encode()
                p.write_bytes(raw)
                shas.append(hashlib.sha256(raw).hexdigest())
            cmd = [sys.executable, "-m", "tools.audit_feature_availability_at_origin", str(plan), str(rec),
                   "--plan-sha256", shas[0], "--receipt-sha256", shas[1]]
            ok = subprocess.run(cmd, capture_output=True, check=True)
            self.assertEqual(json.loads(ok.stdout)["status"], "PASS")
            rec.write_bytes(rec.read_bytes() + b" ")
            bad = subprocess.run(cmd, capture_output=True)
            self.assertEqual(bad.returncode, 2)
            self.assertIn(b"SHA-256 mismatch", bad.stderr)


if __name__ == "__main__":
    unittest.main()
