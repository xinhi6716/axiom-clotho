from copy import deepcopy
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_sparse_event_first_hit_identifiability import audit


def inputs(pattern, clock="VERIFIED"):
    plan = {"series_id": "A", "clock_status": clock, "samples": [
        {"sample_id": str(i), "elapsed_s": i} for i in range(len(pattern))]}
    receipt = {"series_id": "A", "rows": [
        {"sample_id": str(i), "flag": f} for i, f in enumerate(pattern) if f is not None]}
    return plan, receipt


def unpack(report, n):
    out = {i for r in report["first_hit_sample_runs"]
           for i in range(r["first_index"], r["last_index"] + 1)}
    return out | ({n} if report["no_hit_in_sample_roster_possible"] else set())


class SparseHitTests(unittest.TestCase):
    def test_exact_models_against_exhaustive_independent_completions(self):
        for n in range(1, 8):
            truth = tuple(product((False, True), repeat=n))
            for pattern in product((None, False, True), repeat=n):
                compatible = [q for q in truth if all(
                    observed is None or observed == actual
                    for observed, actual in zip(pattern, q, strict=True))]
                transient = {next((j for j, hit in enumerate(q) if hit), n) for q in compatible}
                step = {next((j for j, hit in enumerate(q) if hit), n) for q in compatible
                        if q == tuple(sorted(q))}
                out = audit(*inputs(pattern))
                self.assertEqual(unpack(out["transient_unrestricted"], n), transient)
                self.assertEqual(unpack(out["single_latched_step"], n), step)
                self.assertEqual(out["single_latched_step"]["compatible"], bool(step))

    def test_no_visible_positive_does_not_forbid_hidden_transient(self):
        r = audit(*inputs([False, None, False, None, False]))
        self.assertEqual(unpack(r["transient_unrestricted"], 5), {1, 3, 5})
        self.assertEqual(unpack(r["single_latched_step"], 5), {5})
        self.assertEqual(r["transient_unrestricted"]["first_hit_sample_runs"][0],
                         {"first_index": 1, "last_index": 1,
                          "first_sample_time_s": "1", "last_sample_time_s": "1"})

    def test_clock_hold_retains_ordinal_and_order_is_not_reconstructed(self):
        p, r = inputs([False, None, True], "UNRESOLVED")
        p["samples"][0]["elapsed_s"] = 10
        p["samples"][1]["elapsed_s"] = None
        r["rows"].reverse()
        out = audit(p, r)
        self.assertEqual(unpack(out["single_latched_step"], 3), {1, 2})
        interval, = out["single_latched_step"]["first_hit_sample_runs"]
        self.assertIsNone(interval["first_sample_time_s"])
        self.assertIsNone(interval["last_sample_time_s"])
        p["clock_status"] = "VERIFIED"
        with self.assertRaises(ValueError):
            audit(p, r)

    def test_invalid_roster_receipt_and_contradictory_step(self):
        p, r = inputs([True, False])
        self.assertFalse(audit(p, r)["single_latched_step"]["compatible"])
        q = deepcopy(p)
        q["samples"][1]["elapsed_s"] = 0
        for a, b in [(q, r), (p, {**r, "series_id": "wrong"}),
                     (p, {**r, "rows": [r["rows"][0], r["rows"][0]]}),
                     (p, {**r, "rows": [{"sample_id": "0", "flag": 0}]})]:
            with self.assertRaises(ValueError):
                audit(a, b)

    def test_cli_rejects_stale_pin(self):
        p, r = inputs([False, None, True])
        with tempfile.TemporaryDirectory() as d:
            names = [Path(d) / f"{k}.json" for k in ("plan", "receipt")]
            cmd = [sys.executable, "-m", "tools.audit_sparse_event_first_hit_identifiability",
                   *map(str, names)]
            for file, doc, label in zip(names, (p, r), ("plan", "receipt"), strict=True):
                value = json.dumps(doc).encode()
                file.write_bytes(value)
                cmd.extend((f"--expected-{label}-sha256", sha256(value).hexdigest()))
            self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
            names[1].write_bytes(names[1].read_bytes() + b" ")
            out = subprocess.run(cmd, capture_output=True)
            self.assertEqual(out.returncode, 2)
            self.assertEqual(out.stdout, b"")


if __name__ == "__main__":
    unittest.main()
