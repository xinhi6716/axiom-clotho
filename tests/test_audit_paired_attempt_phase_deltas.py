import copy
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_attempt_phase_roster import initiated_roster_sha256
from tools.audit_paired_attempt_phase_deltas import audit

ROOT = Path(__file__).resolve().parents[1]


def attempt(rows, outcome="timeout", start=0, end=4):
    return {
        "clock": "DECLARED_COMMON_MONOTONIC_SECONDS",
        "attempt_window_s": [str(start), str(end)],
        "terminal_outcome": outcome,
        "phase_records": [[str(j), k, str(lo), str(hi)] for j, (k, lo, hi) in enumerate(rows)],
    }


def receipt(a, b):
    return {
        "initiated_attempt_ids": list(a),
        "baseline_receipts": a,
        "candidate_receipts": b,
    }


def run(rec):
    return audit(rec, expected_initiated_ids_sha256=initiated_roster_sha256(
        rec["initiated_attempt_ids"]))


class PairedPhaseTests(unittest.TestCase):
    def test_overlap_is_not_double_counted_and_failed_pairs_remain(self):
        a = {"x": attempt([("read", 0, 3), ("read", 1, 3), ("verify", 2, 4)]),
             "y": attempt([], "failed", 10, 13)}
        b = {"x": attempt([("read", 0, 1), ("verify", 1, 2)], "success", 0, 3),
             "y": attempt([], "failed", 20, 24)}
        result = run(receipt(a, b))
        self.assertEqual(result["candidate_minus_baseline_attempt_seconds"], "0")
        atoms = {tuple(row["active_phases"]): row for row in result["exclusive_phase_set_deltas"]}
        self.assertEqual(atoms[()]["candidate_minus_baseline_attempt_seconds"], "2")
        self.assertEqual(atoms[()]["increased_pairs"], 2)
        self.assertEqual(atoms[("read",)]["mean_delta_per_initiated_pair_s"], "-1/2")
        self.assertEqual(atoms[("read", "verify")]["tied_pairs"], 1)
        self.assertEqual([row["candidate_minus_baseline_elapsed_s"] for row in result["pairs"]],
                         ["-1", "1"])
        self.assertEqual([(r["baseline_outcome"], r["candidate_outcome"])
                          for r in result["terminal_outcome_transitions"]],
                         [("failed", "failed"), ("timeout", "success")])

    def test_manifest_missing_extra_or_pin_errors(self):
        payload = receipt({"x": attempt([]), "y": attempt([])},
                          {"x": attempt([]), "y": attempt([])})
        pin = initiated_roster_sha256(["x", "y"])
        for arm in ("baseline_receipts", "candidate_receipts"):
            for missing in (True, False):
                with self.subTest(arm=arm, missing=missing):
                    edited = copy.deepcopy(payload)
                    if missing:
                        del edited[arm]["x"]
                    else:
                        edited[arm]["z"] = attempt([])
                    with self.assertRaisesRegex(ValueError, "exactly match"):
                        audit(edited, expected_initiated_ids_sha256=pin)
        self.assertRaisesRegex(ValueError, "external pin", audit, payload,
                               expected_initiated_ids_sha256="f" * 64)
        self.assertRaisesRegex(ValueError, "lowercase", audit, payload,
                               expected_initiated_ids_sha256=None)

    def test_exact_exhaustive_cell_oracle_and_arm_swap(self):
        opts = [None] + [(lo, hi) for lo in range(3) for hi in range(lo + 1, 4)]

        def ref(read, verify):
            marks = {}
            for t in range(3):
                active = tuple(k for k, bounds in (("read", read), ("verify", verify))
                               if bounds is not None and bounds[0] <= t < bounds[1])
                marks[active] = marks.get(active, 0) + 1
            return marks

        arms = [(attempt([(k, *p) for k, p in zip(("read", "verify"), pair)
                          if p is not None], end=3), ref(*pair))
                for pair in product(opts, repeat=2)]
        for (a, pa), (b, pb) in product(arms, repeat=2):
            result = run(receipt({"x": a, "noop": attempt([])}, {"x": b, "noop": attempt([])}))
            got = {tuple(row["active_phases"]): (
                Fraction(row["mean_delta_per_initiated_pair_s"]),
                row["increased_pairs"], row["decreased_pairs"], row["tied_pairs"],
            ) for row in result["exclusive_phase_set_deltas"]}
            expect = {}
            for k in pa.keys() | pb.keys() | {()}:
                d = pb.get(k, 0) - pa.get(k, 0)
                expect[k] = (Fraction(d, 2), int(d > 0), int(d < 0), 2 - int(d != 0))
            self.assertEqual(got, expect)

    def test_cli_valid_and_duplicate_json_key_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "pair.json"
            path.write_text(json.dumps(receipt({"x": attempt([])}, {"x": attempt([])})))
            cmd = [sys.executable, str(ROOT / "tools/audit_paired_attempt_phase_deltas.py"), str(path),
                   "--expected-initiated-ids-sha256", initiated_roster_sha256(["x"])]
            good = subprocess.run(cmd, text=True, capture_output=True)
            self.assertEqual(good.returncode, 0, good.stderr)
            self.assertEqual(json.loads(good.stdout)["mean_delta_per_initiated_pair_s"], "0")
            path.write_text('{"initiated_attempt_ids":[],"initiated_attempt_ids":[]}')
            bad = subprocess.run(cmd, text=True, capture_output=True)
            self.assertEqual(bad.returncode, 2)
            self.assertIn("duplicate", bad.stderr.lower())
            self.assertFalse(bad.stdout)


if __name__ == "__main__":
    unittest.main()
