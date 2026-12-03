from fractions import Fraction
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_attempt_phase_roster import initiated_roster_sha256
from tools.audit_paired_tail_phase_deltas import audit


def make(spans_before, spans_after):
    def attempt(spec, outcome):
        seconds, records = spec
        return {
            "clock": "DECLARED_COMMON_MONOTONIC_SECONDS",
            "attempt_window_s": ["0", str(seconds)],
            "terminal_outcome": outcome,
            "phase_records": [
                [str(i), kind, str(lo), str(hi)] for i, (kind, lo, hi) in enumerate(records)
            ],
        }
    keys = [f"p{i}" for i in range(len(spans_before))]
    return {
        "initiated_attempt_ids": keys,
        "baseline_receipts": {k: attempt(s, "timeout") for k, s in zip(keys, spans_before)},
        "candidate_receipts": {
            k: attempt(s, "failed" if i % 2 else "timeout")
            for i, (k, s) in enumerate(zip(keys, spans_after))
        },
    }


def run(raw, q="3/4"):
    return audit(raw, expected_initiated_ids_sha256=initiated_roster_sha256(
        raw["initiated_attempt_ids"]), quantile=q)


class PairedTailPhaseTest(unittest.TestCase):
    def test_same_pairs_inclusive_cutoff_and_overlap(self):
        base = [(2, [("write", 0, 2)]), (2, [("read", 0, 1)]),
                (3, []), (4, [("write", 0, 2)])]
        trial = [(3, [("write", 0, 3), ("verify", 1, 3)]),
                 (3, [("read", 0, 3)]), (5, []), (2, [("write", 0, 2)])]
        result = run(make(base, trial), "3/4")
        self.assertEqual(result["tail_attempt_ids"], ["p0", "p1", "p2"])
        self.assertEqual(result["cutoff_tie_pairs"], 2)
        self.assertEqual(result["tail_total_candidate_minus_baseline_attempt_seconds"], "4")
        self.assertEqual(result["tail_mean_candidate_minus_baseline_s"], "4/3")
        by_phase = {tuple(r["active_phases"]): r for r in result["tail_exclusive_phase_deltas"]}
        self.assertEqual(by_phase[()]["gross_increase_attempt_seconds"], "2")
        self.assertEqual(by_phase[()]["gross_decrease_attempt_seconds"], "1")
        self.assertEqual(by_phase[("write",)]["net_candidate_minus_baseline_attempt_seconds"], "-1")
        self.assertEqual(by_phase[("verify", "write")]["tied_pairs"], 2)
        self.assertEqual(result["tail_terminal_outcome_transitions"][0]["candidate_outcome"], "failed")

    def test_independent_occupancy_and_empirical_cdf_oracle(self):
        types = [(1, []), (2, [("write", 0, 2)]), (2, [("read", 0, 2), ("write", 1, 2)])]
        levels = ["1/4", "1/2", "2/3", "1"]

        def cell_count(spec, phase):
            seconds, records = spec
            return sum(
                frozenset(k for k, lo, hi in records if lo <= t < hi) == phase
                for t in range(seconds)
            )

        phases = [frozenset(), frozenset(["write"]), frozenset(["read"]), frozenset(["read", "write"])]
        for a in product(types, repeat=3):
            for i, b in enumerate(product(types, repeat=3)):
                q = levels[i % len(levels)]
                pairs = [y[0] - x[0] for x, y in zip(a, b)]
                cutoff = min(d for d in pairs if Fraction(sum(t <= d for t in pairs), 3) >= Fraction(q))
                selected = [j for j, d in enumerate(pairs) if d >= cutoff]
                got = run(make(a, b), q)
                self.assertEqual(got["tail_attempt_ids"], [f"p{j}" for j in selected])
                self.assertEqual(got["inclusive_tail_cutoff_s"], str(cutoff))
                by_phase = {frozenset(r["active_phases"]): r for r in got["tail_exclusive_phase_deltas"]}
                for phase in phases:
                    deltas = [cell_count(b[j], phase) - cell_count(a[j], phase) for j in selected]
                    if phase not in by_phase:
                        self.assertFalse(any(deltas))
                        continue
                    row = by_phase[phase]
                    self.assertEqual(row["net_candidate_minus_baseline_attempt_seconds"], str(sum(deltas)))
                    self.assertEqual(row["gross_increase_attempt_seconds"], str(sum(max(0, d) for d in deltas)))
                    self.assertEqual(row["gross_decrease_attempt_seconds"], str(sum(max(0, -d) for d in deltas)))
                    self.assertEqual(row["tied_pairs"], deltas.count(0))
                self.assertEqual(got["tail_total_candidate_minus_baseline_attempt_seconds"],
                                 str(sum(pairs[j] for j in selected)))

    def test_all_negative_tail_and_ties(self):
        result = run(make([(3, [])] * 3, [(2, []), (2, []), (1, [])]), "1")
        self.assertEqual(result["inclusive_tail_cutoff_s"], "-1")
        self.assertEqual(result["cutoff_tie_pairs"], 2)
        self.assertEqual(result["tail_fraction"], "2/3")

    def test_pin_and_exact_contract(self):
        raw = make([(2, [])], [(3, [])])
        for invalid in (0.5, "0", "2", "1/0"):
            with self.assertRaises(ValueError):
                run(raw, invalid)
        with self.assertRaises(ValueError):
            audit(raw, expected_initiated_ids_sha256="0" * 64, quantile="1")
        raw["baseline_receipts"].clear()
        with self.assertRaises(ValueError):
            run(raw)

    def test_cli(self):
        raw = make([(2, [])], [(3, [])])
        exe = Path(__file__).resolve().parents[1] / "tools/audit_paired_tail_phase_deltas.py"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "receipt.json"
            path.write_text(json.dumps(raw), encoding="utf-8")
            cmd = [sys.executable, str(exe), str(path), "--expected-initiated-ids-sha256",
                   initiated_roster_sha256(raw["initiated_attempt_ids"]), "--quantile"]
            good = subprocess.run(cmd + ["1"], capture_output=True, check=False)
            self.assertEqual(good.returncode, 0, good.stderr)
            self.assertEqual(json.loads(good.stdout)["tail_attempt_ids"], ["p0"])
            bad = subprocess.run(cmd + ["0"], capture_output=True, check=False)
            self.assertEqual(bad.returncode, 2)


if __name__ == "__main__":
    unittest.main()
