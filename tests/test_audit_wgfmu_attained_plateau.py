"""Exact attained-voltage envelope clipping, gap and provenance checks."""
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.audit_wgfmu_attained_plateau import audit

ROOT = Path(__file__).resolve().parents[1]


def payload(rows, band=(0, 2), cap=2):
    return {"target_v": list(band), "max_adjacent_gap_s": cap,
            "samples": [{"t_s": t, "dut_voltage_v": [lo, hi]} for t, lo, hi in rows]}


class AttainedPlateauTest(unittest.TestCase):
    def test_both_ends_outside_but_middle_passes(self):
        r = audit(payload([(0, -1, 0), (2, 2, 3)]))
        self.assertEqual(r["status"], "QUALIFIED")
        self.assertEqual(r["longest_window_s"], ["2/3", "4/3"])
        self.assertEqual(r["longest_duration_s"], "2/3")

    def test_signed_asymmetric_bounds_not_midpoints(self):
        r = audit(payload([(-1, "-3/2", "-1/2"), (1, "-1", "-1/2")],
                          band=(-1, 0)))
        self.assertEqual(r["qualified_windows_s"], [])
        self.assertEqual(r["status"], "NO_QUALIFIED_WINDOW")
        self.assertIsNone(r["longest_window_s"])

    def test_keeps_gaps_and_merges_only_contiguous_qualified_atoms(self):
        r = audit(payload([(0, 0, 2), (1, 0, 2), (2, 0, 2),
                           (8, 0, 2), (10, 0, 2)]))
        self.assertEqual(r["qualified_windows_s"], [["0", "2"], ["8", "10"]])
        self.assertEqual(r["longest_window_s"], ["0", "2"])
        self.assertEqual(r["skipped_gap_count"], 1)
        self.assertEqual(r["admitted_segment_count"], 3)

    def test_exact_exit_and_reentry_dont_bridge_out_of_band_vertex(self):
        r = audit(payload([(0, 0, 1), (2, 1, 3), (4, 0, 1)]))
        self.assertEqual(r["qualified_windows_s"], [["0", "1"], ["3", "4"]])

    def test_accepts_exact_band_and_gap_equality(self):
        r = audit(payload([(0, "-1/10", "-1/10"), ("1/100", "-1/10", "-1/10")],
                          band=("-1/10", "-1/10"), cap="1/100"))
        self.assertEqual(r["longest_duration_s"], "1/100")

    def test_validation_and_cli_external_seal(self):
        examples = [
            payload([(0, 0, 0), (0, 0, 0)]),
            payload([(0, 0, 0), (1, 1, 0)]),
            payload([(0, 0, 0), (1, 0, 1)], band=(1, 0)),
            payload([(0, 0, 0), (1, 0, 0)], cap=0),
        ]
        for example in examples:
            with self.assertRaises(ValueError):
                audit(example)
        record = payload([(0, 0, 0), (1, 0, 1)])
        raw = json.dumps(record).encode()
        with TemporaryDirectory() as t:
            path = Path(t)/"receipt.json"
            path.write_bytes(raw)
            cmd = [sys.executable, str(ROOT/"tools/audit_wgfmu_attained_plateau.py"),
                   str(path), "--expected-sha256", sha256(raw).hexdigest()]
            r = subprocess.run(cmd, check=True, capture_output=True)
            self.assertEqual(json.loads(r.stdout)["status"], "QUALIFIED")
            path.write_bytes(raw+b" ")
            r = subprocess.run(cmd, capture_output=True)
            self.assertEqual(r.returncode, 2)
            self.assertEqual(json.loads(r.stdout)["status"], "HOLD")

    def test_independent_dense_rational_point_oracle(self):
        rng = Random(10021)
        for _ in range(140):
            rows = [(i, *sorted((rng.randint(-3, 3), rng.randint(-3, 3))))
                    for i in (0, 1, 3, 4, 5)]
            target = sorted((rng.randint(-3, 3), rng.randint(-3, 3)))
            ans = audit(payload(rows, band=target, cap=1))
            windows = [tuple(map(Fraction, w)) for w in ans["qualified_windows_s"]]
            for (t0, l0, h0), (t1, l1, h1) in zip(rows, rows[1:]):
                # 17 is prime and strictly larger than any possible nonzero slope,
                # so internal test points cannot coincide with isolated contacts.
                for k in range(1, 17):
                    u = Fraction(k, 17)
                    t = t0+(t1-t0)*u
                    expected = (t1-t0 <= 1 and
                                target[0] <= l0*(1-u)+l1*u <= h0*(1-u)+h1*u <= target[1])
                    self.assertEqual(any(a <= t <= b for a,b in windows), expected)


if __name__ == "__main__":
    unittest.main()
