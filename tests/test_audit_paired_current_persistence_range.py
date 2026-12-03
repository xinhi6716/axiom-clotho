import json
import random
import subprocess
import sys
import unittest
from fractions import Fraction
from pathlib import Path

from tools.audit_paired_current_dwell import BASIS
from tools.audit_paired_current_persistence_range import audit, policy_sha256
from tools.audit_paired_current_persistent_onset import (
    audit as fixed_audit, policy_sha256 as fixed_pin,
)


def paired(a, b, *, end, cap=10, threshold=1):
    return {"time_basis": BASIS, "threshold_a": threshold, "window_s": [0, end],
            "arm_a": {"samples": a, "max_adjacent_gap_s": cap},
            "arm_b": {"samples": b, "max_adjacent_gap_s": cap}}


def go(p, band):
    return audit({"paired_receipt": p, "duration_range_s": band},
                 expected_policy_sha256=policy_sha256(band, p["threshold_a"]))


A = [[0, 0], [1, 2], [2, 0], [3, 0], [4, 2], [7, 2], [8, 0]]
B = [[0, 0], [1, 0], [2, 2], [5, 2], [6, 0], [8, 0]]


class PersistenceRangeTest(unittest.TestCase):
    def test_exact_boundary_reversal_and_censoring(self):
        report = go(paired(A, B, end=8), [1, 5])["analysis"]
        rows = report["regimes"]
        self.assertEqual([(r["lower_s"], r["upper_s"], r["lower_included"],
                           r["interior_onset_order"]) for r in rows],
                         [("1", "1", True, "A_FIRST"), ("1", "4", False, "B_FIRST"),
                          ("4", "5", False, None)])
        self.assertTrue(all(r["upper_included"] for r in rows))
        self.assertEqual(report["observed_orders"], ["A_FIRST", "B_FIRST"])
        self.assertEqual(report["interior_only_delay_bounds_s"], ["-2", "1"])
        self.assertFalse(report["every_duration_has_two_interior_onsets"])
        self.assertIsNone(report["robust_order_over_entire_band"])
        worst = go(paired(A, B, end=8), ["3/2", 4])["analysis"]
        self.assertTrue(worst["every_duration_has_two_interior_onsets"])
        self.assertEqual(worst["robust_order_over_entire_band"], "B_FIRST")

    def test_prevalent_pending_and_missing_original_gap(self):
        p = paired([[0, 2], [1, 0], [2, 0]], [[0, 0], [1, 0], [2, 2]], end=2)
        rows = go(p, ["1/2", 1])["analysis"]["regimes"]
        self.assertEqual([r["arm_a"]["status"] for r in rows],
                         ["LEFT_CENSORED_FIRST_EPISODE"]*2)
        self.assertEqual([r["arm_b"]["status"] for r in rows],
                         ["INTERIOR_ONSET", "RIGHT_CENSORED_PENDING"])
        missing = go(paired(A, B, end=8, cap=2), [1, 4])
        self.assertFalse(missing["complete_window"])
        self.assertIsNone(missing["analysis"])

    def test_policy_validation(self):
        p = paired(A, B, end=8)
        self.assertEqual(policy_sha256(["1.00", "4/2"], "1.0"), policy_sha256([1, 2], 1))
        self.assertNotEqual(policy_sha256([1, 2], 1), policy_sha256([1, 2], 2))
        with self.assertRaises(ValueError):
            audit({"paired_receipt": p, "duration_range_s": [1, 3]},
                  expected_policy_sha256=policy_sha256([1, 2], 1))
        for bounds in ([0, 1], [3, 2], [1], [True, 3]):
            with self.assertRaises(ValueError):
                policy_sha256(bounds, 1)

    def test_fixed_duration_reference_over_generated_pairs(self):
        rng = random.Random(85022)
        for _ in range(170):
            traces = []
            for __ in range(2):
                ts = sorted({0, 9, *rng.sample(range(1, 9), rng.randrange(2, 8))})
                traces.append([[t, rng.randrange(-3, 4)] for t in ts])
            p = paired(*traces, end=9, threshold=rng.randrange(0, 3))
            low, high = Fraction(1, 8), Fraction(9, 2)
            rows = go(p, [str(low), str(high)])["analysis"]["regimes"]
            # Independent fixed-duration call per grid point and every reported
            # boundary, thereby checking inclusive/exclusive cells and censoring.
            points = {low, high, *(Fraction(i, 8) for i in range(1, 37))}
            points |= {Fraction(r["upper_s"]) for r in rows}
            for d in sorted(points):
                match = [r for r in rows if Fraction(r["lower_s"]) < d <= Fraction(r["upper_s"])
                         or (Fraction(r["lower_s"]) == d and r["lower_included"])]
                self.assertEqual(len(match), 1)
                ref = fixed_audit({"paired_receipt": p, "minimum_persistence_s": str(d)},
                                  expected_policy_sha256=fixed_pin(str(d)))[
                                      "complete_window_persistent_onset"]
                actual = match[0]
                for name in ("arm_a", "arm_b"):
                    self.assertEqual(actual[name], {k: ref[name][k] for k in ("status", "onset_s")})
                for key in ("interior_onset_order", "b_minus_a_onset_s"):
                    self.assertEqual(actual[key], ref[key])

    def test_cli(self):
        script = Path(__file__).resolve().parents[1] / "tools/audit_paired_current_persistence_range.py"
        pin = policy_sha256([1, 4], 1)
        cmd = [sys.executable, str(script), "--expected-policy-sha256", pin]
        for cap, expected in ((10, 0), (2, 1)):
            msg = {"paired_receipt": paired(A, B, end=8, cap=cap), "duration_range_s": [1, 4]}
            r = subprocess.run(cmd, input=json.dumps(msg), capture_output=True, text=True)
            self.assertEqual(r.returncode, expected, r.stderr)
        r = subprocess.run(cmd, input='{"paired_receipt":1,"paired_receipt":2}',
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 2)


if __name__ == "__main__":
    unittest.main()
