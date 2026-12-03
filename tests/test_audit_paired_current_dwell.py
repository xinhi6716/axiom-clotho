from fractions import Fraction as F
import itertools
import json
from pathlib import Path
import random
import subprocess
import sys
import unittest

from tools.audit_paired_current_dwell import BASIS, audit


def receipt(a, b, *, window=(0, 4), cap_a=4, cap_b=4, threshold=1):
    return {"time_basis": BASIS, "window_s": list(window), "threshold_a": threshold,
            "arm_a": {"samples": [list(row) for row in a], "max_adjacent_gap_s": cap_a},
            "arm_b": {"samples": [list(row) for row in b], "max_adjacent_gap_s": cap_b}}


def excessive(rows, low, high, t):
    """Clip each signed half-space separately on its original own-arm mesh."""
    result = []
    for (x, a), (y, b) in zip(rows, rows[1:]):
        for sign in (-1, 1):
            u, v = sign*a-t, sign*b-t
            if u <= 0 and v <= 0:
                continue
            left, right = F(x), F(y)
            if u < 0 < v:
                left = x + (y-x)*F(-u, v-u)
            elif v < 0 < u:
                right = x + (y-x)*F(u, u-v)
            left, right = max(low, left), min(high, right)
            if left < right:
                result.append((left, right))
    return result


class PairedDwellTest(unittest.TestCase):
    def test_equal_marginals_can_hide_disagreement(self):
        a = [(0, -2), (4, 2)]
        b = [(0, 0), (1, 1), (2, 2), (3, 1), (4, 0)]
        report = audit(receipt(a, b))
        self.assertTrue(report["complete_window"])
        self.assertEqual(report["complete_window_dwell"], {
            "only_a_s": "2", "only_b_s": "2", "both_s": "0", "neither_s": "0",
            "disagreement_s": "4", "a_minus_b_above_s": "0",
            "a_above_s": "2", "b_above_s": "2"})

    def test_exact_equality_not_excessive(self):
        r = audit(receipt([(0, -1), (4, -1)], [(0, 1), (3, 1), (4, 1)]))
        self.assertEqual(r["complete_window_dwell"]["neither_s"], "4")
        self.assertEqual(r["complete_window_dwell"]["disagreement_s"], "0")
        r = audit(receipt([(0, 0), (4, 0)], [(0, -2), (3, 0), (4, 2)], threshold=0))
        self.assertEqual(r["complete_window_dwell"]["only_b_s"], "4")

    def test_long_original_gaps_and_no_extrapolation(self):
        r = audit(receipt([(1, 0), (2, 0), (5, 0)],
                          [(0, 0), (3, 0), (4, 0)], cap_a=2))
        self.assertIsNone(r["complete_window_dwell"])
        self.assertEqual(r["common_admitted_s"], "1")
        self.assertEqual(r["arm_a_coverage_s"], {"outside": "1", "over_gap": "2", "admitted": "1"})
        self.assertEqual(r["arm_b_coverage_s"], {"outside": "0", "over_gap": "0", "admitted": "4"})
        clipped = audit(receipt([(0, 0), (10, 0)], [(0, 0), (10, 0)],
                                window=(4, 5), cap_a=2, cap_b=10))
        self.assertIsNone(clipped["complete_window_dwell"])
        self.assertEqual(clipped["common_admitted_s"], "0")

    def test_seeded_exact_intersections(self):
        rnd = random.Random(2019)
        for _ in range(1800):
            def series():
                return [(x, rnd.randrange(-5, 6))
                        for x in [0, *sorted(rnd.sample(range(1, 10), rnd.randrange(6))), 10]]
            a, b = series(), series()
            lo, hi = sorted(rnd.sample(range(11), 2))
            t = rnd.randrange(4)
            sa, sb = excessive(a, lo, hi, t), excessive(b, lo, hi, t)
            at, bt = (sum((y-x for x, y in spans), F(0)) for spans in (sa, sb))
            both = sum((max(0, min(y, v)-max(x, u))
                        for (x, y), (u, v) in itertools.product(sa, sb)), F(0))
            got = audit(receipt(a, b, window=(lo, hi), cap_a=10, cap_b=10, threshold=t))
            exact = dict(only_a=at-both, only_b=bt-both, both=both, neither=hi-lo-at-bt+both,
                         disagreement=at+bt-2*both, a_minus_b_above=at-bt, a_above=at, b_above=bt)
            self.assertEqual(got["complete_window_dwell"], {k+"_s": str(v) for k, v in exact.items()})

    def test_validation_and_cli(self):
        a, b = [(0, 2), (4, 2)], [(0, 1), (4, 1)]
        for invalid in (receipt(a, b, threshold=-1), receipt(a, b, threshold=True),
                        receipt([(0, 2), (0, 4)], b), receipt(a, b, cap_b=0)):
            with self.assertRaises(ValueError):
                audit(invalid)
        script = Path(__file__).resolve().parents[1] / "tools" / "audit_paired_current_dwell.py"
        for raw, code in ((json.dumps(receipt(a, b)), 0),
                          (json.dumps(receipt(a, b, cap_a=3)), 1),
                          ('{"threshold_a":0,"threshold_a":1}', 2)):
            p = subprocess.run([sys.executable, str(script)], text=True, input=raw,
                               capture_output=True, check=False)
            self.assertEqual(p.returncode, code, p.stderr)
            if code < 2:
                self.assertEqual(json.loads(p.stdout)["complete_window"], code == 0)


if __name__ == "__main__":
    unittest.main()
