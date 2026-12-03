"""Exact crossing boundary and censoring controls for two recorded traces."""
from fractions import Fraction as F
import itertools
import json
from pathlib import Path
import random
import subprocess
import sys
import unittest

from tools import audit_paired_current_wave_onset as onset

CLI = Path(__file__).resolve().parents[1] / "tools" / "audit_paired_current_wave_onset.py"


def receipt(a, b, window=(0, 2), threshold=1, caps=(2, 2)):
    return {
        "time_basis": "EXTERNALLY_ESTABLISHED_COMMON_CLOCK",
        "window_s": list(window),
        "threshold_a": threshold,
        "arm_a": {"samples": [list(p) for p in a], "max_adjacent_gap_s": caps[0]},
        "arm_b": {"samples": [list(p) for p in b], "max_adjacent_gap_s": caps[1]},
    }


def oracle(points, lo, hi, h):
    points = [tuple(map(F, row)) for row in points]
    cuts = {F(lo), F(hi)}
    for (x, a), (y, b) in zip(points, points[1:]):
        if lo < x < hi:
            cuts.add(x)
        if lo < y < hi:
            cuts.add(y)
        if a != b:
            for v in (-h, h):
                t = ((v-a)*y + (b-v)*x) / (b-a)
                if x < t < y and lo < t < hi:
                    cuts.add(t)

    def exceeds(t):
        for (x, a), (y, b) in zip(points, points[1:]):
            if x <= t <= y:
                return abs((a*(y-t) + b*(t-x)) / (y-x)) > h
        raise AssertionError("test oracle requires full coverage")

    if exceeds(lo):
        return ("ALREADY_ABOVE_AT_START", None, None)
    cuts = sorted(cuts)
    for s, t in zip(cuts, cuts[1:]):
        if exceeds((s+t)/2):
            return ("START_BOUNDARY" if s == lo else "INTERIOR_ONSET",
                    str(s), False)
    return ("RIGHT_CENSORED", None, None)


def labels(row):
    return tuple(row[key] for key in ("status", "boundary_s", "boundary_is_exceedance"))


class TestPairedWaveOnset(unittest.TestCase):
    def test_fractional_and_opposite_sign(self):
        a = [(0, 1), (1, -2), (2, 0)]
        b = [(0, 0), ("1/2", 1), (2, 3)]
        got = onset.audit(receipt(a, b))["complete_window_onset"]
        self.assertEqual(labels(got["arm_a"]), ("INTERIOR_ONSET", "2/3", False))
        self.assertEqual(labels(got["arm_b"]), ("INTERIOR_ONSET", "1/2", False))
        self.assertEqual(got["b_minus_a_onset_s"], "-1/6")
        self.assertEqual(got["interior_onset_order"], "B_FIRST")

    def test_equality_touch_plateau_and_start_boundary(self):
        a = [(0, 0), (1, 1), (2, 0)]
        b = [(0, 1), (1, 2), (2, 0)]
        got = onset.audit(receipt(a, b))["complete_window_onset"]
        self.assertEqual(labels(got["arm_a"]), ("RIGHT_CENSORED", None, None))
        self.assertEqual(labels(got["arm_b"]), ("START_BOUNDARY", "0", False))
        self.assertIsNone(got["b_minus_a_onset_s"])
        a = [(0, 1), (1, 1), (2, 2)]
        got = onset.audit(receipt(a, a))["complete_window_onset"]
        self.assertEqual(labels(got["arm_a"]), ("INTERIOR_ONSET", "1", False))
        self.assertEqual(got["b_minus_a_onset_s"], "0")
        self.assertEqual(got["interior_onset_order"], "TIED")

    def test_clipped_already_above_and_endpoint_touch(self):
        a = [(0, 0), (1, 4), (2, 0)]
        b = [(0, 0), (1, 0), (2, 2)]
        got = onset.audit(receipt(a, b, ("1/2", "3/2")))["complete_window_onset"]
        self.assertEqual(labels(got["arm_a"]), ("ALREADY_ABOVE_AT_START", None, None))
        self.assertEqual(labels(got["arm_b"]), ("RIGHT_CENSORED", None, None))
        self.assertIsNone(got["interior_onset_order"])

    def test_gap_is_not_censored(self):
        a = [(0, 0), (1, 2), (2, 0)]
        b = [(0, 0), (2, 2)]
        got = onset.audit(receipt(a, b, ("1/2", "3/2"), caps=(2, 1)))
        self.assertFalse(got["complete_window"])
        self.assertIsNone(got["complete_window_onset"])
        self.assertEqual(got["arm_b_coverage_s"]["over_gap"], "1")

    def test_cli_status_and_duplicate_keys(self):
        a = [(0, 0), (2, 2)]
        rows = ((json.dumps(receipt(a, a)), 0),
                (json.dumps(receipt(a, a, caps=(1, 2))), 1),
                ('{"arm_a":null,"arm_a":null}', 2))
        for raw, expected in rows:
            proc = subprocess.run([sys.executable, str(CLI)], input=raw,
                                  capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, expected, proc.stderr)
            if expected != 2:
                self.assertEqual(json.loads(proc.stdout)["complete_window"], expected == 0)

    def test_exact_oracle_asynchronous_and_signed(self):
        rng = random.Random(51029)
        for _ in range(1200):
            points = []
            for times in ((0, "1/2", "4/3", 2), (0, "1/3", 1, "5/3", 2)):
                points.append(list(zip(times, (rng.randint(-4, 4) for _ in times))))
            lo, hi = rng.choice(((0, 2), ("1/3", "3/2"), ("2/3", "7/4")))
            h = rng.randint(0, 3)
            got = onset.audit(receipt(*points, (lo, hi), threshold=h))["complete_window_onset"]
            want_a, want_b = (oracle(p, F(lo), F(hi), F(h)) for p in points)
            self.assertEqual(labels(got["arm_a"]), want_a)
            self.assertEqual(labels(got["arm_b"]), want_b)
            if want_a[0] == want_b[0] == "INTERIOR_ONSET":
                delta = F(want_b[1]) - F(want_a[1])
                self.assertEqual(got["b_minus_a_onset_s"], str(delta))
                self.assertEqual(got["interior_onset_order"],
                                 "A_FIRST" if delta > 0 else "B_FIRST" if delta < 0 else "TIED")
            else:
                self.assertIsNone(got["b_minus_a_onset_s"])
                self.assertIsNone(got["interior_onset_order"])

    def test_all_short_integer_traces_with_zero_threshold(self):
        a = [(0, 0), (2, -1)]
        for v in itertools.product(range(-1, 2), repeat=3):
            b = list(zip((0, 1, 2), v))
            got = onset.audit(receipt(a, b, threshold=0))["complete_window_onset"]
            self.assertEqual(labels(got["arm_b"]), oracle(b, F(0), F(2), F(0)))


if __name__ == "__main__":
    unittest.main()
