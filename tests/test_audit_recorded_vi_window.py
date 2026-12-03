import itertools
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools import audit_recorded_vi_window as mod


def fixture(rows, lo, hi, cap):
    return {
        "pairing": "EXTERNALLY_ESTABLISHED_COMMON_TIMEPOINTS",
        "ordered_time_voltage_current_samples": [list(map(str, row)) for row in rows],
        "analysis_window_s": [str(lo), str(hi)],
        "max_adjacent_gap_s": str(cap),
    }


class WindowTests(unittest.TestCase):
    def test_partial_and_no_support(self):
        rows = [(0, 1, 2), (1, 1, 2), (5, 1, 2), (6, 1, 2)]
        partial = mod.audit(fixture(rows, -1, 8, 1))
        self.assertEqual([partial[k] for k in (
            "window_duration_s", "admitted_duration_s", "over_gap_duration_s",
            "outside_sample_span_duration_s", "admitted_signed_energy_j",
            "complete_window_signed_energy_j")], ["9", "2", "4", "3", "4", None])
        # A short slice inside a long gap is still unsupported.
        isolated = mod.audit(fixture(rows, 2, "2.5", 1))
        self.assertEqual(isolated["over_gap_duration_s"], "1/2")
        self.assertIsNone(isolated["admitted_signed_energy_j"])
        self.assertEqual(mod.audit(fixture(rows, 6, 7, 1))["outside_sample_span_duration_s"], "1")

    def test_cut_through_signed_segment(self):
        r = mod.audit(fixture([(0, 1, -2), (4, 1, 2)], 1, 3, 4))
        self.assertEqual(r["complete_window_signed_energy_j"], "0")
        self.assertEqual(r["admitted_positive_energy_j"], "1/2")
        self.assertEqual(r["admitted_negative_energy_magnitude_j"], "1/2")

    def test_analytic_global_time_oracle(self):
        # Independent exact polynomial antiderivative and unit-cell coverage.
        for dv, v, di, i in itertools.product(range(-1, 2), repeat=4):
            rows = [(t, dv*t+v, di*t+i) for t in (0, 1, 4, 5)]
            for lo in range(-1, 5):
                for hi in range(lo+1, 7):
                    for cap in (1, 3):
                        good, gap, outside = 0, 0, 0
                        energy = Fraction(0)
                        primitive = lambda t: (Fraction(dv*di*t**3, 3)
                                                + Fraction((dv*i+di*v)*t*t, 2) + v*i*t)
                        for t in range(lo, hi):
                            if t < 0 or t >= 5:
                                outside += 1
                            elif cap == 1 and 1 <= t < 4:
                                gap += 1
                            else:
                                good += 1
                                energy += primitive(t+1)-primitive(t)
                        r = mod.audit(fixture(rows, lo, hi, cap))
                        self.assertEqual((r["admitted_duration_s"], r["over_gap_duration_s"],
                                          r["outside_sample_span_duration_s"]),
                                         (str(good), str(gap), str(outside)))
                        self.assertEqual(r["admitted_signed_energy_j"], str(energy) if good else None)
                        self.assertEqual(r["complete_window_signed_energy_j"],
                                         str(energy) if good == hi-lo else None)

    def test_strict_validation_and_cli(self):
        rows = [(0, 1, 2), (1, 1, 2), (1, 1, 2)]
        with self.assertRaisesRegex(ValueError, "increase strictly"):
            mod.audit(fixture(rows, -5, -1, 1))
        tool = Path(mod.__file__)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"r.json"
            for args, expected in [((0, 1, 1), 0), ((0, 2, 1), 1), ((0, 1, 0), 2)]:
                path.write_text(json.dumps(fixture(rows[:2], *args)))
                done = subprocess.run([sys.executable, tool, path], capture_output=True, timeout=5)
                self.assertEqual(done.returncode, expected, done.stderr)
