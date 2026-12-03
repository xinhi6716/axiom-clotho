from fractions import Fraction as F
from itertools import combinations_with_replacement, product
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_recorded_threshold_dwell import audit, segment_fractions


class TestThresholdDwell(unittest.TestCase):
    def test_unequal_duration_crossings_and_boundary_plateau(self):
        x = audit({"ordered_time_current_samples": [["-1", "-2"], ["2", "1"], ["7", "1"], ["9", "2"]],
                   "closed_current_band_a": ["-1", "1"]})
        self.assertEqual(x["below_band_time_s"], "1")
        self.assertEqual(x["inside_band_time_s"], "7")
        self.assertEqual(x["above_band_time_s"], "2")
        self.assertEqual(x["outside_band_fraction"], "3/10")
        self.assertEqual(x["elapsed_s"], "10")

    def test_exact_oracle_subdivides_at_threshold_crossings(self):
        for (a, b), (low, high) in product(product(range(-4, 5), repeat=2),
                                            combinations_with_replacement(range(-5, 6), 2)):
            cuts = {F(0), F(1)}
            if a != b:
                cuts.update(t for q in (low, high) if 0 < (t := F(q-a, b-a)) < 1)
            x = sorted(cuts)
            expected = [F(0), F(0), F(0)]
            for l, r in zip(x, x[1:]):
                median = a + (b-a)*(l+r)/2
                k = 0 if median < low else 2 if median > high else 1
                expected[k] += r-l
            self.assertEqual(segment_fractions(F(a), F(b), F(low), F(high)), tuple(expected))

    def test_fail_closed(self):
        valid = {"ordered_time_current_samples": [["1", "1"], ["2", "2"]],
                 "closed_current_band_a": ["0", "1"]}
        for update in ({"ordered_time_current_samples": [["2", "1"], ["2", "2"]]},
                       {"ordered_time_current_samples": [["3", "1"], ["2", "2"]]},
                       {"ordered_time_current_samples": [["1", "1"], ["2", "--"]]},
                       {"ordered_time_current_samples": [["1", "1"], ["2", None]]},
                       {"closed_current_band_a": ["1", "-1"]},
                       {"max_outside_band_fraction": "1.01"}):
            with self.subTest(update=update), self.assertRaises(ValueError):
                audit(valid | update)

    def test_cli_cap_and_duplicate_key(self):
        case = {"ordered_time_current_samples": [["0", "-1"], ["2", "1"]],
                "closed_current_band_a": ["-0.5", "0.5"]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "case.json"
            command = [sys.executable, "-m", "tools.audit_recorded_threshold_dwell", str(path)]
            for limit, code, status in [("0.5", 0, "POLYGON_WITHIN_CAP"), ("0.49", 1, "POLYGON_EXCEEDS_CAP")]:
                path.write_text(json.dumps(case | {"max_outside_band_fraction": limit}), encoding="utf-8")
                p = subprocess.run(command, capture_output=True, text=True)
                self.assertEqual(p.returncode, code, p.stderr)
                self.assertEqual(json.loads(p.stdout)["status"], status)
            path.write_text('{"closed_current_band_a":[],"closed_current_band_a":[]}', encoding="utf-8")
            p = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(p.returncode, 2, p.stderr)
            self.assertEqual(p.stdout, "")
            self.assertIn("duplicate", p.stderr)
