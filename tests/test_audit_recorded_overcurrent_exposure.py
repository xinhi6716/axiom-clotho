from fractions import Fraction as F
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_recorded_overcurrent_exposure import audit


def receipt(rows, threshold):
    return {"ordered_time_current_samples": [[str(t), str(i)] for t, i in rows],
            "absolute_current_threshold_a": str(threshold)}


class OvercurrentTests(unittest.TestCase):
    def test_reversal_and_closed_boundary_plateau(self):
        r = audit(receipt([(0, -2), (4, 2), (5, 1), (6, 1)], 1))
        self.assertEqual(r["by_region"], {
            "positive": {"elapsed_s": "2", "i2t_a2_s": "14/3"},
            "negative": {"elapsed_s": "1", "i2t_a2_s": "7/3"},
            "within": {"elapsed_s": "3", "i2t_a2_s": "5/3"},
        })
        self.assertEqual(r["strict_overcurrent_i2t_a2_s"], "7")
        self.assertEqual(r["strict_overcurrent_excess_i2t_a2_s"], "4")

    def test_exact_oracle_against_current_domain_cubic_endpoints(self):
        for i, j, h, d in product(range(-5, 6), range(-5, 6), range(6), (1, 2, 7)):
            r = audit(receipt([(0, i), (d, j)], h))
            if i == j:
                region = "positive" if i > h else "negative" if i < -h else "within"
                expected = {k: (F(d), F(d*i*i)) if k == region else (F(0), F(0))
                            for k in ("positive", "negative", "within")}
            else:
                lo, hi = sorted((i, j))
                starts_ends = {
                    "negative": (lo, min(hi, -h)),
                    "positive": (max(lo, h), hi),
                    "within": (max(lo, -h), min(hi, h)),
                }
                expected = {k: (F(d * (b-a), hi-lo), F(d * (b**3-a**3), 3*(hi-lo)))
                            if a < b else (F(0), F(0)) for k, (a, b) in starts_ends.items()}
            for k, (elapsed, i2t) in expected.items():
                self.assertEqual(r["by_region"][k], {"elapsed_s": str(elapsed), "i2t_a2_s": str(i2t)})

    def test_zero_threshold_and_nonuniform_times(self):
        r = audit(receipt([("0.1", -1), ("0.4", 0), (1, 0), ("1.2", 3)], 0))
        self.assertEqual(r["by_region"]["within"], {"elapsed_s": "3/5", "i2t_a2_s": "0"})
        self.assertEqual(r["strict_overcurrent_elapsed_s"], "1/2")
        self.assertEqual(r["strict_overcurrent_i2t_a2_s"], "7/10")
        self.assertEqual(r["strict_overcurrent_excess_i2t_a2_s"], "7/10")

    def test_bad_threshold_schema_and_recorded_order(self):
        for bad in (receipt([(0, 1), (1, 2)], -1), receipt([(1, 1), (1, 2)], 1),
                    receipt([(2, 1), (1, 2)], 0), receipt([(0, "NaN"), (1, 2)], 0),
                    {"ordered_time_current_samples": [[0, 1], [1, 2]], "absolute_current_threshold_a": 0.1},
                    {**receipt([(0, 1), (1, 2)], 0), "unexpected": 0}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                audit(bad)

    def test_cli_and_duplicate_key_rejection(self):
        target = Path(__file__).resolve().parents[1] / "tools/audit_recorded_overcurrent_exposure.py"
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "record.json"
            source.write_text(json.dumps(receipt([(0, 1), (1, 1)], 1)))
            run = subprocess.run([sys.executable, str(target), str(source)], capture_output=True, timeout=3)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(json.loads(run.stdout)["strict_overcurrent_elapsed_s"], "0")
            source.write_text('{"absolute_current_threshold_a":"0","absolute_current_threshold_a":"1"}')
            run = subprocess.run([sys.executable, str(target), str(source)], capture_output=True, timeout=3)
            self.assertEqual(run.returncode, 2, run.stderr)
            self.assertIn(b"duplicate", run.stderr.lower())
