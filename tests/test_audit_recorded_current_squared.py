from fractions import Fraction as F
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_recorded_current_squared import audit


SAMPLES = "ordered_time_current_samples"
EXPOSURE = "polygon_current_squared_exposure_a2_s"
MEAN = "polygon_mean_squared_current_a2"
CAP = "max_polygon_current_squared_exposure_a2_s"


class TestRecordedCurrentSquared(unittest.TestCase):
    def test_polarity_reversal_is_not_zero_exposure(self):
        # A symmetric reversal has zero signed charge but nonzero square exposure.
        got = audit({SAMPLES: [["40", "1"], ["42", "-1"]]})
        self.assertEqual(got[EXPOSURE], "2/3")
        self.assertEqual(got[MEAN], "1/3")
        self.assertEqual(got["elapsed_recorded_s"], "2")

    def test_matches_simpson_on_exact_nonuniform_grid(self):
        # Simpson independently integrates the squared interpolant from endpoints and midpoint.
        times = ["-1.5", "0", "0.25", "5.75"]
        for samples in product(range(-3, 4), repeat=4):
            got = audit({SAMPLES: [[t, str(i)] for t, i in zip(times, samples)]})
            x = list(map(F, times))
            expected = sum((t1 - t0) * (a*a + 4*F(a+b, 2)**2 + b*b) / 6
                           for t0, t1, a, b in zip(x, x[1:], samples, samples[1:]))
            self.assertEqual(F(got[EXPOSURE]), expected)
            self.assertEqual(F(got[MEAN]), expected / (x[-1] - x[0]))

    def test_exact_linear_subdivision_and_constant_limit(self):
        a = audit({SAMPLES: [["0", "-0.5"], ["4", "1.5"]]})
        b = audit({SAMPLES: [["0", "-0.5"], ["1", "0"], ["4", "1.5"]]})
        self.assertEqual(a[EXPOSURE], b[EXPOSURE])
        c = audit({SAMPLES: [["0", "0"], ["6", "0"]], CAP: "0"})
        self.assertEqual(c["status"], "POLYGON_WITHIN_CAP")

    def test_rejects_invalid_order_schema_and_cap(self):
        for payload in ({SAMPLES: [["1", "2"], ["1", "3"]]},
                        {SAMPLES: [["1", "2"], ["0", "3"]]},
                        {SAMPLES: [["1", "2"], ["2", 3]]},
                        {SAMPLES: [["1", "2"], ["2", "3"]], CAP: "-1"},
                        {SAMPLES: [["1", "2"], ["2", "3"]], "extra": 0}):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                audit(payload)

    def test_cli_exit_codes_and_duplicate_metadata(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "receipt.json"
            cmd = [sys.executable, "-m", "tools.audit_recorded_current_squared", str(path)]
            for cap, code in (("2", 0), ("1.999", 1)):
                path.write_text(json.dumps({SAMPLES: [["0", "1"], ["2", "1"]], CAP: cap}))
                got = subprocess.run(cmd, check=False, capture_output=True, text=True)
                self.assertEqual(got.returncode, code, got.stderr)
                self.assertEqual(json.loads(got.stdout)[EXPOSURE], "2")
            path.write_text('{"ordered_time_current_samples":[],"ordered_time_current_samples":[]}')
            got = subprocess.run(cmd, check=False, capture_output=True, text=True)
            self.assertEqual(got.returncode, 2)
            self.assertIn("duplicate receipt key", got.stderr)
