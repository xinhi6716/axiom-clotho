from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_rectangular_pulse_aperture import audit


class RectangularPulseAperture(unittest.TestCase):
    plan = {"aperture_s": [0, 10], "sample_offsets_s": [0, 5],
            "onset_interval_s": [1, 8], "duration_s": 1}

    def test_endpoints_only_miss_an_interior_pulse(self):
        result = audit(self.plan)
        self.assertEqual(result["digital"]["active_sample_count_bounds"], [0, 1])
        self.assertEqual(result["digital"]["mean_fraction_bounds"], ["0", "1/2"])
        self.assertEqual(result["continuous"]["mean_fraction_bounds"], ["1/10", "1/10"])

    def test_sample_at_onset_included_at_pulse_end_excluded(self):
        for singleton, expected, analog in [([4, 4], 0, "1/10"), ([5, 5], 1, "1/10"),
                                             ([-1, -1], 0, "0"), ([10, 10], 0, "0")]:
            result = audit({**self.plan, "onset_interval_s": singleton})
            self.assertEqual(result["digital"]["active_sample_count_bounds"], [expected]*2)
            self.assertEqual(result["continuous"]["mean_fraction_bounds"], [analog]*2)

    def test_partial_overlap_allows_distinct_digital_and_continuous_extrema(self):
        result = audit({**self.plan, "onset_interval_s": ["-5/2", "19/2"], "duration_s": "13/4"})
        self.assertEqual(result["digital"]["mean_fraction_bounds"], ["0", "1/2"])
        self.assertEqual(result["continuous"]["mean_fraction_bounds"], ["1/20", "13/40"])

    def test_rejects_invalid_fields_and_coordinates(self):
        for bad in ({"unknown": True}, {"sample_offsets_s": [0, 0]},
                    {"sample_offsets_s": [0, 10]}, {"sample_offsets_s": []},
                    {"sample_offsets_s": [5, 2]}, {"aperture_s": [1, 1]},
                    {"duration_s": 0}, {"duration_s": True}, {"duration_s": 0.5},
                    {"duration_s": "1/0"}, {"onset_interval_s": [4, 3]},
                    {"onset_interval_s": [0, "1e2"]}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                audit({**self.plan, **bad})

    def test_exhaustive_grid_matches_direct_oracle_and_witnesses(self):
        start, stop = -2, 3
        for n in range(1, 4):
            for offsets in combinations(range(stop-start), n):
                for d in range(1, 7):
                    for lo, hi in combinations(range(-5, 6), 2):
                        plan = {"aperture_s": [start, stop], "sample_offsets_s": list(offsets),
                                "onset_interval_s": [lo, hi], "duration_s": d}
                        result = audit(plan)
                        # Every analytical cut is on an integer, so half-steps
                        # cover all cuts and open cells in this fixture family.
                        phase_grid = [F(i, 2) for i in range(2*lo, 2*hi+1)]
                        count = lambda a: sum(a <= start+t < a+d for t in offsets)
                        integral = lambda a: sum(
                            max(F(0), min(a+d, i+1) - max(a, i))
                            for i in range(start, stop)
                        ) / (stop-start)
                        for key, scorer, field in (
                            ("digital", count, "active_sample_count_bounds"),
                            ("continuous", integral, "mean_fraction_bounds"),
                        ):
                            expected = [min(map(scorer, phase_grid)), max(map(scorer, phase_grid))]
                            got = result[key]
                            self.assertEqual(list(map(F, got[field])), expected)
                            witness = list(map(F, got["witness_onsets_s"]))
                            self.assertTrue(all(lo <= a <= hi for a in witness))
                            self.assertEqual(list(map(scorer, witness)), expected)

    def test_cli_pins_exact_bytes_and_rejects_duplicate_or_noninteger_json_numbers(self):
        with tempfile.TemporaryDirectory() as base:
            p = Path(base) / "plan.json"
            def run(digest):
                return subprocess.run([sys.executable, "-m", "tools.audit_rectangular_pulse_aperture",
                                       str(p), "--expected-plan-sha256", digest], capture_output=True)
            p.write_text(json.dumps(self.plan))
            digest = sha256(p.read_bytes()).hexdigest()
            ok = run(digest)
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertEqual(json.loads(ok.stdout)["plan_sha256"], digest)
            p.write_text(p.read_text() + "\n")
            stale = run(digest)
            self.assertEqual((stale.returncode, stale.stdout), (2, b""))
            for raw in [json.dumps({**self.plan, "duration_s": 1.0}),
                        json.dumps(self.plan)[:-1] + ', "duration_s": 1}']:
                p.write_text(raw)
                rejected = run(sha256(p.read_bytes()).hexdigest())
                self.assertEqual((rejected.returncode, rejected.stdout), (2, b""))


if __name__ == "__main__":
    unittest.main()
