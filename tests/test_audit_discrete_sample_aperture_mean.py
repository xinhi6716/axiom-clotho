from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_discrete_sample_aperture_mean import audit


class DiscreteSampleAperture(unittest.TestCase):
    def setUp(self):
        self.ref = {"unit": "V", "samples": [[0, 0], ["1/50000000", 20]]}
        self.plan = {"aperture_s": [0, "1/50000000"],
                     "sample_offsets_s": [0, "1/200000000", "1/100000000", "3/200000000"],
                     "nominal_tag_s": "1/100000000", "max_adjacent_gap_s": "1/50000000"}

    def test_explicit_grid_and_nominal_tag_differ_on_linear_ramp(self):
        got = audit(self.ref, self.plan)
        self.assertEqual((got["status"], got["discrete_mean"], got["continuous_mean"],
                          got["nominal_tag_value"]), ("COMPARED", "15/2", "10", "10"))
        self.assertEqual(got["discrete_minus_continuous"], "-5/2")
        self.assertEqual(F(got["sample_time_mean_minus_tag_s"]), -F(1,400000000))

    def test_bent_signed_path_cannot_replace_discrete_mean_with_centroid_value(self):
        ref = {"unit": "A", "samples": [[0, -2], [1, 4], [4, -2], [5, 0]]}
        got = audit(ref, {"aperture_s": [0, 4], "sample_offsets_s": [0, 2],
                          "nominal_tag_s": 1, "max_adjacent_gap_s": 3})
        self.assertEqual((got["discrete_mean"], got["continuous_mean"], got["nominal_tag_value"]),
                         ("0", "1", "4"))
        self.assertEqual(got["discrete_sample_time_mean_s"], "1")

    def test_full_boxcar_gap_or_extrapolation_withholds_all_comparisons(self):
        for override in ({"max_adjacent_gap_s": "1/100000000"},
                         {"aperture_s": [0, "1/40000000"]}):
            got = audit(self.ref, {**self.plan, **override})
            self.assertEqual(got["status"], "HOLD")
            self.assertNotIn("discrete_mean", got)

    def test_plan_rejects_duplicate_out_of_window_and_reversed_offsets(self):
        for bad in ([0, 0], [0, "1/50000000"], ["1/100000000", 0], [-1], []):
            with self.subTest(offsets=bad), self.assertRaises(ValueError):
                audit(self.ref, {**self.plan, "sample_offsets_s": bad})
        with self.assertRaises(ValueError):
            audit(self.ref, {**self.plan, "nominal_tag_s": 1})

    def test_cli_byte_pins_hold_and_invalid_are_distinct(self):
        with tempfile.TemporaryDirectory() as temp:
            ref, plan = Path(temp)/"ref.json", Path(temp)/"plan.json"
            ref.write_text(json.dumps(self.ref))
            plan.write_text(json.dumps(self.plan))
            rp, pp = (sha256(p.read_bytes()).hexdigest() for p in (ref,plan))
            cmd = [sys.executable, "-m", "tools.audit_discrete_sample_aperture_mean",
                   str(ref), str(plan), "--expected-reference-sha256", rp,
                   "--expected-plan-sha256", pp]
            good = subprocess.run(cmd, capture_output=True)
            self.assertEqual(good.returncode, 0, good.stderr)
            self.assertEqual(json.loads(good.stdout)["reference_sha256"], rp)
            plan.write_text(json.dumps({**self.plan, "max_adjacent_gap_s": "1/100000000"}))
            bad = subprocess.run(cmd, capture_output=True)
            self.assertEqual((bad.returncode, bad.stdout), (2,b""))
            cmd[-1] = sha256(plan.read_bytes()).hexdigest()
            hold = subprocess.run(cmd, capture_output=True)
            self.assertEqual(hold.returncode, 1)
            self.assertEqual(json.loads(hold.stdout)["status"], "HOLD")


if __name__ == "__main__":
    unittest.main()
