import json
from pathlib import Path
import random
import tempfile
import unittest

from test_rram_two_read_capture_preflight import capture, cli


def group(address, shifts):
    return [[address, lane, 1, "1.000", 32, 32 + shift, "unused"]
            for lane, shift in enumerate(shifts)]


class ADCCommonMode(unittest.TestCase):
    def test_equal_absolute_errors_have_different_address_offset_explanations(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = (Path(tmp) / name for name in ("uniform.csv", "opposed.csv"))
            capture(a, group(1, [3] * 16) + group(2, [-3] * 16))
            rows = group(1, [3, -3] * 8) + group(2, [-3, 3] * 8)
            random.Random(7).shuffle(rows)
            capture(b, rows)
            args = ("--capture", "uniform", "A", str(a), "--capture", "opposed", "B", str(b))
            default = cli(*args)
            self.assertEqual(default.returncode, 0, default.stderr)
            opt_in = cli(*args, "--diagnose-adc-common-mode")
            self.assertEqual(opt_in.returncode, 0, opt_in.stderr)
            report = json.loads(opt_in.stdout)
            u, v = (row.pop("adc_common_mode") for row in report["captures"])
            self.assertEqual(report, json.loads(default.stdout))
            for row in report["captures"]:
                self.assertEqual(row["same_row_persistence_abs_error_sum_adc_codes"], 96)
            for result in (u, v):
                self.assertEqual(result["signed_change_sum_adc_codes"], 0)
                self.assertEqual(result["increasing_lane_pairs"], 16)
                self.assertEqual(result["decreasing_lane_pairs"], 16)
                self.assertEqual(result["unchanged_lane_pairs"], 0)
                self.assertIn("not a forecasting baseline", result["interpretation"])
            self.assertEqual(u["median_offset_residual_abs_error_sum_adc_codes"], 0)
            self.assertEqual(u["address_groups_with_uniform_nonzero_shift"], 2)
            self.assertEqual(v["median_offset_residual_abs_error_sum_adc_codes"], 96)
            self.assertEqual(v["address_groups_with_uniform_nonzero_shift"], 0)

    def test_exact_l1_against_exhaustive_admissible_offsets(self):
        rng = random.Random(20261130)
        shifts = [[rng.randrange(-30, 33) for _ in range(16)] for _ in range(170)]
        shifts.extend([[0] * 16, [-30] * 16, [32] * 16, [-30] * 8 + [32] * 8])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "measured.csv"
            capture(path, [row for addr, vector in enumerate(shifts) for row in group(addr, vector)])
            result = cli("--capture", "cap", "chip", str(path), "--diagnose-adc-common-mode")
            self.assertEqual(result.returncode, 0, result.stderr)
            diagnostic = json.loads(result.stdout)["captures"][0]["adc_common_mode"]
        all_shifts = [d for vector in shifts for d in vector]
        self.assertEqual(diagnostic["signed_change_sum_adc_codes"], sum(all_shifts))
        self.assertEqual(diagnostic["unchanged_lane_pairs"], all_shifts.count(0))
        self.assertEqual(diagnostic["increasing_lane_pairs"], sum(d > 0 for d in all_shifts))
        self.assertEqual(diagnostic["decreasing_lane_pairs"], sum(d < 0 for d in all_shifts))
        self.assertEqual(diagnostic["address_groups_with_uniform_nonzero_shift"], 2)
        self.assertEqual(diagnostic["median_offset_residual_abs_error_sum_adc_codes"],
                         sum(min(sum(abs(d - shift) for d in vector) for shift in range(-30, 33))
                             for vector in shifts))

    def test_invalid_second_capture_has_no_partial_diagnostic(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = (Path(tmp) / name for name in ("good.csv", "bad.csv"))
            capture(a, group(9, [0] * 16))
            capture(b, group(9, [1] * 16)[:-1])
            result = cli("--capture", "good", "A", str(a), "--capture", "bad", "B", str(b),
                         "--diagnose-adc-common-mode")
            self.assertEqual(result.returncode, 2)
            self.assertFalse(result.stdout)
            self.assertIn("complete 16-lane", result.stderr)
