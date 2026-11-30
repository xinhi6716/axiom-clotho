from itertools import permutations, product
import json
from pathlib import Path
import runpy
import tempfile
import unittest

from test_rram_two_read_adc_bank_contrast import rows
from test_rram_two_read_capture_preflight import capture, cli

TOOL = Path(__file__).resolve().parents[1] / "tools" / "preflight_rram_two_read_capture.py"
CHECK = runpy.run_path(str(TOOL))["adc_bottleneck_sensitivity"]


class ADCBottleneck(unittest.TestCase):
    def test_worst_lane_is_not_identified_by_total_or_marginal_flow(self):
        cases = [
            ([10] * 16, [12, 12] + [10] * 14),  # four in total, max two
            ([10] * 16, [14] + [10] * 15),      # four in total, unavoidable max four
            ([10, 14] + [12] * 14, [14, 10] + [12] * 14),  # identical marginals, observed four
            ([10, 14] + [12] * 14, [10, 14] + [12] * 14),  # identical marginals, observed zero
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "capture.csv"
            capture(path, [row for j, (a, b) in enumerate(cases) for row in rows(j, a, b)])
            args = ("--capture", "cap", "chip", str(path))
            baseline = cli(*args)
            result = cli(*args, "--adc-bottleneck-limit", "2")
            impossible = cli(*args, "--adc-bottleneck-limit", "62")
            invalid = cli(*args, "--adc-bottleneck-limit", "63")
        for process in (baseline, result, impossible):
            self.assertEqual(process.returncode, 0, process.stderr)
        report = json.loads(result.stdout)
        diagnostic = report["captures"][0].pop("adc_bottleneck_sensitivity")
        self.assertEqual(report, json.loads(baseline.stdout))
        self.assertEqual(diagnostic, {
            "strict_limit_adc_codes": 2,
            "largest_observed_worst_lane_distance_adc_codes": 4,
            "largest_minimum_worst_lane_distance_adc_codes": 4,
            "largest_maximum_worst_lane_distance_adc_codes": 4,
            "address_groups_with_observed_exceedance": 2,
            "address_groups_with_unavoidable_exceedance": 1,
            "address_groups_with_possible_exceedance": 3,
            "address_groups_with_assignment_sensitive_exceedance": 2,
        })
        self.assertEqual(json.loads(impossible.stdout)["captures"][0]
                         ["adc_bottleneck_sensitivity"]["address_groups_with_possible_exceedance"], 0)
        self.assertEqual(invalid.returncode, 2)
        self.assertFalse(invalid.stdout)

    def test_exact_permutation_endpoints_and_all_threshold_counts(self):
        choices = tuple(product((2, 5, 9), repeat=3))
        for before, after in product(choices, repeat=2):
            group = {0: (None, dict(enumerate(zip(before, after))))}
            distances = [max(abs(x - y) for x, y in zip(before, order))
                         for order in permutations(after)]
            paired = max(abs(x - y) for x, y in zip(before, after))
            for limit in (0, 3, 4, 7):
                got = CHECK(group, limit)
                self.assertEqual(got["largest_observed_worst_lane_distance_adc_codes"], paired)
                self.assertEqual(got["largest_minimum_worst_lane_distance_adc_codes"], min(distances))
                self.assertEqual(got["largest_maximum_worst_lane_distance_adc_codes"], max(distances))
                self.assertEqual(got["address_groups_with_unavoidable_exceedance"],
                                 int(all(d > limit for d in distances)))
                self.assertEqual(got["address_groups_with_possible_exceedance"],
                                 int(any(d > limit for d in distances)))
                self.assertEqual(got["address_groups_with_assignment_sensitive_exceedance"],
                                 int(len({d > limit for d in distances}) == 2))
