from itertools import permutations, product
import json
from pathlib import Path
import random
import runpy
import tempfile
import unittest

from test_rram_two_read_adc_bank_contrast import rows
from test_rram_two_read_capture_preflight import capture, cli

TOOL = Path(__file__).resolve().parents[1] / "tools" / "preflight_rram_two_read_capture.py"
FLOW = runpy.run_path(str(TOOL))["adc_threshold_flow"]


class ADCThresholdFlow(unittest.TestCase):
    def test_movement_hidden_by_histogram_and_opposite_addresses(self):
        before = [[20, 25] + [21] * 14, [2] * 16, [64] * 16, [30] * 16]
        after = [[25, 20] + [21] * 14, [64] * 16, [2] * 16, [30] * 16]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "capture.csv"
            capture(path, [row for j, (a, b) in enumerate(zip(before, after))
                           for row in rows(j, a, b)])
            args = ("--capture", "cap", "chip", str(path))
            old = cli(*args)
            audited = cli(*args, "--diagnose-adc-threshold-flow")
        self.assertEqual(old.returncode, 0, old.stderr)
        self.assertEqual(audited.returncode, 0, audited.stderr)
        full = json.loads(audited.stdout)
        result = full["captures"][0].pop("adc_threshold_flow")
        self.assertEqual(full, json.loads(old.stdout))
        self.assertEqual(result["marginal_minimum_total_absolute_distance_adc_codes"], 1984)
        self.assertEqual(result["paired_total_absolute_distance_adc_codes"], 1994)
        self.assertEqual(result["opposed_crossing_pairs_summed_over_thresholds"], 5)
        self.assertEqual(result["address_groups_with_opposed_crossings"], 1)
        self.assertEqual(result["address_groups_with_unchanged_histogram_but_moving_lanes"], 1)
        self.assertEqual(full["captures"][0]["same_row_persistence_abs_error_sum_adc_codes"], 1994)

    def test_exact_minimum_from_exhaustive_tiny_matchings(self):
        values = list(product((2, 3, 7), repeat=3))
        for before, after in product(values, repeat=2):
            paired = sum(abs(a - b) for a, b in zip(before, after))
            optimal = min(sum(abs(a - b) for a, b in zip(before, alternative))
                          for alternative in permutations(after))
            got = FLOW({0: (None, dict(enumerate(zip(before, after))))})
            self.assertEqual(got["paired_total_absolute_distance_adc_codes"], paired)
            self.assertEqual(got["marginal_minimum_total_absolute_distance_adc_codes"], optimal)
            self.assertEqual(2 * got["opposed_crossing_pairs_summed_over_thresholds"], paired - optimal)
            self.assertEqual(got["address_groups_with_unchanged_histogram_but_moving_lanes"],
                             int(optimal == 0 and paired > 0))

    def test_seeded_full_groups_sorted_quantile_reference(self):
        rng = random.Random(19323)
        batches = [[([rng.randrange(2, 65) for _ in range(16)],
                     [rng.randrange(2, 65) for _ in range(16)]) for _ in range(9)]
                   for _ in range(20)]
        for batch in batches:
            expected = [(sum(abs(x - y) for x, y in zip(a, b)),
                         sum(abs(x - y) for x, y in zip(sorted(a), sorted(b)))) for a, b in batch]
            got = FLOW({j: (None, dict(enumerate(zip(a, b)))) for j, (a, b) in enumerate(batch)})
            self.assertEqual(got["marginal_minimum_total_absolute_distance_adc_codes"],
                             sum(m for _, m in expected))
            self.assertEqual(got["paired_total_absolute_distance_adc_codes"], sum(p for p, _ in expected))
            self.assertEqual(got["address_groups_with_opposed_crossings"], sum(p > m for p, m in expected))
