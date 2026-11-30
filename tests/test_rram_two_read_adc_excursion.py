import json
from pathlib import Path
import random
import tempfile
import unittest

from test_rram_two_read_capture_preflight import capture, cli


def pairs(address, shifts):
    return [[address, lane, 1, "1.000", 30, 30 + shift, "unused"]
            for lane, shift in enumerate(shifts)]


class ADCExcursionConcentration(unittest.TestCase):
    def test_equal_lane_totals_concentrate_or_disperse_across_addresses(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = (Path(tmp) / f"{name}.csv" for name in ("concentrated", "dispersed"))
            capture(a, pairs(90, [8, -8] * 8) + pairs(40, [0] * 16))
            rows = pairs(90, [8, -8, 0, 0] * 4) + pairs(40, [0, 0, 8, -8] * 4)
            random.Random(17).shuffle(rows)
            capture(b, rows)
            args = ("--capture", "a", "chip1", str(a), "--capture", "b", "chip2", str(b))
            default = cli(*args)
            scored = cli(*args, "--adc-excursion-limit", "5")
        self.assertEqual(scored.returncode, 0, scored.stderr)
        report = json.loads(scored.stdout)
        concentrated, spread = (r.pop("adc_excursion_concentration") for r in report["captures"])
        self.assertEqual(report, json.loads(default.stdout))
        for row in report["captures"]:
            self.assertEqual(row["same_row_persistence_abs_error_sum_adc_codes"], 128)
        for result in (concentrated, spread):
            self.assertEqual(result["exceeding_lane_pairs"], 16)
            self.assertEqual(result["total_excess_above_limit_adc_codes"], 48)
        self.assertEqual(concentrated["address_groups_with_any_exceedance"], 1)
        self.assertEqual(spread["address_groups_with_any_exceedance"], 2)
        self.assertEqual(concentrated["max_address_group_excess_above_limit_adc_codes"], 48)
        self.assertEqual(spread["max_address_group_excess_above_limit_adc_codes"], 24)
        self.assertEqual(concentrated["address_group_counts_by_exceeding_lane_count"],
                         [1] + [0] * 15 + [1])
        self.assertEqual(spread["address_group_counts_by_exceeding_lane_count"],
                         [0] * 8 + [2] + [0] * 8)

    def test_threshold_boundaries_against_independent_tally(self):
        rng = random.Random(20261130)
        group_rows = [
            [[a, i, 1, "1", rng.randrange(2, 65), rng.randrange(2, 65), "unused"]
             for i in range(16)] for a in range(100)
        ]
        group_rows.extend((pairs(100, [0, 5, -5, 6] * 4),
                           [[101, i, 1, "1", 2 + 62 * (i % 2),
                             64 - 62 * (i % 2), "unused"] for i in range(16)]))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.csv"
            capture(path, [r for group in group_rows for r in group])
            for limit in (0, 1, 5, 12, 18, 32, 60, 61, 62):
                with self.subTest(limit=limit):
                    scored = cli("--capture", "a", "chip", str(path),
                                 "--adc-excursion-limit", str(limit))
                    self.assertEqual(scored.returncode, 0, scored.stderr)
                    result = json.loads(scored.stdout)["captures"][0]["adc_excursion_concentration"]
                    counts = []
                    margins = []
                    for block in group_rows:
                        slack = [max(row[4], row[5]) - (min(row[4], row[5]) + limit) for row in block]
                        failures = [s for s in slack if s > 0]
                        counts.append(len(failures))
                        margins.append(sum(failures))
                    self.assertEqual(result["declared_abs_change_limit_adc_codes"], limit)
                    self.assertEqual(result["address_group_counts_by_exceeding_lane_count"],
                                     [counts.count(i) for i in range(17)])
                    self.assertEqual(result["exceeding_lane_pairs"], sum(counts))
                    self.assertEqual(result["address_groups_with_any_exceedance"], len(counts) - counts.count(0))
                    self.assertEqual(result["total_excess_above_limit_adc_codes"], sum(margins))
                    self.assertEqual(result["max_address_group_excess_above_limit_adc_codes"], max(margins))

    def test_invalid_limit_or_incomplete_capture_has_no_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.csv"
            capture(path, pairs(7, [2] * 16))
            for limit in ("63", "-1", "+5", "2.5", "١"):
                with self.subTest(limit=limit):
                    scored = cli("--capture", "a", "chip", str(path), f"--adc-excursion-limit={limit}")
                    self.assertEqual(scored.returncode, 2)
                    self.assertFalse(scored.stdout)
            capture(path, pairs(7, [2] * 15))
            scored = cli("--capture", "a", "chip", str(path), "--adc-excursion-limit", "5")
            self.assertEqual(scored.returncode, 2)
            self.assertFalse(scored.stdout)
