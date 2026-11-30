import json
from pathlib import Path
import random
import statistics
import tempfile
import unittest

from test_rram_two_read_capture_preflight import capture, cli

FLAG = "--diagnose-adc-offset-transfer"
KEY = "adc_offset_transfer"


def native_rows(groups):
    return [[address, lane, 1, "1.000", start, stop, ""]
            for address, lanes in enumerate(groups)
            for lane, (start, stop) in enumerate(lanes)]


class ADCOffsetTransfer(unittest.TestCase):
    def test_identical_common_mode_diagnostics_hide_opposite_lane_transfer(self):
        shifts = [(30, 33), (30, 27)] * 8
        stationary = [shifts] * 4
        oscillating = [shifts, shifts[::-1]] * 2
        with tempfile.TemporaryDirectory() as tmp:
            a, b = (Path(tmp) / name for name in ("stationary.csv", "oscillating.csv"))
            capture(a, native_rows(stationary))
            capture(b, native_rows(oscillating))
            args = ("--capture", "stable", "A", str(a), "--capture", "unstable", "A", str(b),
                    "--diagnose-adc-common-mode", "--diagnose-adc-code-boundaries",
                    "--diagnose-adc-ordinal-stability")
            default, enabled = cli(*args), cli(*args, FLAG)
        self.assertEqual((default.returncode, enabled.returncode), (0, 0), default.stderr + enabled.stderr)
        observed = json.loads(enabled.stdout)
        stable, oscillating = (entry.pop(KEY) for entry in observed["captures"])
        self.assertEqual(observed, json.loads(default.stdout))
        one, two = observed["captures"]
        self.assertEqual({k: v for k, v in one.items() if k != "capture_id"},
                         {k: v for k, v in two.items() if k != "capture_id"})
        self.assertEqual(stable["abs_error_sum_adc_codes"],
                         {"persistence": 192, "pooled_offset": 192, "same_lane_offset": 0})
        self.assertEqual(oscillating["abs_error_sum_adc_codes"],
                         {"persistence": 192, "pooled_offset": 192, "same_lane_offset": 384})
        self.assertEqual(stable["address_group_comparisons"]["same_lane_vs_pooled"],
                         {"lower_error": 4, "equal_error": 0, "higher_error": 0})
        self.assertEqual(oscillating["address_group_comparisons"]["same_lane_vs_pooled"],
                         {"lower_error": 0, "equal_error": 0, "higher_error": 4})

    def test_singletons_do_not_train_across_captures_even_on_same_declared_chip(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = (Path(tmp) / name for name in ("one.csv", "two.csv"))
            capture(a, native_rows([[(20, 21)] * 16]))
            capture(b, native_rows([[(20, 22)] * 16]))
            result = cli("--capture", "a", "chip", str(a), "--capture", "b", "chip", str(b), FLAG)
        self.assertEqual(result.returncode, 0, result.stderr)
        for entry in json.loads(result.stdout)["captures"]:
            diagnostic = entry[KEY]
            self.assertEqual(diagnostic["scored_address_groups"], 0)
            self.assertEqual(diagnostic["scored_native_lane_pairs"], 0)
            self.assertIsNone(diagnostic["fit_address_groups_per_scored_group"])
            self.assertTrue(all(value is None for value in diagnostic["abs_error_sum_adc_codes"].values()))
            self.assertTrue(all(not sum(value.values())
                                for value in diagnostic["address_group_comparisons"].values()))

    def test_independent_resorting_oracle_including_ties_and_extreme_codes(self):
        rng = random.Random(93719)
        counts = [2, 3, 4, 9, 40, 63, 80]
        with tempfile.TemporaryDirectory() as tmp:
            args, expected = [], []
            for n in counts:
                code_choices = [2, 3, 16, 30, 30, 31, 63, 64]
                groups = [[tuple(rng.choices(code_choices, k=2)) for _ in range(16)] for _ in range(n)]
                shifts = [[b - a for a, b in xs] for xs in groups]
                scores = []
                for addr, vector in enumerate(shifts):
                    training = shifts[:addr] + shifts[addr + 1:]
                    pooled = statistics.median_low([value for row in training for value in row])
                    lane_fit = list(map(statistics.median_low, zip(*training)))
                    scores.append([sum(abs(actual - fitted) for actual, fitted in zip(vector, offsets))
                                   for offsets in ([0] * 16, [pooled] * 16, lane_fit)])
                expected.append(scores)
                obs = native_rows(groups)
                rng.shuffle(obs)
                path = Path(tmp) / f"case{n}.csv"
                capture(path, obs)
                args.extend(("--capture", f"c{n}", "chip", str(path)))
            result = cli(*args, FLAG)
        self.assertEqual(result.returncode, 0, result.stderr)
        for entry, scores in zip(json.loads(result.stdout)["captures"], expected, strict=True):
            diagnostic = entry[KEY]
            n = len(scores)
            self.assertEqual(diagnostic["scored_address_groups"], n)
            self.assertEqual(diagnostic["scored_native_lane_pairs"], 16 * n)
            self.assertEqual(diagnostic["fit_address_groups_per_scored_group"], n - 1)
            self.assertEqual(diagnostic["abs_error_sum_adc_codes"],
                             dict(zip(("persistence", "pooled_offset", "same_lane_offset"),
                                      map(sum, zip(*scores)))))
            for key, candidate, baseline in (("pooled_vs_persistence", 1, 0),
                                              ("same_lane_vs_persistence", 2, 0),
                                              ("same_lane_vs_pooled", 2, 1)):
                delta = [row[candidate] - row[baseline] for row in scores]
                self.assertEqual(diagnostic["address_group_comparisons"][key],
                                 {"lower_error": sum(d < 0 for d in delta),
                                  "equal_error": delta.count(0),
                                  "higher_error": sum(d > 0 for d in delta)})
