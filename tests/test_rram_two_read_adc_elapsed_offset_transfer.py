from fractions import Fraction
import json
from pathlib import Path
import random
import tempfile
import unittest

from test_rram_two_read_capture_preflight import capture, cli

FLAG = "--diagnose-adc-elapsed-offset-transfer"
METHODS = ("nearest_elapsed_offset", "pooled_offset", "persistence")
STRATA = ("exact_time", "interior_nearest", "interior_equidistant",
          "below_training_time_range", "above_training_time_range")


def oracle(groups):
    strata = dict.fromkeys(STRATA, 0)
    stats = dict.fromkeys(METHODS, 0)
    comparison = {m: dict.fromkeys(("lower_error", "equal_error", "higher_error"), 0)
                  for m in METHODS[1:]}
    for index, (_, raw_time, held) in enumerate(groups):
        time = Fraction(raw_time)
        others = [(Fraction(t), shifts) for i, (_, t, shifts) in enumerate(groups) if i != index]
        if not others:
            continue
        distances = [abs(time - t) for t, _ in others]
        best = min(distances)
        donors = [(t, shifts) for (t, shifts), diff in zip(others, distances) if diff == best]
        if best == 0:
            stratum = "exact_time"
        elif all(t > time for t, _ in others):
            stratum = "below_training_time_range"
        elif all(t < time for t, _ in others):
            stratum = "above_training_time_range"
        elif len({t for t, _ in donors}) == 2:
            stratum = "interior_equidistant"
        else:
            stratum = "interior_nearest"
        strata[stratum] += 1
        donor_offsets = sorted(v for _, row in donors for v in row)
        ordinary_offsets = sorted(v for _, row in others for v in row)
        offsets = (donor_offsets[(len(donor_offsets) - 1) // 2],
                   ordinary_offsets[(len(ordinary_offsets) - 1) // 2], 0)
        loss = [sum(abs(v - m) for v in held) for m in offsets]
        for m, score in zip(METHODS, loss):
            stats[m] += score
        for m, ref in zip(METHODS[1:], loss[1:]):
            comparison[m]["lower_error" if loss[0] < ref else
                          "higher_error" if loss[0] > ref else "equal_error"] += 1
    n = sum(strata.values())
    return {"scored_address_groups": n, "unsupported_address_groups": len(groups) - n,
            "scored_native_lane_pairs": n * 16, "address_groups_by_elapsed_support": strata,
            "abs_error_sum_adc_codes": stats if n else dict.fromkeys(METHODS),
            "nearest_elapsed_address_comparisons": comparison}


class ElapsedOffsetTransfer(unittest.TestCase):
    def check_case(self, groups, *, check_disabled=False):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "capture.csv"
            rows = [[addr, lane, 1, time, 33, 33 + v, "unused"]
                    for addr, time, values in groups for lane, v in enumerate(values)]
            random.Random(901).shuffle(rows)
            capture(path, rows)
            args = ("--capture", "id", "chip", str(path))
            actual = cli(*args, FLAG)
            self.assertEqual(actual.returncode, 0, actual.stderr)
            report = json.loads(actual.stdout)
            scoped = report["captures"][0].pop("adc_elapsed_offset_transfer")
            self.assertEqual(scoped, oracle(groups))
            if check_disabled:
                legacy = cli(*args)
                self.assertEqual(legacy.returncode, 0, legacy.stderr)
                self.assertEqual(report, json.loads(legacy.stdout))
            return scoped

    def test_equal_times_boundary_and_equidistant_pooling(self):
        result = self.check_case([(9, "1.0", [1] * 16), (22, "0.99", [-8] * 16),
                                  (18, "1.01", [12] * 16), (40, "1.0100", [20] * 16)],
                                 check_disabled=True)
        self.assertEqual(result["address_groups_by_elapsed_support"],
                         dict(zip(STRATA, (2, 0, 1, 1, 0))))

    def test_thirtieth_decimal_place_breaks_otherwise_equal_distance(self):
        result = self.check_case([(1, "0.990000000000000000000000000001", [-8] * 16),
                                  (2, "1", [8] * 16), (3, "1.01", [8] * 16)])
        self.assertEqual(result["address_groups_by_elapsed_support"]["interior_nearest"], 1)
        self.assertEqual(result["address_groups_by_elapsed_support"]["interior_equidistant"], 0)
        result = self.check_case([(987, "1", [4] * 16)])
        self.assertEqual(result["unsupported_address_groups"], 1)
        self.assertTrue(all(v is None for v in result["abs_error_sum_adc_codes"].values()))

    def test_random_sparse_addresses_independent_exhaustive_donor_scan(self):
        r = random.Random(615)
        for trial in range(40):
            n = r.randrange(1, 14)
            groups = [(a, f"{x // 1000}.{x % 1000:03}",
                       [r.randrange(-31, 32) for _ in range(16)])
                      for a, x in zip(r.sample(range(9500), n),
                                      r.choices(range(981, 1020), k=n))]
            with self.subTest(trial=trial):
                self.check_case(groups)
