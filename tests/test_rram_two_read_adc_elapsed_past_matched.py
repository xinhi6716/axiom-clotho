from collections import Counter
from decimal import Decimal
from fractions import Fraction
import json
from pathlib import Path
import random
from statistics import median_low
import tempfile
import unittest

from test_rram_two_read_adc_elapsed_past_window import constant, load
from test_rram_two_read_capture_preflight import capture, cli


FLAG = "--diagnose-adc-elapsed-past-matched"
METHODS = ("past_window_offset", "count_matched_older_offset",
           "pooled_shorter_offset", "persistence")
STATUSES = ("scored", "insufficient_local", "insufficient_older_outside", "tied_outside_cutoff")
OUTCOMES = ("lower_error", "equal_error", "higher_error")


def brute(groups, radius, minimum):
    support = Counter()
    statuses = dict.fromkeys(STATUSES, 0)
    totals = dict.fromkeys(METHODS, 0)
    comparisons = {name: dict.fromkeys(OUTCOMES, 0) for name in METHODS[1:]}
    q = Fraction(radius)
    for elapsed, held in groups.values():
        local = [d for v, d in groups.values() if 0 < Fraction(elapsed) - Fraction(v) <= q]
        outside = [(v, d) for v, d in groups.values() if Fraction(elapsed) - Fraction(v) > q]
        outside.sort(key=lambda row: row[0], reverse=True)
        k = len(local)
        support[k, len(outside)] += 1
        if k < minimum:
            statuses[STATUSES[1]] += 1
        elif len(outside) < k:
            statuses[STATUSES[2]] += 1
        elif len(outside) > k and outside[k - 1][0] == outside[k][0]:
            statuses[STATUSES[3]] += 1
        else:
            statuses[STATUSES[0]] += 1

            def offset(data):
                return median_low(end - start for lanes in data for start, end in lanes.values())

            older = [d for _, d in outside]
            predictions = offset(local), offset(older[:k]), offset(local + older), 0
            losses = [sum(abs(end - start - pred) for start, end in held.values())
                      for pred in predictions]
            for name, loss in zip(METHODS, losses):
                totals[name] += loss
            for name, loss in zip(METHODS[1:], losses[1:]):
                comparisons[name][OUTCOMES[0 if losses[0] < loss else
                                           2 if losses[0] > loss else 1]] += 1
    return {
        "radius_seconds": format(radius, "f"),
        "minimum_local_donor_addresses": minimum,
        "older_outside_donor_count": "equal_to_local",
        "older_outside_tie_at_cutoff": "unsupported",
        "address_groups_by_past_window_status": statuses,
        "address_groups_by_local_outside_donor_counts": [
            {"local": k, "older_outside": n, "address_groups": count}
            for (k, n), count in sorted(support.items())],
        "scored_native_lane_pairs": statuses["scored"] * 16,
        "unsupported_native_lane_pairs": (len(groups) - statuses["scored"]) * 16,
        "same_supported_lane_abs_error_sum_adc_codes":
            totals if statuses["scored"] else dict.fromkeys(METHODS),
        "past_window_address_comparisons": comparisons,
    }


class ElapsedPastMatchedTest(unittest.TestCase):
    apply = staticmethod(load())

    def test_cutoff_tie_is_unsupported_but_whole_bucket_is_eligible(self):
        data = constant([(1, "0.960", 21), (2, "0.980", -8), (3, "0.9800", 14),
                         (4, "0.990", 7), (5, "1.000", 10), (6, "1.001", 1)])
        radius = Decimal("0.012")
        r = self.apply(data, radius, 1, matched=True)
        self.assertEqual(r, brute(data, radius, 1))
        self.assertEqual(r["address_groups_by_past_window_status"],
                         dict(zip(STATUSES, (1, 3, 1, 1))))
        self.assertEqual(r["same_supported_lane_abs_error_sum_adc_codes"],
                         dict(zip(METHODS, (96, 144, 144, 16))))

    def test_support_change_never_selects_held_or_equal_duration(self):
        radius = Decimal("0.01")
        data = constant([(1, "0.960", 2), (2, "0.970", 3), (3, "0.990", 4),
                         (4, "0.990000000000000000000000000001", 5),
                         (5, "1", 6), (6, "1.00", 14), (7, "1.01", 28),
                         (8, "1.010000000000000000000000000001", -18)])
        self.assertEqual(self.apply(data, radius, 1, matched=True), brute(data, radius, 1))
        self.assertEqual(self.apply(dict(reversed(list(data.items()))), radius, 1, matched=True),
                         brute(data, radius, 1))

    def test_apparent_pooled_gain_can_disappear_with_count_matching(self):
        data = constant([(1, "0.982", -8), (2, "0.983", -8), (3, "0.984", -8),
                         (4, "0.985", -8), (5, "0.988", 12),
                         (6, "0.999", 12), (7, "1.005", 12)])
        radius = Decimal("0.010")
        result = self.apply(data, radius, 1, matched=True)
        self.assertEqual(result, brute(data, radius, 1))
        self.assertEqual(result["scored_native_lane_pairs"], 16)
        self.assertEqual(result["same_supported_lane_abs_error_sum_adc_codes"],
                         dict(zip(METHODS, (0, 0, 320, 192))))

    def test_random_brute_force_and_rolling_window_eviction(self):
        rng = random.Random(432571)
        for _ in range(650):
            data = {a: (Decimal(f"0.9{rng.randrange(100):02d}"),
                        {lane: (rng.randint(2, 64), rng.randint(2, 64)) for lane in range(16)})
                    for a in rng.sample(range(10000), rng.randrange(1, 38))}
            radius = Decimal(rng.randrange(1, 35)).scaleb(-3)
            minimum = rng.randrange(1, 6)
            self.assertEqual(self.apply(data, radius, minimum, matched=True), brute(data, radius, minimum))

    def test_cli_reports_control_separately_without_changing_past_window(self):
        data = constant([(1, "0.981", 4), (2, "0.985", 0), (3, "0.99", -6),
                         (4, "1.00", 5), (5, "1.01", -6)])
        rows = [[address, lane, 1, str(elapsed), x, y, "unused"]
                for address, (elapsed, pairs) in data.items() for lane, (x, y) in pairs.items()]
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "synthetic.csv"
            capture(src, rows)
            base_cmd = ["--capture", "cap", "chip", str(src)]
            bad = cli(*base_cmd, FLAG)
            self.assertEqual(bad.returncode, 2)
            self.assertIn("requires --adc-elapsed-past-window", bad.stderr)
            past = ["--adc-elapsed-past-window", "0.011", "1"]
            plain = cli(*base_cmd, *past)
            matched = cli(*base_cmd, *past, FLAG)
            self.assertEqual(plain.returncode, 0, plain.stderr)
            self.assertEqual(matched.returncode, 0, matched.stderr)
            plain_capture = json.loads(plain.stdout)["captures"][0]
            matched_capture = json.loads(matched.stdout)["captures"][0]
            self.assertEqual(matched_capture.pop("adc_elapsed_past_matched"),
                             brute(data, Decimal("0.011"), 1))
            self.assertEqual(plain_capture, matched_capture)


if __name__ == "__main__":
    unittest.main()
