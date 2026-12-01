from collections import Counter
from decimal import Decimal
from fractions import Fraction
import importlib.util
import json
from pathlib import Path
import random
import tempfile
import unittest

from test_rram_two_read_capture_preflight import capture, cli


FLAG = "--adc-elapsed-past-window"
METHODS = ("past_window_offset", "pooled_shorter_offset", "persistence")
TIES = ("lower_error", "equal_error", "higher_error")


def load():
    path = Path(__file__).resolve().parents[1] / "tools" / "preflight_rram_two_read_capture.py"
    spec = importlib.util.spec_from_file_location("elapsed_past_window_preflight", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.adc_elapsed_past_window


def oracle(groups, radius, floor):
    radius_exact = Fraction(radius)
    roster = Counter()
    status = dict.fromkeys(("scored", "insufficient_local", "no_older_outside"), 0)
    losses = dict.fromkeys(METHODS, 0)
    compare = {m: dict.fromkeys(TIES, 0) for m in METHODS[1:]}
    for time, held in groups.values():
        other = [(t, d) for t, d in groups.values() if t < time]
        close = [delta for t, delta in other if Fraction(time) - Fraction(t) <= radius_exact]
        inside, outside = len(close), len(other) - len(close)
        roster[inside, outside] += 1
        if inside < floor:
            status["insufficient_local"] += 1
        elif outside == 0:
            status["no_older_outside"] += 1
        else:
            status["scored"] += 1

            def lower_median(samples):
                ordered = sorted(end - start for d in samples for start, end in d.values())
                return ordered[(len(ordered) - 1) // 2]

            predictions = [lower_median(close), lower_median(d for _, d in other), 0]
            errors = [sum(abs(end - start - pred) for start, end in held.values())
                      for pred in predictions]
            for m, error in zip(METHODS, errors):
                losses[m] += error
            for m, error in zip(METHODS[1:], errors[1:]):
                compare[m][TIES[0 if errors[0] < error else 2 if errors[0] > error else 1]] += 1
    return {
        "radius_seconds": format(radius, "f"),
        "minimum_local_donor_addresses": floor,
        "minimum_older_outside_donor_addresses": 1,
        "address_groups_by_past_window_status": status,
        "address_groups_by_local_outside_donor_counts": [
            {"local": i, "older_outside": o, "address_groups": n}
            for (i, o), n in sorted(roster.items())],
        "scored_native_lane_pairs": status["scored"] * 16,
        "unsupported_native_lane_pairs": (len(groups) - status["scored"]) * 16,
        "same_supported_lane_abs_error_sum_adc_codes": losses if status["scored"] else dict.fromkeys(METHODS),
        "past_window_address_comparisons": compare,
    }


def constant(items):
    return {a: (Decimal(t), {i: (33, 33 + shift) for i in range(16)})
            for a, t, shift in items}


class ElapsedPastWindowTest(unittest.TestCase):
    apply = staticmethod(load())

    def test_exact_boundary_and_equal_duration_donor_exclusion(self):
        groups = constant([(19, "0.99", -8), (29, "1.0", 10), (30, "1.00", 20),
                           (1, "1.01", 12), (73, "1.010000000000000000000000000001", 12)])
        radius = Decimal("0.01")
        report = self.apply(groups, radius, 1)
        self.assertEqual(report, oracle(groups, radius, 1))
        self.assertEqual(report["address_groups_by_past_window_status"],
                         {"scored": 2, "insufficient_local": 1, "no_older_outside": 2})
        self.assertIn({"local": 2, "older_outside": 1, "address_groups": 1},
                      report["address_groups_by_local_outside_donor_counts"])
        self.assertIn({"local": 1, "older_outside": 3, "address_groups": 1},
                      report["address_groups_by_local_outside_donor_counts"])

    def test_larger_and_equal_duration_offsets_are_never_fit_donors(self):
        groups = constant([(91, "0.981", -20), (22, "0.99", 6), (1, "1", 10),
                           (2, "1.00", -11), (43, "1.019", 26)])
        radius = Decimal("0.01")
        report = self.apply(groups, radius, 1)
        self.assertEqual(report, oracle(groups, radius, 1))
        self.assertEqual(report["scored_native_lane_pairs"], 32)
        self.assertEqual(report["same_supported_lane_abs_error_sum_adc_codes"],
                         {"past_window_offset": 336, "pooled_shorter_offset": 624,
                          "persistence": 336})
        early = dict(list(groups.items())[:-1])
        early_report = self.apply(early, radius, 1)
        self.assertEqual(report["same_supported_lane_abs_error_sum_adc_codes"],
                         early_report["same_supported_lane_abs_error_sum_adc_codes"])

    def test_random_pairwise_fraction_oracle(self):
        rng = random.Random(29015)
        for _ in range(720):
            groups = {a: (Decimal(f"0.99{rng.randrange(0, 30):02d}"),
                          {i: (rng.randint(2, 64), rng.randint(2, 64)) for i in range(16)})
                      for a in rng.sample(range(10000), rng.randrange(1, 31))}
            radius = Decimal(rng.randrange(1, 90)).scaleb(-4)
            floor = rng.randrange(1, 6)
            self.assertEqual(self.apply(groups, radius, floor), oracle(groups, radius, floor))

    def test_cli_opt_in_validation_and_reordering(self):
        groups = constant([(1, "0.986", 3), (2, "0.995", 12), (3, "1", -5)])
        rows = [[address, lane, 1, str(elapsed), start, end, "unused"]
                for address, (elapsed, pairs) in groups.items() for lane, (start, end) in pairs.items()]
        random.Random(64).shuffle(rows)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "capture.csv"
            capture(path, rows)
            args = ("--capture", "one", "chip", str(path))
            test = cli(*args, FLAG, "0.010", "1")
            self.assertEqual(test.returncode, 0, test.stderr)
            report = json.loads(test.stdout)
            scoped = report["captures"][0].pop("adc_elapsed_past_window")
            self.assertEqual(scoped, oracle(groups, Decimal("0.010"), 1))
            self.assertEqual(report, json.loads(cli(*args).stdout))
            for radius, floor in [("-0.1", "1"), ("1e-2", "1"), ("0.1", "0"),
                                  ("0", "1"), ("0.05", "1.5")]:
                self.assertEqual(cli(*args, FLAG, radius, floor).returncode, 2)
