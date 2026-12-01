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


FLAG = "--adc-elapsed-window-offset"
METHODS = ("elapsed_window_offset", "pooled_offset", "persistence")
TIES = ("lower_error", "equal_error", "higher_error")


def load():
    path = Path(__file__).resolve().parents[1] / "tools" / "preflight_rram_two_read_capture.py"
    spec = importlib.util.spec_from_file_location("elapsed_window_preflight", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.adc_elapsed_window_offset


def oracle(groups, radius, floor):
    radius_exact = Fraction(radius)
    roster = Counter()
    status = dict.fromkeys(("scored", "insufficient_inside", "no_outside"), 0)
    losses = dict.fromkeys(METHODS, 0)
    compare = {m: dict.fromkeys(TIES, 0) for m in METHODS[1:]}
    for address, (time, held) in groups.items():
        other = [(t, d) for a, (t, d) in groups.items() if a != address]
        close = [delta for t, delta in other if abs(Fraction(t) - Fraction(time)) <= radius_exact]
        inside, outside = len(close), len(other) - len(close)
        roster[inside, outside] += 1
        if inside < floor:
            status["insufficient_inside"] += 1
        elif outside == 0:
            status["no_outside"] += 1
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
        "minimum_inside_donor_addresses": floor,
        "minimum_outside_donor_addresses": 1,
        "address_groups_by_window_status": status,
        "address_groups_by_inside_outside_donor_counts": [
            {"inside": i, "outside": o, "address_groups": n}
            for (i, o), n in sorted(roster.items())],
        "scored_native_lane_pairs": status["scored"] * 16,
        "unsupported_native_lane_pairs": (len(groups) - status["scored"]) * 16,
        "same_supported_lane_abs_error_sum_adc_codes": losses if status["scored"] else dict.fromkeys(METHODS),
        "elapsed_window_address_comparisons": compare,
    }


def constant(items):
    return {a: (Decimal(t), {i: (33, 33 + shift) for i in range(16)})
            for a, t, shift in items}


class ElapsedWindowTest(unittest.TestCase):
    apply = staticmethod(load())

    def test_exact_closed_boundary_and_strata(self):
        groups = constant([(19, "0.99", -8), (29, "1.0", 10),
                           (1, "1.01", 12), (73, "1.010000000000000000000000000001", 12)])
        radius = Decimal("0.01")
        r = self.apply(groups, radius, 1)
        self.assertEqual(r, oracle(groups, radius, 1))
        self.assertEqual(r["address_groups_by_window_status"],
                         {"scored": 4, "insufficient_inside": 0, "no_outside": 0})
        self.assertEqual(r["address_groups_by_inside_outside_donor_counts"], [
            {"inside": 1, "outside": 2, "address_groups": 2},
            {"inside": 2, "outside": 1, "address_groups": 2},
        ])

    def test_all_donors_inside_and_no_donors_are_unscored(self):
        groups = constant([(1, "1", 3), (2, "1.00", 10), (3, "1.01", 1)])
        for radius, floor, yes, insufficient, no_outside in (
            ("0", 1, 2, 1, 0), ("0.10", 1, 0, 0, 3), ("0.1", 3, 0, 3, 0),
        ):
            result = self.apply(groups, Decimal(radius), floor)
            self.assertEqual(result["address_groups_by_window_status"],
                             {"scored": yes, "insufficient_inside": insufficient, "no_outside": no_outside})
            if not yes:
                self.assertEqual(result["same_supported_lane_abs_error_sum_adc_codes"], dict.fromkeys(METHODS))

    def test_random_pairwise_oracle(self):
        rng = random.Random(8215)
        for _ in range(180):
            groups = {a: (Decimal(f"0.99{rng.randrange(0, 40):02d}"),
                          {i: (rng.randint(2, 64), rng.randint(2, 64)) for i in range(16)})
                      for a in rng.sample(range(10000), rng.randrange(1, 25))}
            radius = Decimal(f"0.00{rng.randrange(0, 80):02d}")
            floor = rng.randrange(1, 6)
            self.assertEqual(self.apply(groups, radius, floor), oracle(groups, radius, floor))

    def test_cli_opt_in_and_validation(self):
        groups = constant([(29, "1", 3), (2, "1.00", 12), (61, "1.01", -5)])
        rows = [[address, lane, 1, str(elapsed), start, end, "unused"]
                for address, (elapsed, pairs) in groups.items() for lane, (start, end) in pairs.items()]
        random.Random(47).shuffle(rows)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "capture.csv"
            capture(path, rows)
            args = ("--capture", "one", "chip", str(path))
            test = cli(*args, FLAG, "0.000", "1")
            self.assertEqual(test.returncode, 0, test.stderr)
            report = json.loads(test.stdout)
            scoped = report["captures"][0].pop("adc_elapsed_window_offset")
            self.assertEqual(scoped, oracle(groups, Decimal("0.000"), 1))
            self.assertEqual(report, json.loads(cli(*args).stdout))
            for radius, floor in [("-0.1", "1"), ("1e-2", "1"), ("0.1", "0"), ("0", "1.5")]:
                self.assertEqual(cli(*args, FLAG, radius, floor).returncode, 2)
