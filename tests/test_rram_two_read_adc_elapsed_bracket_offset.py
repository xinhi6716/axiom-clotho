from decimal import Decimal
from fractions import Fraction
import importlib.util
import json
from math import fsum
from pathlib import Path
import random
import tempfile
import unittest

from test_rram_two_read_capture_preflight import capture, cli


FLAG = "--adc-elapsed-bracket-offset"
METHODS = ("bracket_interpolated_offset", "bracket_nearest_offset",
           "pooled_offset", "persistence")
LABELS = ("lower_error", "equal_error", "higher_error")


def load():
    path = Path(__file__).resolve().parents[1] / "tools" / "preflight_rram_two_read_capture.py"
    spec = importlib.util.spec_from_file_location("bracket_offset_preflight", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.adc_elapsed_bracket_offset


def oracle(groups, limit):
    totals = {m: [] for m in METHODS}
    compare = {m: dict.fromkeys(LABELS, 0) for m in METHODS[1:]}
    statuses = dict.fromkeys(("scored", "missing_strict_side", "side_gap_exceeds_limit"), 0)
    for key, (t, values) in groups.items():
        donors = [(Fraction(time) - Fraction(t), list(pairs.values()))
                  for other, (time, pairs) in groups.items() if key != other]
        left = [dt for dt, _ in donors if dt < 0]
        right = [dt for dt, _ in donors if dt > 0]
        if not left or not right:
            statuses["missing_strict_side"] += 1
            continue
        l, r = max(left), min(right)
        if max(-l, r) > Fraction(limit):
            statuses["side_gap_exceeds_limit"] += 1
            continue

        def lower_median(predicate):
            shifts = sorted(end - start for dt, pairs in donors if predicate(dt)
                            for start, end in pairs)
            return shifts[(len(shifts) - 1) // 2]

        lm = lower_median(lambda x: x == l)
        rm = lower_median(lambda x: x == r)
        near = lower_median(lambda x: x in (l, r) and abs(x) == min(-l, r))
        pooled = lower_median(lambda x: True)
        slope = Fraction(rm - lm) / (r - l)
        predictions = (lm - slope * l, near, pooled, 0)
        losses = [sum(abs(end - start - v) for start, end in values.values())
                  for v in predictions]
        for m, loss in zip(METHODS, losses):
            totals[m].append(float(loss))
        for m, loss in zip(METHODS[1:], losses[1:]):
            compare[m][LABELS[0 if losses[0] < loss else 2 if losses[0] > loss else 1]] += 1
        statuses["scored"] += 1
    return {
        "maximum_side_gap_seconds": format(limit, "f"),
        "address_groups_by_bracket_status": statuses,
        "scored_native_lane_pairs": statuses["scored"] * 16,
        "unsupported_native_lane_pairs": (len(groups) - statuses["scored"]) * 16,
        "same_supported_lane_abs_error_sum_adc_codes_approx":
            {m: fsum(xs) if xs else None for m, xs in totals.items()},
        "elapsed_bracket_address_comparisons_exact": compare,
    }


def constant(rows):
    return {a: (Decimal(t), {i: (33, 33 + shift) for i in range(16)}) for a, t, shift in rows}


class ElapsedBracketTest(unittest.TestCase):
    apply = staticmethod(load())

    def test_unequal_gap_exact_interpolation_and_no_extrapolation(self):
        groups = constant([(73, "0.99", -2), (17, "1", 1), (35, "1.02", 7)])
        gap = Decimal("0.02")
        r = self.apply(groups, gap)
        self.assertEqual(r, oracle(groups, gap))
        self.assertEqual(r["address_groups_by_bracket_status"],
                         {"scored": 1, "missing_strict_side": 2, "side_gap_exceeds_limit": 0})
        self.assertEqual(r["same_supported_lane_abs_error_sum_adc_codes_approx"],
                         dict(zip(METHODS, (0, 48, 48, 16))))

    def test_gap_one_last_decimal_digit_outside_and_same_time(self):
        g = Decimal("0.01")
        groups = constant([(1, "0.99", 0), (9, "1", 4), (7, "1.00", 29),
                           (2, "1.010000000000000000000000000001", 8)])
        r = self.apply(groups, g)
        self.assertEqual(r, oracle(groups, g))
        self.assertEqual(r["address_groups_by_bracket_status"]["side_gap_exceeds_limit"], 2)
        self.assertEqual(r["same_supported_lane_abs_error_sum_adc_codes_approx"], dict.fromkeys(METHODS))

    def test_donor_bucket_balance_oracle(self):
        rng = random.Random(56224)
        for _ in range(300):
            groups = {a: (Decimal(f"0.99{rng.randrange(0, 90):02d}"),
                          {i: (rng.randint(2, 64), rng.randint(2, 64)) for i in range(16)})
                      for a in rng.sample(range(10000), rng.randrange(1, 24))}
            gap = Decimal(f"0.00{rng.randrange(1, 99):02d}")
            self.assertEqual(self.apply(groups, gap), oracle(groups, gap))

    def test_cli_default_is_unchanged(self):
        groups = constant([(1, "0.99", 0), (3, "1", 4), (2, "1.01", 8)])
        rows = [[address, lane, 1, str(elapsed), start, end, "unused"]
                for address, (elapsed, pairs) in groups.items() for lane, (start, end) in pairs.items()]
        random.Random(81).shuffle(rows)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "capture.csv"
            capture(path, rows)
            args = ("--capture", "one", "chip", str(path))
            result = cli(*args, FLAG, "0.01")
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report["captures"][0].pop("adc_elapsed_bracket_offset"),
                             oracle(groups, Decimal("0.01")))
            self.assertEqual(report, json.loads(cli(*args).stdout))
            for val in ("0", "-0.01", "1e-2"):
                self.assertEqual(cli(*args, FLAG, val).returncode, 2)
