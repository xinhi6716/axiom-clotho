from decimal import Decimal
from fractions import Fraction
import importlib.util
import json
from pathlib import Path
import random
from statistics import median_low
import tempfile
import unittest

from test_rram_two_read_capture_preflight import capture, cli


def load():
    path = Path(__file__).resolve().parents[1] / "tools/preflight_rram_two_read_capture.py"
    spec = importlib.util.spec_from_file_location("deletion_preflight", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.adc_elapsed_bracket_deletion


def brute(groups, gap):
    statuses = dict.fromkeys(("no_full_bracket", "fragile_to_single_deletion",
                              "robust_invariant_prediction", "robust_variable_prediction"), 0)
    maximum = None
    for held, (h, _) in groups.items():
        t = Fraction(h)
        donors = {a: (Fraction(d), tuple(end - start for start, end in pairs.values()))
                  for a, (d, pairs) in groups.items() if a != held}

        def pred(removed):
            remaining = [(v, ys) for a, (v, ys) in donors.items() if a != removed]
            l = max((v for v, _ in remaining if v < t and t - v <= Fraction(gap)), default=None)
            r = min((v for v, _ in remaining if t < v and v - t <= Fraction(gap)), default=None)
            if l is None or r is None:
                return None
            start = median_low(y for v, ys in remaining if v == l for y in ys)
            end = median_low(y for v, ys in remaining if v == r for y in ys)
            return start + (end - start) * (t - l) / (r - l)

        if pred(None) is None:
            statuses["no_full_bracket"] += 1
            continue
        results = [pred(other) for other in donors]
        if None in results:
            statuses["fragile_to_single_deletion"] += 1
        else:
            width = max(results) - min(results)
            statuses["robust_variable_prediction" if width else "robust_invariant_prediction"] += 1
            maximum = width if maximum is None else max(maximum, width)
    robust = statuses["robust_variable_prediction"] + statuses["robust_invariant_prediction"]
    return {
        "maximum_side_gap_seconds": format(gap, "f"),
        "address_groups_by_single_deletion_status": statuses,
        "robust_native_lane_pairs": robust * 16,
        "not_robust_native_lane_pairs": (len(groups) - robust) * 16,
        "largest_single_deletion_prediction_range_adc_codes_exact":
            None if maximum is None else str(maximum),
    }


def groups(rows):
    return {i: (Decimal(t), {lane: (33, 33 + shift) for lane in range(16)})
            for i, (t, shift) in enumerate(rows)}


class ElapsedBracketDeletionTest(unittest.TestCase):
    apply = staticmethod(load())

    def test_switch_to_backup_and_same_time_not_strict_support(self):
        data = groups([("0.97", -2), ("0.99", 0), ("1", 5), ("1.0", 8),
                       ("1.02", 4), ("1.03", 3)])
        for gap in (Decimal("0.03"), Decimal("0.029999999999999999999999999999")):
            self.assertEqual(self.apply(data, gap), brute(data, gap))
        self.assertIsNone(self.apply(data, Decimal("0.02"))
                          ["largest_single_deletion_prediction_range_adc_codes_exact"])

    def test_two_multi_address_buckets(self):
        data = groups([("0.99", 0), ("0.99", 4), ("1", 7), ("1.02", 8), ("1.02", 14)])
        r = self.apply(data, Decimal("0.02"))
        self.assertEqual(r, brute(data, Decimal("0.02")))
        self.assertEqual(r["largest_single_deletion_prediction_range_adc_codes_exact"], "8/3")
        self.assertEqual(r["robust_native_lane_pairs"], 16)

    def test_brute_force_delete_each_other_address(self):
        rng = random.Random(7654743)
        for _ in range(750):
            data = {a: (Decimal(f"0.99{rng.randrange(8):02d}"),
                        {lane: (rng.randint(2, 64), rng.randint(2, 64)) for lane in range(16)})
                    for a in rng.sample(range(10000), rng.randint(1, 20))}
            gap = Decimal(f"0.000{rng.randrange(1, 10)}")
            self.assertEqual(self.apply(data, gap), brute(data, gap))

    def test_cli_keeps_original_bracket_receipt(self):
        data = groups([("0.99", 0), ("0.99", 1), ("1", 2), ("1.01", 3), ("1.01", 4)])
        rows = [[a, lane, 1, str(t), start, end, "unused"]
                for a, (t, pairs) in data.items() for lane, (start, end) in pairs.items()]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "capture.csv"
            capture(p, rows)
            args = ("--capture", "one", "chip", str(p))
            option = "--diagnose-adc-elapsed-bracket-deletion"
            result = cli(*args, option, "--adc-elapsed-bracket-offset", "0.01")
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report["captures"][0].pop("adc_elapsed_bracket_deletion"),
                             brute(data, Decimal("0.01")))
            self.assertEqual(report, json.loads(cli(*args, "--adc-elapsed-bracket-offset", "0.01").stdout))
            self.assertEqual(cli(*args, option).returncode, 2)
