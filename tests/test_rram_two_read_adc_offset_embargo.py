import json
from pathlib import Path
import random
from statistics import median_low
import tempfile
import unittest

from test_rram_two_read_capture_preflight import capture, cli

FLAG = "--adc-offset-embargo-radius"
METHODS = ("pooled_offset", "same_lane_offset")
OUTCOMES = ("lower_error", "equal_error", "higher_error")


def rows(groups):
    return [(address, lane, 1, "1.00", start, end, "")
            for address, pairs in groups.items() for lane, (start, end) in enumerate(pairs)]


def oracle(groups, radius):
    offsets = {addr: [b - a for a, b in pairs] for addr, pairs in groups.items()}
    training_sizes = {}
    totals = [{name: 0 for name in METHODS} for _ in range(2)]
    transitions = {name: {before: dict.fromkeys(OUTCOMES, 0) for before in OUTCOMES}
                   for name in METHODS}
    persist = scored = unsupported = 0

    def comparison(a, b):
        if a < b:
            return "lower_error"
        if a > b:
            return "higher_error"
        return "equal_error"

    for addr, held in offsets.items():
        samples = ([v for other, v in offsets.items() if addr != other],
                   [v for other, v in offsets.items() if abs(addr - other) > radius])
        n = len(samples[1])
        training_sizes[str(n)] = training_sizes.get(str(n), 0) + 1
        if not n:
            unsupported += 1
            continue
        scored += 1
        ref = sum(map(abs, held))
        persist += ref
        by_method = {}
        for split, fit in enumerate(samples):
            fitted = ([median_low([x for row in fit for x in row])] * 16,
                      list(map(median_low, zip(*fit))))
            for method, estimates in zip(METHODS, fitted):
                error = sum(abs(pred - true) for pred, true in zip(estimates, held))
                totals[split][method] += error
                by_method.setdefault(method, []).append(comparison(error, ref))
        for method, (old, new) in by_method.items():
            transitions[method][old][new] += 1
    return {
        "excluded_native_address_radius": radius,
        "scored_address_groups": scored,
        "unsupported_address_groups": unsupported,
        "scored_native_lane_pairs": 16 * scored,
        "address_groups_by_embargo_fit_group_count": training_sizes,
        "same_query_persistence_abs_error_sum_adc_codes": persist if scored else None,
        "ordinary_abs_error_sum_adc_codes": totals[0] if scored else None,
        "embargoed_abs_error_sum_adc_codes": totals[1] if scored else None,
        "paired_order_vs_persistence_transitions": transitions,
    }


class ADCOffsetEmbargo(unittest.TestCase):
    def run_cases(self, groups, radius, *, rnd=None, extra=()):
        with tempfile.TemporaryDirectory() as tmp:
            args = []
            for j, case in enumerate(groups):
                path = Path(tmp) / f"case{j}.csv"
                output_rows = rows(case)
                if rnd is not None:
                    rnd.shuffle(output_rows)
                capture(path, output_rows)
                args.extend(("--capture", f"c{j}", "chip", str(path)))
            out = cli(*args, FLAG, str(radius), *extra)
        self.assertEqual(out.returncode, 0, out.stderr)
        reports = json.loads(out.stdout)["captures"]
        for case, report in zip(groups, reports):
            result = dict(report["adc_offset_embargo"])
            result.pop("interpretation")
            self.assertEqual(result, oracle(case, radius))
        return reports

    def test_embargo_can_reverse_apparent_transfer_improvement(self):
        case = {addr: [(30, 30 + change)] * 16
                for addr, change in ((0, 10), (1, 10), (2, 10), (3, 10), (10, -5), (11, -5))}
        result = self.run_cases([case], 3)[0]["adc_offset_embargo"]
        self.assertEqual(result["ordinary_abs_error_sum_adc_codes"], dict.fromkeys(METHODS, 480))
        self.assertEqual(result["same_query_persistence_abs_error_sum_adc_codes"], 800)
        self.assertEqual(result["embargoed_abs_error_sum_adc_codes"], dict.fromkeys(METHODS, 1440))
        for method in METHODS:
            self.assertEqual(result["paired_order_vs_persistence_transitions"][method]
                             ["lower_error"]["higher_error"], 4)

    def test_inclusive_distance_mixed_support_and_empty_fit(self):
        case = {i: [(20, 20 + i)] * 16 for i in (10, 11, 12)}
        report = self.run_cases([case], 1)[0]["adc_offset_embargo"]
        self.assertEqual(report["address_groups_by_embargo_fit_group_count"], {"0": 1, "1": 2})
        self.assertEqual(report["same_query_persistence_abs_error_sum_adc_codes"], (10 + 12) * 16)
        report = self.run_cases([case], 999999999)[0]["adc_offset_embargo"]
        self.assertIsNone(report["ordinary_abs_error_sum_adc_codes"])
        self.assertIsNone(report["embargoed_abs_error_sum_adc_codes"])
        self.assertEqual(report["unsupported_address_groups"], 3)

    def test_sparse_random_queries_and_accepted_extremes_against_direct_oracle(self):
        rng = random.Random(4105)
        for radius in (0, 1, 3, 19, 60, 128, 999999998):
            cases = [{addr: [tuple(rng.choices((2, 3, 31, 44, 63, 64), k=2)) for _ in range(16)]
                      for addr in rng.sample(range(300), n)}
                     for n in (1, 2, 3, 5, 11, 29, 52)]
            cases.append({
                0: [(2, 64)] * 16, 5: [(64, 2)] * 16, 999999999: [(2, 63)] * 16
            })
            self.run_cases(cases, radius, rnd=rng)

    def test_radius_zero_reproduces_ordinary_reference_for_all_queries(self):
        case = {addr: [(34, 34 + shift + lane % 4) for lane in range(16)]
                for addr, shift in ((1, 0), (3, -3), (4, 8), (10, 12))}
        report = self.run_cases([case], 0, extra=("--diagnose-adc-offset-transfer",))[0]
        legacy = report["adc_offset_transfer"]["abs_error_sum_adc_codes"]
        result = report["adc_offset_embargo"]
        self.assertEqual(result["scored_address_groups"], len(case))
        self.assertEqual(result["ordinary_abs_error_sum_adc_codes"],
                         {name: legacy[name] for name in METHODS})
        self.assertEqual(result["ordinary_abs_error_sum_adc_codes"],
                         result["embargoed_abs_error_sum_adc_codes"])

    def test_invalid_radius_rejected_without_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "one.csv"
            capture(path, rows({1: [(20, 20)] * 16}))
            for value in ("-1", "1.5", "1e2", "+0", "1000000000", "０"):
                out = cli("--capture", "c", "chip", str(path), FLAG, value)
                self.assertEqual(out.returncode, 2, value)
                self.assertEqual(out.stdout, "", value)
                self.assertIn("unsigned native address distance", out.stderr)
