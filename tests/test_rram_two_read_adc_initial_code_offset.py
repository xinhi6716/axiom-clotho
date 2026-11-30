import json
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from statistics import median_low
from tempfile import TemporaryDirectory
import unittest

from test_rram_two_read_capture_preflight import capture, cli


FLAG = "--adc-initial-code-min-fit-addresses"
METHODS = ("persistence", "pooled_offset", "initial_code_offset")
PAIRS = ((2, 0), (2, 1), (1, 0))
OUTCOMES = ("lower_error", "equal_error", "higher_error")


def oracle(groups, floor):
    supports = Counter()
    counts = dict.fromkeys(("full", "partial", "none"), 0)
    total = [0] * 3
    comparisons = [dict.fromkeys(OUTCOMES, 0) for _ in PAIRS]
    scored = 0
    for address, held in groups.items():
        values, donors = defaultdict(list), defaultdict(set)
        for donor, rows in groups.items():
            if donor != address:
                for start, end in rows:
                    values[start].append(end - start)
                    donors[start].add(donor)
        evaluated = []
        for start, end in held:
            n = len(donors[start])
            supports[n] += 1
            if n >= floor:
                evaluated.append((start, end - start))
        counts[{0: "none", 16: "full"}.get(len(evaluated), "partial")] += 1
        if not evaluated:
            continue
        pooled = median_low([shift for bucket in values.values() for shift in bucket])
        errors = [sum(abs(pred - shift) for pred, (_, shift) in
                      zip(forecast, evaluated))
                  for forecast in ([0] * len(evaluated), [pooled] * len(evaluated),
                                   [median_low(values[start]) for start, _ in evaluated])]
        total = [old + error for old, error in zip(total, errors)]
        scored += len(evaluated)
        for (a, b), tally in zip(PAIRS, comparisons):
            tally["lower_error" if errors[a] < errors[b] else
                  "higher_error" if errors[a] > errors[b] else "equal_error"] += 1
    return {
        "minimum_distinct_fit_addresses_per_initial_code": floor,
        "native_lane_pairs_by_distinct_fit_address_support":
            {str(n): count for n, count in supports.items()},
        "address_groups_by_initial_code_support": counts,
        "scored_native_lane_pairs": scored,
        "unsupported_native_lane_pairs": len(groups) * 16 - scored,
        "same_supported_lane_abs_error_sum_adc_codes": dict(zip(METHODS, total)) if scored else None,
        "same_supported_address_comparisons":
            {f"{METHODS[a]}_vs_{METHODS[b]}": count
             for (a, b), count in zip(PAIRS, comparisons)},
    }


class ADCInitialCodeOffset(unittest.TestCase):
    def evaluate(self, cases, floor):
        rng = Random(523)
        with TemporaryDirectory() as tmp:
            args = []
            for j, groups in enumerate(cases):
                path = Path(tmp) / f"capture{j}.csv"
                rows = [(address, lane, 1, "1.00", start, end, "")
                        for address, pairs in groups.items()
                        for lane, (start, end) in enumerate(pairs)]
                rng.shuffle(rows)
                capture(path, rows)
                args.extend(("--capture", f"capture{j}", "example", str(path)))
            base = cli(*args)
            result = cli(*args, FLAG, str(floor))
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        diagnostics = [entry.pop("adc_initial_code_offset") for entry in report["captures"]]
        self.assertEqual(report, json.loads(base.stdout))
        for groups, diagnostic in zip(cases, diagnostics):
            self.assertIn("other addresses only", diagnostic.pop("interpretation"))
            self.assertEqual(diagnostic, oracle(groups, floor))
        return diagnostics

    def test_initial_code_conditioning_and_separate_support_denominator(self):
        shared = [(10, 18)] * 8 + [(40, 32)] * 8
        case = {7: shared, 21: shared, 59: shared[:12] + [(60, 64)] * 4}
        report, = self.evaluate([case], 2)
        self.assertEqual(report["address_groups_by_initial_code_support"],
                         {"full": 2, "partial": 1, "none": 0})
        self.assertEqual(report["scored_native_lane_pairs"], 44)
        self.assertEqual(report["unsupported_native_lane_pairs"], 4)
        errors = report["same_supported_lane_abs_error_sum_adc_codes"]
        self.assertEqual(errors["initial_code_offset"], 0)
        self.assertGreater(errors["pooled_offset"], 0)
        self.assertGreater(errors["persistence"], 0)

    def test_repetition_does_not_fill_support_and_no_fit_is_not_a_zero_error(self):
        samples = {1: [(20, 10)] * 16, 8: [(20, 39)] * 16, 19: [(55, 31)] * 16}
        report, = self.evaluate([samples], 2)
        self.assertEqual(report["native_lane_pairs_by_distinct_fit_address_support"], {"1": 32, "0": 16})
        self.assertEqual(report["scored_native_lane_pairs"], 0)
        self.assertIsNone(report["same_supported_lane_abs_error_sum_adc_codes"])
        self.assertEqual(self.evaluate([{3: samples[1]}], 1)[0]["unsupported_native_lane_pairs"], 16)

    def test_random_sparse_sorted_sample_oracle(self):
        rng = Random(8022)
        cases = []
        for _ in range(24):
            groups = {}
            for address in rng.sample(range(100, 5000), rng.randrange(1, 18)):
                groups[address] = [(rng.choice((2, 3, 4, 20, 30, 42, 63, 64)),
                                    rng.randint(2, 64)) for _ in range(16)]
            cases.append(groups)
        for floor in (1, 2, 5, 99):
            with self.subTest(floor=floor):
                self.evaluate(cases, floor)

    def test_strict_integer_option(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.csv"
            capture(path, [(3, lane, 1, "1.00", 22, 24, "") for lane in range(16)])
            for bad in ("0", "-1", "1.0", "1000000000"):
                result = cli("--capture", "test", "chip", str(path), FLAG, bad)
                self.assertEqual((result.returncode, result.stdout), (2, ""))


if __name__ == "__main__":
    unittest.main()
