from fractions import Fraction as F
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest

from test_rram_two_read_capture_preflight import capture, cli


FLAG = "--diagnose-adc-centered-gain-transfer"
PAIRS = {
    "centered_gain_vs_additive_offset": ("gain", "offset"),
    "centered_gain_vs_persistence": ("gain", "persistence"),
    "additive_offset_vs_persistence": ("offset", "persistence"),
}


def average(values):
    return sum(values, F(0)) / len(values)


def reference(groups):
    counts = {key: dict.fromkeys(("lower_error", "equal_error", "higher_error"), 0)
              for key in PAIRS}
    scored = flat = 0
    for address, held in groups.items():
        numerator, denominator, donor_changes = F(0), F(0), []
        for donor, profile in groups.items():
            if donor == address:
                continue
            changes = [end - start for start, end in profile]
            x_mean = average([start for start, _ in profile])
            change_mean = average(changes)
            donor_changes.extend(changes)
            for (start, _), change in zip(profile, changes):
                numerator += (start - x_mean) * (change - change_mean)
                denominator += (start - x_mean) ** 2
        if not denominator:
            continue
        scored += 1
        x_mean = average([start for start, _ in held])
        flat += len({start for start, _ in held}) == 1
        intercept = average(donor_changes)
        residuals = dict.fromkeys(("gain", "offset", "persistence"), F(0))
        for start, end in held:
            actual = end - start
            for key, prediction in (("gain", intercept + numerator / denominator * (start - x_mean)),
                                    ("offset", intercept), ("persistence", 0)):
                residuals[key] += (actual - prediction) ** 2
        for key, (a, b) in PAIRS.items():
            x, y = residuals[a], residuals[b]
            counts[key]["lower_error" if x < y else "equal_error" if x == y else "higher_error"] += 1
    return scored, flat, counts


class ADCCenteredGainTransfer(unittest.TestCase):
    def evaluate(self, cases):
        rng = Random(812)
        with TemporaryDirectory() as tmp:
            args = []
            for j, groups in enumerate(cases):
                path = Path(tmp) / f"c{j}.csv"
                rows = [(address, lane, 1, "1.0", start, end, "")
                        for address, pairs in groups.items()
                        for lane, (start, end) in enumerate(pairs)]
                rng.shuffle(rows)
                capture(path, rows)
                args.extend(("--capture", f"c{j}", "chip", str(path)))
            plain, result = cli(*args), cli(*args, FLAG)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(plain.returncode, 0, plain.stderr)
        original, opted = json.loads(plain.stdout), json.loads(result.stdout)
        audit = [item.pop("adc_centered_gain_transfer") for item in opted["captures"]]
        self.assertEqual(opted, original)
        for groups, item in zip(cases, audit):
            scored, flat, counts = reference(groups)
            self.assertEqual(item["scored_address_groups"], scored)
            self.assertEqual(item["unsupported_no_fit_initial_variation"], len(groups) - scored)
            self.assertEqual(item["scored_flat_initial_address_groups"], flat)
            self.assertEqual(item["scored_native_lane_pairs"], scored * 16)
            self.assertEqual(item["same_supported_address_squared_error_comparisons"], counts)
        return audit

    def test_retrospective_gain_does_not_guarantee_held_address_improvement(self):
        # Two opposite slopes at equal x support. Each held address is fit
        # only from the other; the fitted direction is wrong at both.
        first = [(10, 10), (30, 50)] * 8
        second = [(10, 30), (30, 30)] * 8
        results = self.evaluate([{1: first, 17: second}, {5: first, 84: first[::-1]}])
        keys = "same_supported_address_squared_error_comparisons"
        pair = "centered_gain_vs_additive_offset"
        self.assertEqual(results[0][keys][pair]["higher_error"], 2)
        self.assertEqual(results[1][keys][pair]["lower_error"], 2)

    def test_no_variation_and_flat_query_distinctions(self):
        informative = [(10, 15), (24, 21)] * 8
        flat = [(20, 22)] * 16
        results = self.evaluate([{4: informative}, {1: informative, 41: flat},
                                 {8: flat, 9: [(2, 11)] * 16}])
        self.assertEqual(results[0]["unsupported_no_fit_initial_variation"], 1)
        self.assertEqual(results[1]["scored_flat_initial_address_groups"], 1)
        self.assertEqual(results[2]["scored_address_groups"], 0)

    def test_fraction_oracle_on_sparse_random_captures(self):
        rng = Random(769)
        cases = []
        for j in range(63):
            addresses = rng.sample(range(999), 2 + j % 8)
            profiles = {}
            for address in addresses:
                flat = rng.randrange(3) == 0
                start = rng.randint(2, 64)
                profiles[address] = [(start if flat else rng.randint(2, 64), rng.randint(2, 64))
                                     for _ in range(16)]
            cases.append(profiles)
        self.evaluate(cases)
