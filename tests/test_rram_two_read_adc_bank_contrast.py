from fractions import Fraction
import json
from pathlib import Path
import random
import tempfile
import unittest

from test_rram_two_read_capture_preflight import capture, cli


def rows(address, start, final):
    return [[address, i, 1, "1.000", a, b, "unused"]
            for i, (a, b) in enumerate(zip(start, final))]


class ADCBankContrast(unittest.TestCase):
    def test_old_diagnostics_hide_declared_differential_movement(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = (Path(tmp) / f"{name}.csv" for name in ("split", "balanced"))
            capture(a, rows(0, [30] * 16, [36] * 8 + [24] * 8))
            capture(b, rows(0, [30] * 16, [36, 24] * 8))
            args = ("--capture", "a", "chip1", str(a), "--capture", "b", "chip2", str(b),
                    "--diagnose-adc-common-mode", "--diagnose-adc-code-boundaries",
                    "--diagnose-adc-ordinal-stability", "--diagnose-adc-offset-transfer",
                    "--adc-excursion-limit", "5")
            baseline = cli(*args)
            actual = cli(*args, "--adc-bank-plus-lanes", "0,1,2,3,4,5,6,7")
        self.assertEqual(actual.returncode, 0, actual.stderr)
        report = json.loads(actual.stdout)
        a, b = report["captures"]
        x, y = [r.pop("adc_bank_contrast") for r in (a, b)]
        self.assertEqual(report, json.loads(baseline.stdout))
        self.assertEqual({k: v for k, v in a.items() if not k.endswith("_id")},
                         {k: v for k, v in b.items() if not k.endswith("_id")})
        self.assertEqual(Fraction(x["sum_absolute_movement_numerator_adc_codes"],
                                  x["bank_mean_contrast_denominator"]), 12)
        self.assertEqual(y["sum_absolute_movement_numerator_adc_codes"], 0)
        self.assertEqual(x["address_groups_by_initial_and_final_contrast_sign"]["zero"]["positive"], 1)
        self.assertEqual(y["address_groups_by_initial_and_final_contrast_sign"]["zero"]["zero"], 1)

    def test_matches_fraction_bank_mean_oracle_and_reversal(self):
        rng = random.Random(394)
        blocks = [[[rng.randrange(2, 65) for _ in range(16)] for _ in range(2)] for _ in range(160)]
        blocks += [[[30] * 16, [33] * 16],
                   [[64] * 8 + [2] * 8, [2] * 8 + [64] * 8]]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "capture.csv"
            data = [r for a, (start, final) in enumerate(blocks) for r in rows(a, start, final)]
            rng.shuffle(data)
            capture(path, data)
            for idx in (set(range(8)), set(range(0, 16, 2)),
                        set(rng.sample(range(16), 8))):
                for lanes in (idx, set(range(16)) - idx):
                    a = cli("--capture", "a", "chip", str(path),
                            "--adc-bank-plus-lanes", ",".join(map(str, sorted(lanes, reverse=True))))
                    self.assertEqual(a.returncode, 0, a.stderr)
                    result = json.loads(a.stdout)["captures"][0]["adc_bank_contrast"]
                    self.assertEqual(result["declared_plus_lanes"], sorted(lanes))
                    self.assertEqual(result["bank_mean_contrast_denominator"], 8)
                    def contrast(values):
                        plus = [v for i, v in enumerate(values) if i in lanes]
                        minus = [v for i, v in enumerate(values) if i not in lanes]
                        return Fraction(sum(plus), len(plus)) - Fraction(sum(minus), len(minus))
                    pair = [(contrast(s), contrast(f)) for s, f in blocks]
                    movement = [f - s for s, f in pair]
                    self.assertEqual(result["sum_signed_movement_numerator_adc_codes"], 8 * sum(movement))
                    self.assertEqual(result["sum_absolute_movement_numerator_adc_codes"], 8 * sum(map(abs, movement)))
                    self.assertEqual(result["max_absolute_movement_numerator_adc_codes"], 8 * max(map(abs, movement)))
                    signs = {"negative": lambda x: x < 0, "zero": lambda x: x == 0, "positive": lambda x: x > 0}
                    for u, before in signs.items():
                        for v, after in signs.items():
                            self.assertEqual(result["address_groups_by_initial_and_final_contrast_sign"][u][v],
                                             sum(before(s) and after(f) for s, f in pair))

    def test_invalid_banks_fail_without_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "capture.csv"
            capture(path, rows(0, [30] * 16, [31] * 16))
            for token in ("0,1,2,3,4,5,6", "0,1,2,3,4,5,6,7,8", "0,1,2,3,4,5,6,6",
                          "0,1,2,3,4,5,6,16", "0,1,2,3,4,5,6,+7", "0,1,2,3,4,5,6,٧"):
                a = cli("--capture", "a", "chip", str(path), "--adc-bank-plus-lanes=" + token)
                self.assertEqual(a.returncode, 2)
                self.assertEqual(a.stdout, "")
