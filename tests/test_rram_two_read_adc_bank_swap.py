from fractions import Fraction
import json
from pathlib import Path
import random
import tempfile
import unittest

from test_rram_two_read_adc_bank_contrast import rows
from test_rram_two_read_capture_preflight import capture, cli


class ADCBankSwap(unittest.TestCase):
    def test_a_single_lane_exchange_can_reverse_bank_movement(self):
        plus = "0,1,2,3,4,5,6,7"
        start = [30] * 16
        shifts = [3] + [0] * 7 + [1] + [0] * 7
        final = [a + d for a, d in zip(start, shifts)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "capture.csv"
            capture(path, rows(0, start, final))
            args = ("--capture", "cap", "chip", str(path))
            rejected = cli(*args, "--diagnose-adc-bank-swap")
            self.assertEqual(rejected.returncode, 2)
            self.assertEqual(rejected.stdout, "")
            self.assertIn("requires --adc-bank-plus-lanes", rejected.stderr)
            baseline = cli(*args, "--adc-bank-plus-lanes", plus)
            audited = cli(*args, "--adc-bank-plus-lanes", plus, "--diagnose-adc-bank-swap")
        self.assertEqual(audited.returncode, 0, audited.stderr)
        enriched = json.loads(audited.stdout)
        result = enriched["captures"][0].pop("adc_bank_swap_sensitivity")
        self.assertEqual(enriched, json.loads(baseline.stdout))
        self.assertEqual(result["nominal_total_movement_numerator_adc_codes"], 2)
        self.assertEqual(result["total_movement_numerator_min_including_nominal"], -4)
        self.assertEqual(result["total_movement_numerator_max_including_nominal"], 4)
        self.assertEqual(result["single_swap_count_by_total_movement_sign"],
                         {"negative": 8, "zero": 0, "positive": 56})
        self.assertEqual(result["address_counts_retaining_strict_sign"],
                         {"negative": 0, "positive": 0, "neither": 1})

    def test_opposite_address_shifts_cancel_for_every_coherent_swap(self):
        start = [30] * 16
        d = [3] + [0] * 7 + [1] + [0] * 7
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "capture.csv"
            capture(path, rows(1, start, [a + b for a, b in zip(start, d)])
                    + rows(2, start, [a - b for a, b in zip(start, d)]))
            result = cli("--capture", "a", "chip", str(path), "--adc-bank-plus-lanes",
                         "0,1,2,3,4,5,6,7", "--diagnose-adc-bank-swap")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)["captures"][0]["adc_bank_swap_sensitivity"]
        self.assertEqual(report["total_movement_numerator_min_including_nominal"], 0)
        self.assertEqual(report["total_movement_numerator_max_including_nominal"], 0)
        self.assertEqual(report["single_swap_count_by_total_movement_sign"],
                         {"negative": 0, "zero": 64, "positive": 0})
        self.assertEqual(report["address_counts_retaining_strict_sign"]["neither"], 2)

    def test_recomputes_before_after_bank_means_for_every_membership(self):
        rng = random.Random(93401)
        full = set(range(16))
        start = [30] * 16
        blocks = [(start, [31] * 16), (start, [50] * 8 + [10] * 8),
                  (start, [10] * 8 + [50] * 8)]
        blocks.extend(tuple([rng.randrange(2, 65) for _ in full] for _ in range(2)) for _ in range(22))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "capture.csv"
            data = [r for a, (before, after) in enumerate(blocks) for r in rows(a, before, after)]
            rng.shuffle(data)
            capture(path, data)
            for plus in [set(range(8)), set(range(8, 16)),
                         *(set(rng.sample(range(16), 8)) for _ in range(7))]:
                memberships = [plus] + [(plus - {out}) | {into} for out in plus for into in full - plus]
                matrix = []
                for membership in memberships:
                    def contrast(xs):
                        return Fraction(sum(xs[i] for i in membership), len(membership)) - Fraction(
                            sum(xs[i] for i in full - membership), len(full - membership)
                        )
                    matrix.append([contrast(a) - contrast(b) for b, a in blocks])
                totals = list(map(sum, matrix))
                columns = list(zip(*matrix))
                actual = cli("--capture", "a", "chip", str(path), "--adc-bank-plus-lanes",
                             ",".join(map(str, sorted(plus))), "--diagnose-adc-bank-swap")
                self.assertEqual(actual.returncode, 0, actual.stderr)
                report = json.loads(actual.stdout)["captures"][0]["adc_bank_swap_sensitivity"]
                self.assertEqual(report["bank_mean_contrast_denominator"], 8)
                self.assertEqual(report["nominal_total_movement_numerator_adc_codes"], 8 * totals[0])
                self.assertEqual(report["total_movement_numerator_min_including_nominal"], 8 * min(totals))
                self.assertEqual(report["total_movement_numerator_max_including_nominal"], 8 * max(totals))
                self.assertEqual(report["single_swap_count_by_total_movement_sign"],
                                 {"negative": sum(t < 0 for t in totals[1:]),
                                  "zero": sum(t == 0 for t in totals[1:]),
                                  "positive": sum(t > 0 for t in totals[1:])})
                neg = sum(all(x < 0 for x in col) for col in columns)
                pos = sum(all(x > 0 for x in col) for col in columns)
                self.assertEqual(report["address_counts_retaining_strict_sign"],
                                 {"negative": neg, "positive": pos, "neither": len(columns) - neg - pos})
