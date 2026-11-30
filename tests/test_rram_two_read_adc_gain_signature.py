"""End-to-end centered gain signature and independent exact oracle."""
from fractions import Fraction
import json
from pathlib import Path
import random
import tempfile
import unittest

from test_rram_two_read_capture_preflight import capture, cli


def rows(address, starts, finals):
    return [[address, i, 1, "1.000", a, b, "unused"]
            for i, (a, b) in enumerate(zip(starts, finals))]


def unpack(value):
    return Fraction(value["numerator"], value["denominator"])


class ADCGainSignature(unittest.TestCase):
    def test_identical_persistence_and_sign_summaries_conceal_code_compression(self):
        x = list(range(10, 56, 3))
        with tempfile.TemporaryDirectory() as tmp:
            a, b = (Path(tmp) / f"{name}.csv" for name in ("compress", "expand"))
            z = [-1] * 8 + [1] * 8
            capture(a, rows(0, x, [v - d for v, d in zip(x, z)]))
            capture(b, rows(0, x, [v + d for v, d in zip(x, z)]))
            args = ("--capture", "a", "chip1", str(a), "--capture", "b", "chip2", str(b),
                    "--diagnose-adc-common-mode", "--diagnose-adc-code-boundaries",
                    "--diagnose-adc-ordinal-stability", "--adc-excursion-limit", "0")
            baseline = cli(*args)
            actual = cli(*args, "--diagnose-adc-gain-signature")
        self.assertEqual(actual.returncode, 0, actual.stderr)
        self.assertEqual(baseline.returncode, 0, baseline.stderr)
        report = json.loads(actual.stdout)
        a, b = report["captures"]
        u, v = [block.pop("adc_gain_signature") for block in (a, b)]
        self.assertEqual(report, json.loads(baseline.stdout))
        self.assertEqual({k: value for k, value in a.items() if not k.endswith("_id")},
                         {k: value for k, value in b.items() if not k.endswith("_id")})
        key = "centered_change_per_initial_code"
        self.assertEqual(unpack(u[key]), Fraction(-16, 255))
        self.assertEqual(unpack(v[key]), Fraction(16, 255))

    def test_matches_explicit_rational_centering_and_predictions(self):
        rng = random.Random(1703)
        blocks = [(rng.choices(range(2, 65), k=16), rng.choices(range(2, 65), k=16))
                  for _ in range(213)]
        # Add true affine compression and a flat initial profile, not just noise.
        blocks += [(list(range(12, 44, 2)), list(range(30, 46))),
                   ([30] * 16, [29, 31] * 8)]
        def center(values):
            mean = Fraction(sum(values), len(values))
            return [v - mean for v in values]

        with tempfile.TemporaryDirectory() as tmp:
            for sample in (blocks, blocks[-2:-1], blocks[-1:]):
                path = Path(tmp) / "one.csv"
                data = [r for index, (x, y) in enumerate(sample) for r in rows(index, x, y)]
                rng.shuffle(data)
                capture(path, data)
                actual = cli("--capture", "a", "chip", str(path), "--diagnose-adc-gain-signature")
                self.assertEqual(actual.returncode, 0, actual.stderr)
                r = json.loads(actual.stdout)["captures"][0]["adc_gain_signature"]
                centered = [(center(x), center([f-a for a, f in zip(x, y)])) for x, y in sample]
                initial_spread = sum(x*x for xs, _ in centered for x in xs)
                self.assertEqual(r["nonflat_initial_address_groups"], sum(any(xs) for xs, _ in centered))
                slope = (sum(x*d for xs, ds in centered for x, d in zip(xs, ds)) / initial_spread
                         if initial_spread else None)
                self.assertEqual(unpack(r["centered_change_per_initial_code"]) if initial_spread
                                 else r["centered_change_per_initial_code"], slope)
                self.assertEqual(unpack(r["centered_change_square_sum_adc_codes_squared"]),
                                 sum(d*d for _, ds in centered for d in ds))
                self.assertEqual(unpack(r["residual_square_sum_after_common_slope_adc_codes_squared"]),
                                 sum((d - (slope or 0)*x)**2 for xs, ds in centered for x, d in zip(xs, ds)))
