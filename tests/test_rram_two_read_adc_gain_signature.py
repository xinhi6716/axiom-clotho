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


class ADCGainDeletion(unittest.TestCase):
    def from_cli(self, blocks, *, include_signature=False, rng=None):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "one.csv"
            data = [r for j, (x, y) in enumerate(blocks) for r in rows(3 * j + 1, x, y)]
            if rng is not None:
                rng.shuffle(data)
            capture(path, data)
            args = ("--capture", "a", "chip", str(path))
            if include_signature:
                args += ("--diagnose-adc-gain-signature",)
            baseline = cli(*args)
            actual = cli(*args, "--diagnose-adc-gain-deletion")
        self.assertEqual(baseline.returncode, 0, baseline.stderr)
        self.assertEqual(actual.returncode, 0, actual.stderr)
        report = json.loads(actual.stdout)
        result = report["captures"][0].pop("adc_gain_deletion")
        self.assertEqual(report, json.loads(baseline.stdout))
        if include_signature:
            self.assertEqual(result["full_centered_change_per_initial_code"],
                             report["captures"][0]["adc_gain_signature"]["centered_change_per_initial_code"])
        return result

    def test_one_complete_address_can_reverse_the_full_gain_direction(self):
        x = [10] * 8 + [20] * 8
        compress = (x, [15] * 16)
        stretch = (x, [10] * 8 + [35] * 8)
        r = self.from_cli([compress, compress, stretch], include_signature=True)
        self.assertEqual(unpack(r["full_centered_change_per_initial_code"]), Fraction(-1, 6))
        self.assertEqual(unpack(r["min_defined_deletion_slope"]), -1)
        self.assertEqual(unpack(r["max_defined_deletion_slope"]), Fraction(1, 4))
        self.assertEqual(r["whole_address_deletion_slope_counts"],
                         {"negative": 1, "zero": 0, "positive": 2, "undefined": 0})
        self.assertEqual(r["whole_address_deletions"], 3)
        self.assertFalse(r["strict_sign_survives_every_whole_address_deletion"])

    def test_undefined_and_exact_zero_are_not_conflated(self):
        x = [10] * 8 + [20] * 8
        flat = ([40] * 16, [41, 43] * 8)
        compress = (x, [15] * 16)
        controlled = (x, [11] * 8 + [21] * 8)
        for blocks, counts, ends, safe in [
            ([flat], (0, 0, 0, 1), (None, None), False),
            ([compress], (0, 0, 0, 1), (None, None), False),
            ([flat, compress], (1, 0, 0, 1), (-1, -1), False),
            ([compress, controlled], (1, 1, 0, 0), (-1, 0), False),
            ([compress, (x, [16] * 16), flat], (3, 0, 0, 0), (-1, -1), True),
            ([controlled, controlled], (0, 2, 0, 0), (0, 0), False),
        ]:
            with self.subTest(counts=counts):
                r = self.from_cli(blocks)
                counts_got = r["whole_address_deletion_slope_counts"]
                self.assertEqual(tuple(counts_got[k] for k in ("negative", "zero", "positive", "undefined")),
                                 counts)
                for key, value in zip(("min_defined_deletion_slope", "max_defined_deletion_slope"), ends):
                    self.assertEqual(unpack(r[key]) if r[key] is not None else None, value)
                self.assertIs(r["strict_sign_survives_every_whole_address_deletion"], safe)

    def test_exact_extrema_match_independent_fraction_refits_after_deletion(self):
        rng = random.Random(8216)

        def fit(group_rows):
            cross = var = Fraction(0)
            for x, y in group_rows:
                d = [end - start for start, end in zip(x, y)]
                mx, md = Fraction(sum(x), 16), Fraction(sum(d), 16)
                for xi, di in zip(x, d):
                    cross += (xi - mx) * (di - md)
                    var += (xi - mx)**2
            return cross / var if var else None

        for size in (2, 3, 5, 13, 31):
            blocks = [(rng.choices(range(2, 65), k=16), rng.choices(range(2, 65), k=16))
                      for _ in range(size)]
            # Random extra address-level offset preserves native code support.
            blocks.append(([20] * 16, [rng.randint(20, 39)] * 16))
            got = self.from_cli(blocks, include_signature=True, rng=rng)
            full = fit(blocks)
            self.assertEqual(unpack(got["full_centered_change_per_initial_code"]), full)
            expected = [fit(blocks[:i] + blocks[i+1:]) for i in range(len(blocks))]
            defined = [x for x in expected if x is not None]
            self.assertEqual(got["whole_address_deletion_slope_counts"],
                             {"negative": sum(x < 0 for x in defined), "zero": defined.count(0),
                              "positive": sum(x > 0 for x in defined), "undefined": expected.count(None)})
            self.assertEqual(unpack(got["min_defined_deletion_slope"]), min(defined))
            self.assertEqual(unpack(got["max_defined_deletion_slope"]), max(defined))
            self.assertEqual(got["strict_sign_survives_every_whole_address_deletion"],
                             full != 0 and all(x is not None and x * full > 0 for x in expected))
