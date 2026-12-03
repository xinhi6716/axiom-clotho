from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.audit_randomization_completion_support import audit

FILE = Path(__file__).resolve().parents[1] / "tools" / "audit_randomization_completion_support.py"


def serialize(magnitudes, alpha="1/20", **changes):
    row = dict(assignment_unit="MATCHED_WAFER_PAIR",
               assignment="INDEPENDENT_FAIR_SWAPS_DECLARED",
               magnitudes=magnitudes, alpha=alpha)
    row.update(changes)
    raw = json.dumps(row).encode()
    return raw, sha256(raw).hexdigest()


def run(mags, alpha="1/20", **changes):
    raw, pin = serialize(mags, alpha, **changes)
    return audit(raw, expected_sha256=pin)


class RandomizationCompletionSupport(unittest.TestCase):
    def test_four_effective_pairs_never_reject_at_five_percent(self):
        result = run([1, 5, 8, 17, 0, 0])
        self.assertEqual(result["minimum_attainable_p"], "1/16")
        self.assertEqual(result["reference_assignments"], 64)
        self.assertEqual(result["support_descending"][0]["assignments"], 4)
        self.assertEqual(result["zero_pair_count"], 2)
        self.assertFalse(result["rejection_attainable"])

    def test_five_pairs_inclusive_alpha_and_large_zero_mass(self):
        outcome = run([1]*5 + [0]*59, "1/32",
                      assignment_unit="MATCHED_CHIP_PAIR")
        self.assertTrue(outcome["rejection_attainable"])
        self.assertEqual(outcome["reference_rejection_fraction"], "1/32")
        self.assertEqual(outcome["reference_rejection_count"], 1 << 59)
        self.assertEqual(outcome["reference_assignments"], 1 << 64)
        self.assertEqual(run([0, 0])["support_descending"][0],
                         dict(signed_aggregate=0, assignments=4, assignments_at_or_above=4,
                              inclusive_p="1", reject_at_alpha=False))

    def test_same_minimum_different_reference_rejection_fraction(self):
        # Enough pairs for p<=.10, but ties with equal magnitudes enlarge
        # the second tail step; unique magnitudes allow three of 32 instead.
        a = run([1]*5, "0.1")
        b = run([1, 2, 4, 8, 16], "0.1")
        self.assertEqual(a["minimum_attainable_p"], b["minimum_attainable_p"])
        self.assertEqual(a["reference_rejection_fraction"], "1/32")
        self.assertEqual(b["reference_rejection_fraction"], "3/32")

    def test_exhaustive_signed_oracle(self):
        rng = random.Random(25800)
        for _ in range(750):
            mags = [rng.randrange(7) for i in range(rng.randint(1, 9))]
            alpha = Fraction(rng.randint(1, 15), 20)
            outcome = run(mags, str(alpha))
            signed = Counter(sum(s*m for s, m in zip(sign, mags))
                             for sign in product((-1, 1), repeat=len(mags)))
            denominator = sum(signed.values())
            ref = []
            for score in sorted(signed, reverse=True):
                tail = sum(v for t, v in signed.items() if t >= score)
                p = Fraction(tail, denominator)
                ref.append(dict(signed_aggregate=score, assignments=signed[score],
                                assignments_at_or_above=tail, inclusive_p=str(p),
                                reject_at_alpha=p <= alpha))
            self.assertEqual(outcome["support_descending"], ref)
            self.assertEqual(outcome["reference_rejection_count"],
                             sum(r["assignments"] for r in ref if r["reject_at_alpha"]))

    def test_malformed_and_unverified_design_rejected(self):
        for mags in ([], [0]*65, [True], [1.0], [-1], [12000, 9000]):
            with self.subTest(mags=mags), self.assertRaises(ValueError):
                run(mags)
        for alpha in ("0", "1", "NaN", "1/0", 0.05):
            with self.subTest(alpha=alpha), self.assertRaises(ValueError):
                run([1], alpha)
        with self.assertRaises(ValueError):
            run([1], assignment="OBSERVATIONAL")
        with self.assertRaises(ValueError):
            run([1], assignment_unit=[])
        raw = b'{"alpha":"1/20","alpha":"1/10"}'
        with self.assertRaisesRegex(ValueError, "duplicate"):
            audit(raw, expected_sha256=sha256(raw).hexdigest())

    def test_cli_pin_and_reference_result(self):
        raw, pin = serialize([1]*5)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "frozen.json"
            path.write_bytes(raw)
            args = [sys.executable, str(FILE), str(path), "--expected-sha256", pin]
            process = subprocess.run(args, text=True, capture_output=True)
            self.assertEqual(process.returncode, 0, process.stderr)
            self.assertEqual(json.loads(process.stdout), audit(raw, expected_sha256=pin))
            path.write_bytes(raw + b" ")
            process = subprocess.run(args, text=True, capture_output=True)
            self.assertEqual(process.returncode, 2)
            self.assertEqual(process.stdout, "")
            self.assertIn("SHA-256", process.stderr)


if __name__ == "__main__":
    unittest.main()
