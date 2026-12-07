from fractions import Fraction
from itertools import product
import math
import unittest

from tools.iv_process_conformal_rank import process_radius, validate_radius


def ledger(values):
    return [{"group_id": f"g{i}", "score": x} for i, x in enumerate(values)]


class ProcessRadius(unittest.TestCase):
    def test_exact_90_percent_needs_nine_groups(self):
        for n in range(1, 9):
            r = process_radius("1/10", ledger(list(range(n))))
            self.assertEqual((r["calibration_groups"], r["rank"]), (n, n + 1))
            self.assertEqual((r["status"], r["radius"]), ("HOLD_INSUFFICIENT_GROUPS", None))
            self.assertEqual(validate_radius(r), r)
        r = process_radius("0.1", ledger([7, 0, 1, 5, 6, 2, 3, 4, 1]))
        self.assertEqual(r, {"status": "FINITE_GROUP_RADIUS", "radius": 7,
                             "rank": 9, "calibration_groups": 9,
                             "unknown_groups": 0, "alpha": "0.1"})

    def test_exact_rank_not_rounded_from_inexact_float(self):
        below = process_radius("0.099999999999999999", ledger([0]*9))
        exact = process_radius("0.1", ledger([0]*9))
        self.assertEqual((below["rank"], exact["rank"]), (10, 9))

    def test_unknown_is_not_discarded_or_imputed(self):
        held = process_radius("1/10", ledger([.1]*8 + [None]))
        self.assertEqual((held["status"], held["rank"], held["unknown_groups"]),
                         ("HOLD_UNKNOWN_RANK", 9, 1))
        self.assertIsNone(held["radius"])
        valid = process_radius("1/5", ledger(list(range(1, 10)) + [None]))
        self.assertEqual(valid["calibration_groups"], 10)
        self.assertEqual(valid["rank"], 9)
        self.assertEqual(valid["radius"], 9)

    def test_small_anonymous_exchangeability_rank_oracle(self):
        # Uniformly hold out one member of each complete finite multiset.
        # Ties are covered inclusively. Infinity means the mathematical
        # unbounded band, operationally withheld instead of issued.
        for n in range(2, 7):
            for values in product(range(3), repeat=n):
                for alpha in ("1/5", "1/3", "1/2", "2/3", "3/4"):
                    covered = 0
                    for i, outcome in enumerate(values):
                        r = process_radius(alpha, ledger(values[:i] + values[i + 1:]))
                        q = r["radius"] if r["radius"] is not None else math.inf
                        covered += outcome <= q
                    self.assertGreaterEqual(Fraction(covered, n), 1 - Fraction(alpha))

    def test_unknown_replacements_monotone_relative_to_every_completion(self):
        for values in product((0.0, 2.0, 4.0), repeat=4):
            for mask in product((False, True), repeat=4):
                for alpha in ("1/5", "1/2", "2/3"):
                    complete = process_radius(alpha, ledger(values))
                    erased = process_radius(alpha, ledger([None if m else v for v, m
                                                           in zip(values, mask)]))
                    q1 = complete["radius"] if complete["radius"] is not None else math.inf
                    q2 = erased["radius"] if erased["radius"] is not None else math.inf
                    self.assertGreaterEqual(q2, q1)
                    self.assertEqual(complete["rank"], erased["rank"])

    def test_wrong_roster_invalid_score_invalid_alpha(self):
        for bad in ([], [{"group_id": "unknown", "score": 1}], ledger([False]),
                    ledger([-1]), ledger([math.nan]), ledger([math.inf]), ledger([10**400]),
                    ledger([2**53 + 1]), [{"group_id": "g0", "score": 1}]*2,
                    [{"group_id": "g0", "score": 1, "device_id": "x"}]):
            with self.assertRaises(ValueError):
                process_radius("1/10", bad)
        for alpha in (0.1, " 1/10", "1/0", "1/1", "0/7", "2/1", "1e-1", "+1/10"):
            with self.assertRaises(ValueError):
                process_radius(alpha, ledger([1]))

    def test_radius_seal_consistency(self):
        finite = process_radius("1/10", ledger(range(9)))
        held = process_radius("1/10", ledger([1]*8 + [None]))
        for bad in ({**finite, "status": "HOLD_UNKNOWN_RANK"}, {**finite, "rank": 8},
                    {**finite, "calibration_groups": True}, {**finite, "unknown_groups": 20},
                    {**finite, "radius": math.inf}, {**finite, "radius": None},
                    {**held, "radius": 0}, {**held, "unknown_groups": 0},
                    {**held, "witnesses": []}):
            with self.assertRaises(ValueError):
                validate_radius(bad)
        self.assertIs(validate_radius(held), held)
        self.assertIs(validate_radius(finite), finite)
