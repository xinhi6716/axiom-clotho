from fractions import Fraction
from itertools import product
import math
import unittest

from tools.iv_process_conformal_rank import process_radius
from tools.iv_process_enclosure_rank import enclosure_radius, validate_enclosure_radius


def rows(pairs):
    return [{"group_id": f"g{i}", "lower_score": lo, "upper_score": hi}
            for i, (lo, hi) in enumerate(pairs)]


class EnclosureRadiusTests(unittest.TestCase):
    def test_ninth_group_enclosure_avoids_unknown_rank_not_midpoint(self):
        exact = [(i, i) for i in range(1, 9)]
        finite = enclosure_radius("1/10", rows(exact + [(8.5, 10)]))
        old = enclosure_radius("1/10", rows(exact + [(0, None)]))
        self.assertEqual(finite["lower_radius"]["radius"], 8.5)
        self.assertEqual(finite["upper_radius"]["radius"], 10)
        self.assertEqual(old["upper_radius"]["status"], "HOLD_UNKNOWN_RANK")
        self.assertEqual(old["upper_radius"]["unknown_groups"], 1)
        self.assertEqual(old["upper_radius"]["calibration_groups"], 9)
        self.assertGreater(10, (8.5 + 10) / 2)  # Admissible truth defeats midpoint.
        self.assertIs(validate_enclosure_radius(finite), finite)

    def test_exhaustive_small_completion_oracle(self):
        intervals = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2), (1, None))
        for n in range(1, 5):
            for roster in product(intervals, repeat=n):
                possible = [range(lo, (4 if hi is None else hi) + 1) for lo, hi in roster]
                completions = [sorted(value) for value in product(*possible)]
                extended_upper = sorted(math.inf if hi is None else hi for _, hi in roster)
                for alpha in ("1/5", "1/3", "1/2", "3/4"):
                    k = math.ceil((n + 1) * (1 - Fraction(alpha)))
                    report = enclosure_radius(alpha, rows(roster))
                    lo = report["lower_radius"]["radius"]
                    up = report["upper_radius"]["radius"]
                    self.assertEqual(report["lower_radius"]["rank"], k)
                    self.assertEqual(report["upper_radius"]["rank"], k)
                    if k > n:
                        self.assertIsNone(lo)
                        self.assertIsNone(up)
                        self.assertEqual(report["upper_radius"]["status"],
                                         "HOLD_INSUFFICIENT_GROUPS")
                        continue
                    self.assertEqual(lo, min(x[k - 1] for x in completions))
                    self.assertEqual(up, None if math.isinf(extended_upper[k - 1])
                                     else extended_upper[k - 1])
                    for x in completions:
                        self.assertLessEqual(lo, x[k - 1])
                        self.assertLessEqual(x[k - 1], math.inf if up is None else up)
                    if up is not None:
                        self.assertEqual(up, max(x[k - 1] for x in completions))

    def test_exact_degenerate_enclosures_recover_old_radius(self):
        for alpha in ("1/10", "1/2", "3/4"):
            for values in ((0.0,), (0, 2, 2, 3), tuple(range(9))):
                expected = process_radius(alpha, [{"group_id": f"g{i}", "score": v}
                                                   for i, v in enumerate(values)])
                actual = enclosure_radius(alpha, rows([(v, v) for v in values]))
                self.assertEqual(actual, {"lower_radius": expected, "upper_radius": expected})

    def test_rejects_bad_row_and_bad_report_even_if_rank_not_finite(self):
        for pairs in (((None, None),), ((False, None),), ((1, True),), ((2, 1),),
                      ((math.nan, 1),), ((1, math.inf),), ((-1, 1),),
                      ((2**53 + 1, None),), ((0, 10**400),)):
            with self.subTest(pairs=pairs), self.assertRaises(ValueError):
                enclosure_radius("1/10", rows(pairs))
        malformed = [[], [{**rows([(0, 0)])[0], "x": 1}],
                     [rows([(0, 0)])[0]] * 2,
                     [{**rows([(0, 0)])[0], "group_id": "unknown"}]]
        for ledger in malformed:
            with self.assertRaises(ValueError):
                enclosure_radius("1/10", ledger)
        good = enclosure_radius("1/2", rows([(0, 2), (1, 3), (4, None)]))
        lo, hi = good["lower_radius"], good["upper_radius"]
        self.assertIsNotNone(hi["radius"])  # Unknown can be above, not at, selected rank.
        same = {**good, "upper_radius": {**hi, "alpha": "0.5"}}
        self.assertEqual(validate_enclosure_radius(same), same)
        for invalid in (
            {**good, "more": 0},
            {**good, "lower_radius": {**lo, "unknown_groups": 1}},
            {**good, "lower_radius": {**lo, "radius": hi["radius"] + 1}},
            {**good, "upper_radius": {**hi, "alpha": "3/5"}},
            {**good, "upper_radius": {**hi, "calibration_groups": 2, "rank": 2,
                                      "unknown_groups": 0}},
            {**good, "upper_radius": {**hi, "unknown_groups": 2}},
        ):
            with self.assertRaises(ValueError):
                validate_enclosure_radius(invalid)


if __name__ == "__main__":
    unittest.main()
