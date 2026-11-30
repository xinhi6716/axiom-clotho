"""Verify exact finite-roster contrasts without imputing failure times."""

from fractions import Fraction as F
from itertools import product
from pathlib import Path
import runpy
import unittest

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/permanent-crossing-inspection-cadence/run.py"
MOD = runpy.run_path(str(EXAMPLE))
ARMS = (MOD["ARM_A"], MOD["ARM_B"])
summarize = MOD["summarize"]


class PermanentCrossingCadenceTests(unittest.TestCase):
    def test_imputations_reverse_ranking_but_both_compatible_signs_exist(self):
        result = summarize(*ARMS)
        self.assertEqual((result["first_detection_difference"], result["midpoint_difference"]),
                         (F(1), F(-1, 2)))
        contrast = lambda a, b: ((a + 10) - (b + 10)) / F(2)
        self.assertEqual((contrast(1, 6), contrast(8, 5)), (F(-5, 2), F(3, 2)))
        self.assertEqual((result["lower"], result["upper"]), (F(-3), F(2)))
        self.assertFalse(result["lower_included"])
        self.assertFalse(result["upper_included"])
        self.assertEqual(summarize(((5, 8), ARMS[0][1]), ARMS[1])["lower"], F(-1, 2))

    def test_independent_dense_grid_approaches_sharp_bounds(self):
        denom = 19
        for a, b in (ARMS, (((5, 8), (10, None)), ARMS[1]),
                     (((10, None),), ARMS[1]), (ARMS[0], ((10, None),))):
            def means(arm):
                grid = [range(denom * l + 1, denom * r + 1) if r is not None
                        else [10 * denom] for l, r in arm]
                return [F(sum(points), denom * len(arm)) for points in product(*grid)]
            differences = [x - y for x in means(a) for y in means(b)]
            r = summarize(a, b)
            self.assertEqual(min(differences), r["lower"] + (
                F(0) if r["lower_included"] else F(1, denom * len(a))))
            self.assertEqual(max(differences), r["upper"] - (
                F(0) if r["upper_included"] else F(1, denom * len(b))))

    def test_unknown_followup_and_nonbrackets_fail(self):
        for arm in ((), ((4, None),), ((5, 5),), ((1, 11),), ((False, 4),)):
            with self.subTest(arm=arm), self.assertRaises(ValueError):
                summarize(arm, ARMS[1])
        known = summarize(((10, None),), ((10, None),))
        self.assertEqual((known["lower"], known["upper"]), (F(0), F(0)))
        self.assertTrue(known["lower_included"] and known["upper_included"])


class PairedRestrictedOrderTests(unittest.TestCase):
    def test_open_endpoint_and_horizon_tie_keep_different_meaning(self):
        check = MOD["paired_restricted_order_bounds"]
        actual = check([("p1", (4, 8), (0, 4)), ("p2", (10, None), (10, None)),
                        ("p3", (0, 4), (0, 4))])
        self.assertEqual(actual["pairs"], 3)
        self.assertEqual(actual["a_earlier"]["counts"], (0, 1))
        self.assertEqual(actual["tie"]["fractions"], (F(1, 3), F(2, 3)))
        self.assertEqual(actual["a_later"]["fractions"], (F(1, 3), F(2, 3)))
        at_horizon = check([("p", (5, 10), (10, None))])
        self.assertEqual(at_horizon["a_earlier"]["counts"], (0, 1))
        self.assertEqual(at_horizon["tie"]["counts"], (0, 1))
        self.assertEqual(at_horizon["a_later"]["counts"], (0, 0))

    def test_independent_fraction_grid_visits_every_feasible_order(self):
        check = MOD["paired_restricted_order_bounds"]
        h = 4
        spans = [(a, b) for a in range(h) for b in range(a + 1, h + 1)]
        spans += [(h, None)]

        def points(row):
            lo, hi = row
            if hi is None:
                return (F(h),)
            return tuple(F(k, 3) for k in range(3 * lo + 1, 3 * hi + 1))

        for a, b in product(spans, repeat=2):
            observed_orders = {(x > y) - (x < y) for x, y in product(points(a), points(b))}
            answer = check([("p", a, b)], h)
            for name, sign in zip(("a_earlier", "tie", "a_later"), (-1, 0, 1)):
                self.assertEqual(answer[name]["counts"], (int(observed_orders == {sign}),
                                                          int(sign in observed_orders)))

        for a, b, c in product(spans, repeat=3):
            first = {int(x > y) for x, y in product(points(a), points(b))}
            second = {int(x > y) for x, y in product(points(b), points(c))}
            world_counts = {x + y for x, y in product(first, second)}
            answer = check([("p1", a, b), ("p2", b, c)], h)
            self.assertEqual(answer["a_later"]["counts"], (min(world_counts), max(world_counts)))

    def test_cli_and_roster_validations(self):
        import json, subprocess, sys
        from tempfile import TemporaryDirectory
        check = MOD["paired_restricted_order_bounds"]
        for rows in ([], [("p", (0,1), (0,1)), ("p", (0,1), (0,1))],
                     [("p", (0,None), (0,1))], [("p", (0,True), (0,1))],
                     [("p\n1", (0,1), (0,1))]):
            with self.assertRaises(ValueError):
                check(rows, 1)

        with TemporaryDirectory() as temp:
            path = Path(temp) / "pairs.json"
            path.write_text('{"horizon":2,"pairs":[["a",[1,2],[0,1]]]}')
            command = [sys.executable, str(EXAMPLE), "--paired-order-json", str(path)]
            yes = subprocess.run(command, check=True, text=True, capture_output=True)
            self.assertEqual(json.loads(yes.stdout)["a_later"]["fractions"], ["1", "1"])
            path.write_text('{"horizon":2,"horizon":3,"pairs":[]}')
            no = subprocess.run(command, text=True, capture_output=True)
            self.assertEqual(no.returncode, 2)
            self.assertFalse(no.stdout)
