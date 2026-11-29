from fractions import Fraction as F
from itertools import product
import unittest

from groupbench.metrics import summarize_yoked_verifier_regimes as summarize


def fixture(sparse, dense, block="block"):
    a = tuple((f"{block}/a/{i}", *row) for i, row in enumerate(sparse))
    d = tuple((f"{block}/d/{i}", *row) for i, row in enumerate(dense))
    u, v = f"{block}/sparse", f"{block}/dense"
    return {u: a, v: d}, {block: ((u, tuple(r[0] for r in a)), (v, tuple(r[0] for r in d)))}


SCHED = "schedule_dense_masked_minus_sparse"
EVID = "evidence_dense_visible_minus_dense_masked"
NET = "net_dense_visible_minus_sparse"


class TestYokedVerifierRegimes(unittest.TestCase):
    def test_dense_information_gain_can_coexist_with_net_harm(self):
        rows, plan = fixture([(True, True)] * 80 + [(False, None)] * 20,
                             [(True, True, True)] * 71 + [(False, True, True)] * 6
                             + [(False, False, None)] * 23)
        out = summarize(rows, expected_blocks=plan)
        key = "valid_accept_rate_bounds"
        for name, v in ((SCHED, -9), (EVID, 6), (NET, -3)):
            self.assertEqual(out[name][key], (F(v, 100),) * 2)

    def test_missing_dense_concordant_cancels_visibility_and_masked_only_not_net(self):
        rows, plan = fixture([(False, None), (True, True), (False, None)],
                             [(True, True, None), (True, False, None), (False, True, True)])
        out = summarize(rows, expected_blocks=plan)
        key = "valid_accept_rate_bounds"
        self.assertEqual(out[EVID][key], (0, F(1, 3)))
        self.assertEqual(out[NET][key], (0, F(1, 3)))
        # Adding separately widened intervals would admit positive net gain > 1/3.
        self.assertGreater(out[SCHED][key][1] + out[EVID][key][1], out[NET][key][1])

    def test_every_completion_matches_bounds_for_same_and_separate_traces(self):
        sa = tuple(product((False, True), (False, True, None)))
        de = tuple(product((False, True), (False, True), (False, True, None)))
        for (a, ay), (b, c, dy) in product(sa, de):
            rows, plan = fixture([(a, ay)], [(b, c, dy)])
            got = summarize(rows, expected_blocks=plan)
            for outcome, key in ((True, "valid_accept_rate_bounds"), (False, "false_accept_rate_bounds")):
                candidates = {name: [] for name in (SCHED, EVID, NET)}
                for s, d in product((False, True) if ay is None else (ay,),
                                    (False, True) if dy is None else (dy,)):
                    aa, bb, cc = int(a and s is outcome), int(b and d is outcome), int(c and d is outcome)
                    for name, value in ((SCHED, bb-aa), (EVID, cc-bb), (NET, cc-aa)):
                        candidates[name].append(value)
                for name, values in candidates.items():
                    self.assertEqual(got[name][key], (min(values), max(values)))

    def test_equal_block_weight_differs_from_pooled_attempt_weight(self):
        small, p = fixture([(False, None)], [(False, True, True)], "small")
        big, q = fixture([(False, None)] * 3, [(False, False, None)] * 3, "big")
        out = summarize({**small, **big}, expected_blocks={**p, **q})
        self.assertEqual(out["planned_attempts_per_regime"], 4)
        self.assertEqual(out[EVID]["accept_rate"], F(1, 2))

    def test_no_silent_unit_reuse_missing_rows_or_unequal_counts(self):
        rows, plan = fixture([(True, False)], [(True, False, None)])
        (u, i), (v, j) = plan["block"]
        for data, expected in [
            ({}, plan), ({u: rows[u], v: ()}, plan),
            (rows, {"b": ((u, i), (u, i))}),
            (rows, {"b": ((u, i), (v, i))}),
            (rows, {"b": ((u, i), (v, (*j, "new")))}),
            ({u: (("wrong", True, False),), v: rows[v]}, plan),
        ]:
            with self.subTest(data=data, expected=expected), self.assertRaises(ValueError):
                summarize(data, expected_blocks=expected)
