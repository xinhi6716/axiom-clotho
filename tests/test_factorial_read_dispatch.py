from fractions import Fraction as F
from itertools import product
import unittest

from groupbench.metrics import summarize_factorial_read_dispatch as evaluate


ARMS = ("sparse_fast", "sparse_hold", "dense_fast", "dense_hold")
VS = "valid_accept_rate_bounds"
FT = "false_accept_rate_bounds"
TS = "terminal_valid_rate_bounds"


def make(counts, block="b"):
    rows = [(f"{block}/{arm}", *data) for arm, data in zip(ARMS, counts)]
    return rows, {block: {arm: (r[0], sum(r[1:])) for arm, r in zip(ARMS, rows)}}


class TestFactorialReadDispatch(unittest.TestCase):
    def test_deadline_interaction_with_unchanged_terminal_validity(self):
        rows, plan = make([(80, 6, 0, 10, 4, 0), (74, 5, 0, 16, 5, 0),
                           (86, 7, 0, 4, 3, 0), (73, 5, 0, 17, 5, 0)])
        d = evaluate(rows, expected_blocks=plan)["contrasts"]
        for key, pp in (("dense_minus_sparse_fast", 6), ("dense_minus_sparse_hold", -1),
                        ("hold_minus_fast_sparse", -6), ("hold_minus_fast_dense", -13),
                        ("interaction", -7)):
            self.assertEqual(d[key][VS], (F(pp, 100),) * 2)
            self.assertEqual(d[key][TS], (0, 0))

    def test_endpoint_completions_match_all_contrasts(self):
        coeff = {"dense_minus_sparse_fast": (-1, 0, 1, 0),
                 "dense_minus_sparse_hold": (0, -1, 0, 1),
                 "hold_minus_fast_sparse": (-1, 1, 0, 0),
                 "hold_minus_fast_dense": (0, 0, -1, 1),
                 "interaction": (1, -1, -1, 1)}
        options = tuple(product((False, True), (False, True, None)))
        for types in product(options, repeat=4):
            counts = []
            for accept, label in types:
                k = (0 if accept else 3) + (2 if label is None else int(not label))
                counts.append(tuple(int(i == k) for i in range(6)))
            rows, plan = make(counts)
            got = evaluate(rows, expected_blocks=plan)["contrasts"]
            feasible = {k: {x: [] for x in (VS, FT, TS)} for k in coeff}
            labels = [(False, True) if label is None else (label,) for _, label in types]
            for completion in product(*labels):
                for name, c in coeff.items():
                    for k, f in ((VS, lambda a, y: a and y), (FT, lambda a, y: a and not y),
                                 (TS, lambda a, y: y)):
                        feasible[name][k].append(sum(w * f(a, y) for w, (a, _), y in zip(c, types, completion)))
                self.assertEqual(sum(got[n]["on_time_accept_rate"] for n in ("dense_minus_sparse_fast", "interaction")),
                                 got["dense_minus_sparse_hold"]["on_time_accept_rate"])
            for n, stats in feasible.items():
                for k, values in stats.items():
                    self.assertEqual(got[n][k], (min(values), max(values)))

    def test_equal_block_weights_and_frozen_counts(self):
        rows, plan = make([(0, 0, 0, 0, 1, 0)] * 3 + [(1, 0, 0, 0, 0, 0)], "small")
        big_rows, big_plan = make([(0, 0, 0, 0, 9, 0)] * 4, "big")
        got = evaluate(rows + big_rows, expected_blocks={**plan, **big_plan})
        self.assertEqual(got["total_attempts"], 40)
        self.assertEqual(got["contrasts"]["interaction"][VS], (F(1, 2),) * 2)
        bad = rows[1:] + [rows[1]]
        for observations, frozen in ((bad, plan), (rows[:-1], plan),
                                      ([(rows[0][0], True, 0, 0, 0, 0, 0), *rows[1:]], plan),
                                      (rows, {"small": {**plan["small"], "dense_hold": (rows[-1][0], 2)}})):
            with self.subTest(observations=observations), self.assertRaises(ValueError):
                evaluate(observations, expected_blocks=frozen)
