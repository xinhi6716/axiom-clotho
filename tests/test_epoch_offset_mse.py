from fractions import Fraction
from itertools import product
import random
import unittest

from groupbench.interval_evaluation import bound_paired_mse_epoch_offsets as bound


class EpochMseTests(unittest.TestCase):
    def test_common_offset_cancels_but_separate_epochs_reverse(self):
        rows = [("a", 0, 0, 1), ("b", 0, 0, -1)]
        one = [("a", "g1", "x"), ("b", "g2", "x")]
        two = [("a", "g1", "x"), ("b", "g2", "y")]
        self.assertEqual(bound(rows, expected_roster=one, epoch_offsets=[("x", -1, 1)])
                         ["row_weighted"]["b_minus_a_mse_bounds"], (1, 1))
        self.assertEqual(bound(rows, expected_roster=two, epoch_offsets=[("x", -1, 1), ("y", -1, 1)])
                         ["equal_group"]["b_minus_a_mse_bounds"], (-1, 3))

    def test_direct_endpoint_product_and_witness_replay(self):
        rng = random.Random(4106)
        for _ in range(50):
            roster = [(str(i), ("g1", "g2", "g2", "g3")[i % 4], str(i % 3)) for i in range(7)]
            rows = [(r, *(rng.randrange(-4, 5) for _ in range(3))) for r, _, _ in roster]
            raw = [(str(i), -i, i + 1) for i in range(3)]
            def loss(offset, equal_group):
                values = {}
                for (r, y, a, b), (_, g, e) in zip(rows, roster):
                    target = y + offset[e]
                    values.setdefault(g, []).append((b-target)**2-(a-target)**2)
                if equal_group:
                    return sum(Fraction(sum(v), len(v)) for v in values.values()) / len(values)
                return Fraction(sum(sum(v) for v in values.values()), len(rows))
            report = bound(rows[::-1], expected_roster=roster, epoch_offsets=raw[::-1])
            for case in ("row_weighted", "equal_group"):
                options = [loss(dict(zip(("0", "1", "2"), t)), case == "equal_group")
                           for t in product(*(x[1:] for x in raw))]
                want = (min(options), max(options))
                self.assertEqual(report[case]["b_minus_a_mse_bounds"], want)
                self.assertEqual(tuple(loss(dict(v), case == "equal_group") for v in
                                       report[case]["attaining_epoch_offsets"]), want)

    def test_malformed_roster_or_offset_rejected(self):
        rows = [("a", 0, 2, 4), ("b", 0, 2, 4)]
        roster = [("a", "g", "x"), ("b", "g", "y")]
        offsets = [("x", 0, 1), ("y", 0, 1)]
        for a, b, c in [
            (rows[:1], roster, offsets),
            (rows, [roster[0], roster[0]], offsets),
            (rows, roster, offsets[:1]),
            (rows, roster, [offsets[0], ("y", 1, 0)]),
            (rows, roster, [offsets[0], ("y", True, 1)]),
        ]:
            with self.assertRaises(ValueError):
                bound(a, expected_roster=b, epoch_offsets=c)
