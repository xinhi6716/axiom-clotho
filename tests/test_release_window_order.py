from itertools import product
import random
import unittest

from groupbench.elapsed_lag_support import (
    EditionReleaseWindow as Window,
    possible_asof_editions as possible,
)


class ReleaseWindowOrderTests(unittest.TestCase):
    def test_latest_possible_count_and_strict_boundary(self):
        rows = [Window("r1", 0, 4), Window("r2", 4, 5), Window("r3", 5, 6)]
        self.assertEqual(possible(rows, 0), (None,))
        self.assertEqual(possible(rows, 4), (None, "r1"))
        self.assertEqual(possible(rows, 5), ("r1", "r2"))
        self.assertEqual(possible(rows, 6), ("r2", "r3"))
        self.assertEqual(possible(rows, 7), ("r3",))
        self.assertEqual(possible([], 1), (None,))
        huge = 10**90
        self.assertEqual(possible([Window("000", -huge, huge)], 0), (None, "000"))

    def test_order_can_force_identity_despite_overlapping_windows(self):
        rows = [Window("first", 1, 2), Window("second", 1, 2)]
        self.assertEqual(possible(rows, 2), ("first",))
        self.assertEqual(possible(list(reversed(rows)), 2), ("second",))

    def test_fails_closed(self):
        for history, cutoff in [
            ([Window("a", 2, 2), Window("b", 2, 2)], 3),
            ([Window("a", 1, 5), Window("a", 1, 5)], 3),
            ([Window("a", 3, 2)], 3),
            ([Window("a", True, 2)], 3),
            ([Window(" a", 1, 2)], 3),
            ([Window("a", 1, 2)], False),
        ]:
            with self.subTest(history=history, cutoff=cutoff), self.assertRaises(ValueError):
                possible(history, cutoff)

    def test_against_explicit_cartesian_timelines(self):
        rng = random.Random(950)
        for length in range(1, 6):
            for _ in range(60):
                bounds = [sorted(rng.choices(range(-3, 4), k=2)) for _ in range(length)]
                rows = [Window(str(i), a, b) for i, (a, b) in enumerate(bounds)]
                timelines = [
                    ticks
                    for ticks in product(*(range(a, b + 1) for a, b in bounds))
                    if all(a < b for a, b in zip(ticks, ticks[1:]))
                ]
                if not timelines:
                    with self.assertRaisesRegex(ValueError, "strict order"):
                        possible(rows, 0)
                    continue
                for cutoff in range(-4, 6):
                    ids = {
                        next((str(i) for i in reversed(range(length)) if t[i] < cutoff), None)
                        for t in timelines
                    }
                    expected = tuple(k for k in (None, *(r.edition_id for r in rows)) if k in ids)
                    self.assertEqual(possible(rows, cutoff), expected)
