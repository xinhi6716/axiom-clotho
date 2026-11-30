from fractions import Fraction as F
from itertools import product
import unittest

from groupbench.metrics import bound_grouped_recall_trajectories as audit


class RecallTrajectoryTest(unittest.TestCase):
    def test_latching_is_not_same_as_crossing_once(self):
        plan = {"a": ("g", ("start", "middle", "end"))}
        got = audit([("a", "end", False), ("a", "middle", True)], expected_checkpoints=plan,
                    terminal_window=2)
        self.assertEqual(got["equal_group"], {
            "ever_success": (F(1), F(1)), "terminal_success": (F(0), F(0)),
            "terminal_window_success": (F(0), F(0)), "relapse": (F(1), F(1)),
        })
        self.assertEqual((got["planned_checkpoints"], got["missing_checkpoints"],
                          got["complete_queries"]), (3, 1, 0))

    def test_exhaustive_unknown_completion_matches_sharp_bounds(self):
        for length in range(1, 6):
            ids = tuple(map(str, range(length)))
            plan = {"a": ("g", ids)}
            for seq in product((False, True, None), repeat=length):
                filled = list(product(*[(False, True) if v is None else (v,) for v in seq]))
                rows = [("a", i, v) for i, v in zip(ids, seq) if v is not None]
                for n in range(1, length+1):
                    result = audit(rows[::-1], expected_checkpoints=plan, terminal_window=n)["equal_group"]
                    events = zip(*[(any(x), x[-1], all(x[-n:]),
                                    any(x[i] and not x[j] for i in range(length)
                                        for j in range(i+1, length))) for x in filled])
                    self.assertEqual(list(result.values()), [(F(min(x)), F(max(x))) for x in events])

    def test_equal_group_and_frozen_order_validation(self):
        plan = {"a": ("many", ("z", "a")), "b": ("many", ("z", "a")),
                "c": ("one", ("z", "a"))}
        rows = [(k, "z", True) for k in plan] + [("a", "a", True), ("b", "a", True), ("c", "a", False)]
        got = audit(rows, expected_checkpoints=plan, terminal_window=2)
        self.assertEqual(got["equal_group"]["terminal_window_success"], (F(1, 2), F(1, 2)))
        self.assertEqual(got["equal_group"]["relapse"], (F(1, 2), F(1, 2)))
        for bad in (rows + [rows[0]], [("a", "x", True)], [("a", "a", 1)]):
            with self.assertRaises(ValueError):
                audit(bad, expected_checkpoints=plan, terminal_window=2)
        with self.assertRaises(ValueError):
            audit([], expected_checkpoints=plan, terminal_window=True)
