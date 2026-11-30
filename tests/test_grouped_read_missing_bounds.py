from fractions import Fraction as F
from itertools import product
import unittest

from groupbench.metrics import bound_grouped_read_success_difference as bound


class TestGroupedReadMissingBounds(unittest.TestCase):
    def test_shared_missing_current_cannot_flip_each_label_arbitrarily(self):
        plan = {"m": ("g", {"a": False, "b": True})}
        data = [("m", "a", None), ("m", "b", (0, 1))]
        got = bound(data, expected_maps=plan, references={"m": (0, 1)})
        self.assertEqual(got["equal_group_b_minus_a_bounds"], (F(-1, 2), F(1, 2)))
        self.assertEqual(got["unresolved_contrast_draws"], 2)
        # At lower threshold equality differs; at upper threshold it does not.
        got = bound([("m", "a", 0), ("m", "b", 1)], expected_maps=plan,
                    references={"m": (0, 1)})
        self.assertEqual(got["equal_group_b_minus_a_bounds"], (F(1, 2), F(1, 2)))

    def test_attainable_bounds_match_literal_multiple_map_enumeration(self):
        specs = {"a": ("common", {"h": False, "l": True}),
                 "b": ("common", {"h": False, "l": True, "q": True}),
                 "c": ("rare", {"h": False, "l": True})}
        refs = {"a": (0, 1), "b": (1, -1), "c": (0, 0)}
        supports = [None, (-1, 0), (0, 1), (1, 2), (0, 0)]
        points = [-2, -1, F(-1,2), 0, F(1,2), 1, F(3,2), 2]
        for state_a, state_b in product(supports, repeat=2):
            fixed = [("b", "h", 0), ("b", "l", -1), ("b", "q", 1),
                     ("c", "h", 0), ("c", "l", -1)]
            out = bound([("a", "h", state_a), ("a", "l", state_b), *fixed],
                        expected_maps=specs, references=refs)
            valid = lambda p, s: s is None or s[0] <= p <= s[1]
            replay = []
            for h, l in product(points, repeat=2):
                if not (valid(h, state_a) and valid(l, state_b)):
                    continue
                vals = {("a", "h"): h, ("a", "l"): l, **{(m,d):v for m,d,v in fixed}}
                def map_score(key):
                    aa, bb = refs[key]
                    def side(label):
                        v = [vals[key, d] for d, y in specs[key][1].items() if y == label]
                        return F(sum(int((x >= bb) == label) - int((x >= aa) == label) for x in v), len(v))
                    return (side(False) + side(True)) / 2
                replay.append(((map_score("a") + map_score("b")) / 2 + map_score("c")) / 2)
            self.assertEqual(out["equal_group_b_minus_a_bounds"], (min(replay), max(replay)))

    def test_roster_and_improper_supports_rejected_even_for_identical_references(self):
        plan = {"m": ("g", {"a": False, "b": True})}
        args = dict(expected_maps=plan, references={"m": (1, 1)})
        for rows in ([("m", "a", 1)], [("m", "a", 1)]*2,
                     [("m", "a", (1, 0)), ("m", "b", None)],
                     [("m", "a", True), ("m", "b", None)],
                     [("m", "a", (0, float("inf"))), ("m", "b", None)]):
            with self.assertRaises(ValueError):
                bound(rows, **args)
        self.assertEqual(bound([("m", "a", None), ("m", "b", None)], **args)
                         ["equal_group_b_minus_a_bounds"], (F(0), F(0)))
