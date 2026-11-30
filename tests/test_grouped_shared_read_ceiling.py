from fractions import Fraction as F
from itertools import product
import unittest

from groupbench.metrics import compare_grouped_read_references


def report(maps, **kwargs):
    rows = [(name, str(i), label, value)
            for name, (_, draws) in maps.items() for i, (label, value) in enumerate(draws)]
    plan = {name: (group, [str(i) for i in range(len(draws))])
            for name, (group, draws) in maps.items()}
    references = {name: (0, 1) for name in maps}
    return compare_grouped_read_references(rows[::-1], expected_maps=plan, references=references,
                                           **kwargs)


def literal_shared(maps):
    # An independent, direct scan of each distinct candidate cutoff,
    # computing the map and group means afresh for every threshold.
    values = {v for _, rows in maps.values() for _, v in rows}

    def mean(items):
        return sum(items, F(0)) / len(items)

    def score(cut):
        by_group = {}
        for group, rows in maps.values():
            hs = [F(v < cut) for label, v in rows if not label]
            ls = [F(v >= cut) for label, v in rows if label]
            by_group.setdefault(group, []).append((mean(hs) + mean(ls)) / 2)
        return mean([mean(scores) for scores in by_group.values()])

    return max(F(1, 2), *(score(cut) for cut in values))


class SharedReadCeilingTest(unittest.TestCase):
    def test_perfect_per_map_references_may_be_incompatible(self):
        maps = {"a": ("g", [(False, 0), (True, 1)]),
                "b": ("h", [(False, 1), (True, 2)])}
        got = report(maps, include_shared_empirical_ceiling=True)["equal_group"]
        self.assertEqual(got["empirical_threshold_success_ceiling"], F(1))
        self.assertEqual(got["empirical_shared_threshold_success_ceiling"], F(3, 4))
        self.assertEqual(got["empirical_cost_of_shared_threshold"], F(1, 4))

    def test_exact_oracle_weights_groups_maps_and_states(self):
        fixed = [(False, -2), (True, 2), (True, 3)]
        for values in product((0, 1, 2), repeat=6):
            maps = {"a": ("g", [(False, values[0]), (False, values[1]), (True, values[2])]),
                    "b": ("g", [(False, values[3]), (True, values[4]), (True, values[5])]),
                    "c": ("h", fixed)}
            got = report(maps, include_shared_empirical_ceiling=True)["equal_group"]
            self.assertEqual(got["empirical_shared_threshold_success_ceiling"], literal_shared(maps))
            self.assertGreaterEqual(got["empirical_cost_of_shared_threshold"], 0)
            self.assertLessEqual(got["empirical_cost_of_shared_threshold"], F(1, 2))

    def test_option_is_exact_boolean_and_default_is_unchanged(self):
        maps = {"a": ("g", [(False, 0), (True, 1)])}
        legacy = report(maps, include_empirical_ceiling=True)
        self.assertEqual(legacy, report(maps, include_empirical_ceiling=True,
                                        include_shared_empirical_ceiling=False))
        self.assertNotIn("empirical_shared_threshold_success_ceiling", legacy["equal_group"])
        with self.assertRaisesRegex(ValueError, "include_shared_empirical_ceiling must be Boolean"):
            report(maps, include_shared_empirical_ceiling=1)
