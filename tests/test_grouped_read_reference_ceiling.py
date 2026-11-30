from fractions import Fraction
from itertools import product
from sys import float_info
import unittest

from groupbench.metrics import compare_grouped_read_references


def evaluate(maps, references, **kwargs):
    plan = {name: (group, tuple(str(i) for i in range(len(draws))))
            for name, (group, draws) in maps.items()}
    rows = [(name, str(i), label, current) for name, (_, draws) in maps.items()
            for i, (label, current) in enumerate(draws)]
    return compare_grouped_read_references(rows[::-1], expected_maps=plan,
                                           references=references, **kwargs)


class TestGroupedReferenceCeiling(unittest.TestCase):
    def test_ceiling_matches_independent_exhaustive_threshold_enumeration(self):
        for values in product((-1, 0, 1), repeat=5):
            labels = (False, False, True, True, True)
            scores = []
            for reference in (min(values) - 1, *set(values), max(values) + 1):
                h = sum(i < reference for i in values[:2])
                l = sum(i >= reference for i in values[2:])
                scores.append((Fraction(h, 2) + Fraction(l, 3)) / 2)
            got = evaluate({"m": ("g", list(zip(labels, values)))}, {"m": (-1, 1)},
                           include_empirical_ceiling=True)["equal_group"]
            self.assertEqual(got["empirical_threshold_success_ceiling"], max(scores))
            for model in ("a", "b"):
                self.assertEqual(got[f"success_gap_to_ceiling_{model}"],
                                 max(scores) - got[f"balanced_success_{model}"])
                self.assertGreaterEqual(got[f"success_gap_to_ceiling_{model}"], 0)

    def test_uses_equal_maps_and_equal_groups_not_pooling_and_handles_max_float(self):
        largest = float_info.max
        maps = {"m": ("a", [(False, largest), (True, largest)]),
                "n": ("a", [(False, 0), (True, 1)]),
                "p": ("b", [(False, 1), (True, 0)])}
        references = {"m": (largest, -largest), "n": (0, 1), "p": (0, 1)}
        result = evaluate(maps, references, include_empirical_ceiling=True)
        self.assertEqual(result["by_group"]["a"]["empirical_threshold_success_ceiling"],
                         Fraction(3, 4))
        self.assertEqual(result["by_group"]["b"]["empirical_threshold_success_ceiling"],
                         Fraction(1, 2))
        self.assertEqual(result["equal_group"]["empirical_threshold_success_ceiling"],
                         Fraction(5, 8))
        self.assertEqual(result["equal_group"]["success_gap_to_ceiling_b"],
                         Fraction(1, 4))

    def test_default_schema_unchanged_and_non_boolean_flag_rejected(self):
        maps = {"m": ("g", [(False, 0), (True, 1)])}
        refs = {"m": (0, 1)}
        legacy = evaluate(maps, refs)
        self.assertEqual(legacy, evaluate(maps, refs, include_empirical_ceiling=False))
        self.assertNotIn("empirical_threshold_success_ceiling", legacy["equal_group"])
        with self.assertRaisesRegex(ValueError, "Boolean"):
            evaluate(maps, refs, include_empirical_ceiling=1)
