"""Independent exact completions of a frozen binary forecast roster."""
from collections import Counter
from fractions import Fraction as F
from itertools import product
import random
import unittest

from groupbench.binary.metrics import paired_brier_missing_label_bounds as audit


class BrierMissingLabelTests(unittest.TestCase):
    def test_scope_constraints_and_strict_rank(self):
        rows = [("one", None, .25, .75), ("two", None, .25, .75),
                ("three", 0, .375, .125), ("four", 0, .375, .125)]
        roster = [(x[0], "g") for x in rows]
        bounds = "row_weighted_b_minus_a_brier_bounds"
        self.assertEqual(audit(rows, expected_roster=roster)[bounds], (F(-5, 16), F(3, 16)))
        self.assertEqual(audit(rows, expected_roster=roster, group_event_counts={"g": 1})[bounds],
                         (F(-1, 16), F(-1, 16)))
        self.assertEqual(audit(rows, expected_roster=roster, group_event_counts={"g": 0})[bounds],
                         (F(3, 16), F(3, 16)))

    def test_direct_exhaustive_paired_squares_and_two_weights(self):
        rng = random.Random(49387)
        for _ in range(170):
            n = rng.randrange(1, 8)
            roster = [(str(i), rng.choice(("x", "y", "z"))) for i in range(n)]
            known_group = dict(roster)
            counts = Counter(known_group.values())
            full = [rng.randrange(2) for i in range(n)]
            exact_counts = Counter(g for (_, g), y in zip(roster, full) if y)
            roots = {g: exact_counts[g] for g in counts if rng.randrange(2)}
            rows = [(key, full[i] if rng.randrange(3)==0 else None,
                     rng.randrange(9)/8, rng.randrange(9)/8) for i, (key, _) in enumerate(roster)]
            found = audit(rows[::-1], expected_roster=roster, group_event_counts=roots)
            reverse = audit([(key, y, b, a) for key, y, a, b in rows],
                            expected_roster=roster[::-1], group_event_counts=roots)
            results = [[], []]
            for labels in product(*(range(2) if y is None else (y,) for _,y,_,_ in rows)):
                count = Counter(g for (_,g), y in zip(roster, labels) if y)
                if any(count[g] != total for g, total in roots.items()):
                    continue
                ds = [(F(b)-y)**2-(F(a)-y)**2 for (_,_,a,b), y in zip(rows, labels)]
                results[0].append(sum(ds)/n)
                results[1].append(sum(d/(len(counts)*counts[g]) for d, (_,g) in zip(ds, roster)))
            for mode, scores in zip(("row_weighted", "equal_group"), results):
                k = mode + "_b_minus_a_brier_bounds"
                self.assertEqual(found[k], (min(scores), max(scores)))
                self.assertEqual(reverse[k], (-max(scores), -min(scores)))

    def test_no_imputation_or_population_substitution(self):
        x = ("a", 1, .5, 1.)
        for rows, roster, counts in (
            ([x], [("b", "g")], None),
            ([x, x], [("a", "g")], None),
            ([x], [("a", "g"), ("b", "g")], None),
            ([x], [("a", "g")], {"g": 0}),
            ([x], [("a", "g")], {"g": 2}),
            ([x], [("a", "g")], {"g": True}),
            ([x], [("a", "g")], {"other": 1}),
            ([("a", True, .5, 1.)], [("a", "g")], None),
            ([("a", None, .5, 2.)], [("a", "g")], None),
        ):
            with self.assertRaises(ValueError):
                audit(rows, expected_roster=roster, group_event_counts=counts)
