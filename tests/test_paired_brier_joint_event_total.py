from fractions import Fraction as F
from itertools import product
import random
import unittest

from groupbench.binary.metrics import paired_brier_missing_label_bounds as bound


class JointTotalTests(unittest.TestCase):
    def test_one_total_across_unequal_groups_changes_cost_order(self):
        rows = [("a", None, 0.0, 0.75), ("b", None, 0.0, 0.5),
                ("c", 0, 0.5, 0.5), ("d", 0, 0.5, 0.5)]
        roster = [("a", "large"), ("b", "small"), ("c", "large"), ("d", "large")]
        got = bound(rows, expected_roster=roster, total_event_count=1)
        self.assertEqual(got["row_weighted_b_minus_a_brier_bounds"], (F(-11,64), F(-3,64)))
        self.assertEqual(got["equal_group_b_minus_a_brier_bounds"], (F(-9,32), F(-1,32)))
        for total in (-1, 5, 3, True, 1.0):
            with self.assertRaises(ValueError):
                bound(rows, expected_roster=roster, total_event_count=total)
        with self.assertRaisesRegex(ValueError, "contradicts"):
            bound(rows, expected_roster=roster, group_event_counts={"large": 1}, total_event_count=0)

    def test_bruteforce_partial_groups_and_known_labels(self):
        rng = random.Random(681)
        for _ in range(70):
            roster = [(str(i), ("m", "n", "m", "y", "n")[i % 5]) for i in range(7)]
            groups = dict(roster)
            truth = [rng.randrange(2) for _ in roster]
            known = [t if rng.randrange(4) == 0 else None for t in truth]
            rows = [(key, label, rng.randrange(5)/4, rng.randrange(5)/4)
                    for (key, _), label in zip(roster, known)]
            fixed = {"n": sum(t for (_, g), t in zip(roster, truth) if g == "n")}
            want = [[], []]
            for trial in product((0,1), repeat=len(rows)):
                if sum(trial) != sum(truth) or any(k is not None and t != k for k,t in zip(known,trial)):
                    continue
                if sum(t for (_, g), t in zip(roster, trial) if g == "n") != fixed["n"]:
                    continue
                ds = {}
                for (key, _, a, b), y in zip(rows, trial):
                    ds.setdefault(groups[key], []).append((F(b)-y)**2 - (F(a)-y)**2)
                want[0].append(sum(sum(v) for v in ds.values()) / len(rows))
                want[1].append(sum(sum(v)/len(v) for v in ds.values()) / len(ds))
            got = bound(rows[::-1], expected_roster=roster, group_event_counts=fixed,
                        total_event_count=sum(truth))
            for k, vals in zip(("row_weighted", "equal_group"), want):
                self.assertEqual(got[k+"_b_minus_a_brier_bounds"], (min(vals), max(vals)))
