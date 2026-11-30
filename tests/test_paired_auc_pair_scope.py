"""Pair-scope AUC is exact and distinguishes pooled site offsets from ranking."""
from fractions import Fraction
import random
import unittest

from groupbench.binary.metrics import paired_auc_tie_audit


class PairScopeTest(unittest.TestCase):
    def test_pooled_improves_while_every_within_site_ranking_reverses(self):
        rows = [("n0", 0, 0, 10), ("p0", 1, 1, 9), ("p1", 1, 1, 9),
                ("p2", 1, 1, 9), ("n1", 0, 10, 1), ("n2", 0, 10, 1),
                ("n3", 0, 10, 1), ("p3", 1, 11, 0)]
        roster = [(r[0], "site-a" if i < 4 else "site-b") for i, r in enumerate(rows)]
        report = paired_auc_tie_audit(rows, expected_roster=roster)
        scope = report["pair_scope_decomposition"]
        self.assertEqual(report["pooled"]["a"]["auc"], Fraction(7, 16))
        self.assertEqual(report["pooled"]["b"]["auc"], Fraction(9, 16))
        self.assertEqual(report["equal_group"]["auc_b_minus_a"], -1)
        self.assertEqual(scope["same_group"]["auc_b_minus_a"], -1)
        self.assertEqual(scope["cross_group"]["auc_b_minus_a"], Fraction(4, 5))
        self.assertEqual(scope["pooled_auc_delta_from_same_group"], Fraction(-6, 16))
        self.assertEqual(scope["pooled_auc_delta_from_cross_group"], Fraction(8, 16))

    def test_missing_scope_has_no_auc_and_zero_pooled_contribution(self):
        rows = [("n", 0, 1, 0), ("p", 1, 0, 1)]
        for groups, missing, present in (
            (("a", "b"), "same_group", "cross_group"),
            (("a", "a"), "cross_group", "same_group"),
        ):
            with self.subTest(groups=groups):
                report = paired_auc_tie_audit(rows, expected_roster=[("n", groups[0]), ("p", groups[1])])
                scope = report["pair_scope_decomposition"]
                self.assertIsNone(scope[missing])
                self.assertEqual(scope["pooled_auc_delta_from_" + missing], 0)
                self.assertEqual(scope["pooled_auc_delta_from_" + present], 1)

    def test_matches_enumerated_pairs_including_ties_and_single_label_groups(self):
        rng = random.Random(961755)
        for _ in range(1200):
            n = rng.randrange(2, 20)
            groups = [rng.randrange(1, 5) for _ in range(n)]
            labels = [0, 1] + [rng.randrange(2) for _ in range(n - 2)]
            rows = [(str(i), labels[i], rng.randrange(-2, 3), rng.randrange(-2, 3)) for i in range(n)]
            roster = [(str(i), str(groups[i])) for i in range(n)]
            report = paired_auc_tie_audit(rows, expected_roster=roster)
            split = report["pair_scope_decomposition"]
            pooled = report["pooled"]
            for scope, same in (("same_group", True), ("cross_group", False)):
                pairs = [(i, j) for i in range(n) for j in range(n)
                         if labels[i] == 1 and labels[j] == 0 and (groups[i] == groups[j]) == same]
                if not pairs:
                    self.assertIsNone(split[scope])
                    continue
                self.assertEqual(split[scope]["n_positive_negative_pairs"], len(pairs))
                for model, column in (("a", 2), ("b", 3)):
                    wins = sum(rows[i][column] > rows[j][column] for i, j in pairs)
                    ties = sum(rows[i][column] == rows[j][column] for i, j in pairs)
                    result = split[scope][model]
                    self.assertEqual((result["wins"], result["ties"], result["losses"]),
                                     (wins, ties, len(pairs) - wins - ties))
                    self.assertEqual(result["auc"], Fraction(2 * wins + ties, 2 * len(pairs)))
                    self.assertEqual(result["tie_refinement_auc_bounds"],
                                     (Fraction(wins, len(pairs)), Fraction(wins + ties, len(pairs))))
            self.assertEqual(split["pooled_auc_delta_from_same_group"]
                             + split["pooled_auc_delta_from_cross_group"], pooled["auc_b_minus_a"])


if __name__ == "__main__":
    unittest.main()
