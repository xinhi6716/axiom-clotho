import math
import unittest
from fractions import Fraction
from itertools import product

from tools.evaluate_iv_onset_distributions import score_onset_distributions


def row(d, g, truth, forecast, probabilities):
    return dict(device_id=d, group_id=g, observed_bin=truth,
                predicted_bin=forecast, probabilities=probabilities)


class OnsetScoreTest(unittest.TestCase):
    def test_proper_scores_with_independent_fraction_oracle(self):
        n = 5
        for ks in product(range(5), repeat=n):
            if sum(ks) != 4:
                continue
            p = [Fraction(k, 4) for k in ks]
            model = list(map(float, p))
            for truth in range(n):
                group_y = 0 if truth == 0 else 2 if truth == n - 1 else 1
                cdf = lambda cut: sum(p[:cut + 1])
                rps = sum((cdf(cut) - (truth <= cut)) ** 2 for cut in range(n-1)) / (n-1)
                three = [p[0], sum(p[1:-1]), p[-1]]
                brier = sum((w - (i == group_y)) ** 2 for i, w in enumerate(three))
                result = score_onset_distributions([row("d1", "g1", truth, 2, model)], n)
                self.assertEqual(result["macro_rps"], float(rps))
                self.assertEqual(result["macro_state_brier"], float(brier))

    def test_macro_groups_and_missingness_are_explicit(self):
        rows = [
            row("a", "g1", 0, 0, [1, 0, 0, 0]),
            row("b", "g1", 0, None, None),
            row("c", "g1", None, 3, [0, 0, 0, 1]),
            row("d", "g2", 3, 0, [1, 0, 0, 0]),
            row("e", "g3", None, None, None),
        ]
        got = score_onset_distributions(rows, 4)
        self.assertEqual([got[x] for x in ("planned", "observed", "issued", "paired")], [5, 3, 3, 2])
        self.assertEqual((got["planned_groups"], got["scored_groups"]), (3, 2))
        self.assertEqual((got["macro_rps"], got["macro_state_brier"]), (0.5, 1.0))
        confusion = got["confusion"]
        self.assertEqual(confusion["UNKNOWN"]["ABSTAIN"], 1)
        self.assertEqual(confusion["UNKNOWN"]["NO_ATTAINMENT_ON_GRID"], 1)
        self.assertEqual(confusion["INITIAL_AT_OR_ABOVE"]["ABSTAIN"], 1)
        self.assertEqual(confusion["NO_ATTAINMENT_ON_GRID"]["INITIAL_AT_OR_ABOVE"], 1)
        self.assertEqual(got["macro_exact_bin_accuracy_bounds_all_enrolled"], [1/9, 2/9])
        self.assertEqual(got["macro_state_accuracy_bounds_all_enrolled"], [1/9, 2/9])
        self.assertEqual(got["state_hits"], got["exact_bin_hits"])

    def test_later_mae_not_conflated_with_state_or_missing_forecast(self):
        p = [0, 1, 0, 0, 0]
        target = [
            row("a", "g1", 1, 1, p),
            row("b", "g1", 2, 1, p),
            row("c", "g1", 0, 1, p),
            row("d", "g2", 3, 1, p),
            row("e", "g3", 3, None, None),
        ]
        got = score_onset_distributions(target, 5)
        self.assertEqual(got["later_paired"], 3)
        self.assertEqual(got["later_paired_groups"], 2)
        self.assertEqual(got["macro_paired_later_mae_bins"], 1.25)
        self.assertEqual((got["state_hits"], got["exact_bin_hits"]), (3, 1))

    def test_absent_comparable_evidence_has_no_proper_score(self):
        report = score_onset_distributions([row("d1", "g1", None, 2, [0, 0, 1])], 3)
        self.assertEqual(report["macro_exact_bin_accuracy_bounds_all_enrolled"], [0, 1])
        self.assertIsNone(report["macro_rps"])
        self.assertIsNone(report["macro_state_brier"])
        self.assertIsNone(report["macro_paired_later_mae_bins"])

    def test_invalid_identity_shape_bins_and_probability(self):
        good = row("d", "g", 0, 0, [1, 0, 0])
        invalid = [
            [good, good], [dict(good, permuted=True)], [dict(good, device_id=False)],
            [dict(good, group_id="")], [dict(good, observed_bin=True)],
            [dict(good, observed_bin=-1)], [dict(good, predicted_bin=3)],
            [dict(good, predicted_bin=None)], [dict(good, probabilities=None)],
            [dict(good, probabilities=[1, 0])], [dict(good, probabilities=[.99, 0, 0])],
            [dict(good, probabilities=[.5, True, .5])],
            [dict(good, probabilities=[1, -0.1, .1])],
            [dict(good, probabilities=[1, 0, math.nan])],
        ]
        for bad in invalid:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                score_onset_distributions(bad, 3)
        for bins in (True, 2, 4098, 3.0):
            with self.subTest(bins=bins), self.assertRaises(ValueError):
                score_onset_distributions([good], bins)


if __name__ == "__main__":
    unittest.main()
