"""Compare neighborhood group counts against an independent Fraction oracle."""
from fractions import Fraction
from math import inf, nextafter
from random import Random
import sys
import unittest

from groupbench.input_support import audit_numeric_group_neighborhood_support as audit


class NumericGroupNeighborhoodTests(unittest.TestCase):
    def test_broad_envelopes_hide_hole_and_neighborhood_can_extend_outside(self):
        # The 5-valued query is inside both envelopes but eight samples
        # clustered near endpoints do not supply either nearby group.
        training = [0, 0, 1, 10, 0, 1, 10, 10]
        groups = ["a"] * 4 + ["b"] * 4
        result = audit(training, [5, 0, -1, 5], training_groups=groups,
                       radius=1, minimum_training_groups=2)
        self.assertEqual(result["n_query_rows_without_nearby_training_group"], 2)
        self.assertEqual(result["n_query_rows_meeting_threshold_in_observed_neighborhood"], 2)
        self.assertEqual(result["n_query_rows_meeting_threshold_in_group_envelopes"], 3)
        self.assertEqual(result["n_query_rows_meeting_only_envelope_threshold"], 2)
        self.assertEqual(result["n_query_rows_meeting_only_neighborhood_threshold"], 1)

    def test_closed_touching_intervals_from_one_group_count_once(self):
        result = audit([0, 2, 2, 4, 4, 4], [1, 3, 4], training_groups=[0, 0, 0, 0, 1, 1],
                       radius=1, minimum_training_groups=2)
        self.assertEqual(result["n_query_rows_with_nearby_group_support_below_threshold"], 1)
        self.assertEqual(result["n_query_rows_meeting_threshold_in_observed_neighborhood"], 2)

    def test_exact_boundaries_even_when_float_subtraction_rounds_or_overflows(self):
        self.assertEqual(abs(float(2**54) - (-1.0)), float(2**54))
        result = audit([-1, 0], [2**54], training_groups=[0, 1],
                       radius=2**54, minimum_training_groups=2)
        self.assertEqual(result["n_query_rows_with_nearby_group_support_below_threshold"], 1)
        m = sys.float_info.max
        t = nextafter(0.0, inf)
        result = audit([-m, -t, 0, m], [m, -m, 0], training_groups=[0, 1, 2, 3],
                       radius=m, minimum_training_groups=4)
        self.assertEqual(result["n_query_rows_meeting_threshold_in_observed_neighborhood"], 1)
        self.assertEqual(result["n_query_rows_with_nearby_group_support_below_threshold"], 2)
        zero = audit([-0.0, t], [0.0, t, -t], training_groups=[0, 1],
                     radius=-0.0, minimum_training_groups=1)
        self.assertEqual(zero["n_query_rows_meeting_threshold_in_observed_neighborhood"], 2)

    def test_declared_inputs_fail_closed(self):
        for radius in (True, None, -1, inf, float("nan"), 2**53 + 1):
            with self.subTest(radius=radius), self.assertRaises(ValueError):
                audit([0], [0], training_groups=[0], radius=radius, minimum_training_groups=1)
        for training, queries, groups, threshold in (
            ([], [1], [], 1), ([1], [], [0], 1), ([1], [1], [], 1), ([1], [1], [0], 0),
            ([False], [1], [0], 1), ([1], [float("nan")], [0], 1), ([1], [1], [0], True),
        ):
            with self.subTest(training=training, queries=queries, threshold=threshold), self.assertRaises(ValueError):
                audit(training, queries, training_groups=groups, radius=1, minimum_training_groups=threshold)

    def test_seeded_fraction_oracle_and_order_invariance(self):
        rng = Random(56794)
        m, t = sys.float_info.max, nextafter(0.0, inf)
        v = [-m, -2**54, -2, -1, -t, -0.0, t, 0.1, 1, 2, 2**54, m]
        for _ in range(1400):
            train = rng.choices(v, k=rng.randrange(1, 18))
            query = rng.choices(v, k=rng.randrange(1, 12))
            groups = rng.choices(range(5), k=len(train))
            radius, threshold = rng.choice([0, t, 0.1, 1, 2, 2**54, m]), rng.randrange(1, 7)
            actual = audit(train, query, training_groups=groups, radius=radius,
                           minimum_training_groups=threshold)
            exact = {g: [Fraction(x) for x, gid in zip(train, groups) if gid == g] for g in set(groups)}
            local, envelope = [], []
            for x in map(Fraction, query):
                local.append(sum(any(abs(x - point) <= Fraction(radius) for point in data)
                                 for data in exact.values()))
                envelope.append(sum(min(data) <= x <= max(data) for data in exact.values()))
            expected = [sum(n == 0 for n in local), sum(0 < n < threshold for n in local),
                        sum(n >= threshold for n in local), sum(n >= threshold for n in envelope),
                        sum(b >= threshold > a for a, b in zip(local, envelope)),
                        sum(a >= threshold > b for a, b in zip(local, envelope))]
            self.assertEqual(list(actual.values())[-6:], expected)
            self.assertEqual(actual, audit(train[::-1], query[::-1], training_groups=groups[::-1],
                                           radius=radius, minimum_training_groups=threshold))


if __name__ == "__main__":
    unittest.main()
