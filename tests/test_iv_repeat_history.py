import unittest

from tools.iv_repeat_history import (
    CompletedSweep,
    PreviousSweepFeature,
    ProspectiveSweep,
    previous_sweep_features,
)


class PreviousSweepHistoryTests(unittest.TestCase):
    def test_exact_device_and_ordinal_not_other_device_or_older_sweep(self):
        rows = [
            CompletedSweep("a", 1, 2, 0),
            CompletedSweep("a ", 2, 5, 4),
            CompletedSweep("other", 2, 4, 9),
        ]
        queries = [
            ProspectiveSweep("a", 1, 1),
            ProspectiveSweep("a", 2, 5),
            ProspectiveSweep("a", 3, 9),
            ProspectiveSweep("a ", 3, 9),
        ]
        self.assertEqual(previous_sweep_features(rows, queries), [
            PreviousSweepFeature("first_sweep"),
            PreviousSweepFeature("available", 0),
            PreviousSweepFeature("missing_predecessor"),
            PreviousSweepFeature("available", 4),
        ])

    def test_clock_order_requires_strict_precedence_on_one_epoch(self):
        query = ProspectiveSweep("a", 2, 10, "run1")
        for tick, clock, expected in [
            (9, "run1", "available"),
            (10, "run1", "uncertain_order"),
            (11, "run1", "not_yet_completed"),
            (None, "run1", "uncertain_order"),
            (True, "run1", "uncertain_order"),
            (9, "run2", "uncertain_order"),
        ]:
            with self.subTest(tick=tick, clock=clock):
                value = previous_sweep_features([CompletedSweep("a", 1, tick, -3, clock)], [query])
                self.assertEqual(value, [PreviousSweepFeature(expected, -3 if expected == "available" else None)])
        self.assertEqual(
            previous_sweep_features([CompletedSweep("a", 1, 9, 3)], [ProspectiveSweep("a", 2, None)]),
            [PreviousSweepFeature("uncertain_order")],
        )

    def test_duplicate_predecessor_is_ambiguous_independent_of_order(self):
        rows = [CompletedSweep("a", 1, 9, 3), CompletedSweep("a", 1, 4, 8)]
        query = [ProspectiveSweep("a", 2, 10)]
        for ordering in (rows, rows[::-1], [rows[0], rows[0]]):
            self.assertEqual(previous_sweep_features(iter(ordering), iter(query)), [
                PreviousSweepFeature("ambiguous_predecessor")
            ])

    def test_ineligible_duplicates_do_not_change_an_as_of_value(self):
        known = CompletedSweep("a", 1, 5, -1)
        query = [ProspectiveSweep("a", 2, 10)]
        expected = [PreviousSweepFeature("available", -1)]
        for extra in [
            CompletedSweep("a", 1, 11, 2),
            CompletedSweep("a", 1, 10, 3),
            CompletedSweep("a", 1, None, 4),
            CompletedSweep("a", 1, 1, 5, "other"),
        ]:
            for order in ([known, extra], [extra, known]):
                self.assertEqual(previous_sweep_features(order, query), expected)

    def test_current_future_and_other_device_outcomes_unread(self):
        class UnreadableEndpoint:
            def __init__(self, dev, ordinal, tick):
                self.device_id, self.ordinal, self.completed_at_tick = dev, ordinal, tick
                self.clock_id = "shared"

            @property
            def signed_endpoint_bin(self):
                raise AssertionError("future or off-device outcome accessed")

        rows = [
            CompletedSweep("a", 1, 5, -7),
            UnreadableEndpoint("a", 2, 11),
            UnreadableEndpoint("a", 3, 12),
            UnreadableEndpoint("other", 1, 5),
        ]
        self.assertEqual(previous_sweep_features(rows, [
            ProspectiveSweep("a", 2, 8), ProspectiveSweep("a", 3, 8)
        ]), [
            PreviousSweepFeature("available", -7), PreviousSweepFeature("not_yet_completed")
        ])

    def test_never_treat_missing_endpoint_as_zero_or_bool_as_int(self):
        for endpoint in (None, False):
            self.assertEqual(
                previous_sweep_features([CompletedSweep("a", 1, 1, endpoint)], [
                    ProspectiveSweep("a", 2, 4)
                ]),
                [PreviousSweepFeature("missing_endpoint")],
            )
        with self.assertRaises(ValueError):
            previous_sweep_features([], [ProspectiveSweep("a", True, 4)])
        with self.assertRaises(ValueError):
            previous_sweep_features([CompletedSweep("", 1, 1, 1)], [])


if __name__ == "__main__":
    unittest.main()
