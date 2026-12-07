import itertools
import unittest

from tools.iv_onset_repeated_apertures import summarize_repeated_apertures


def row(device, group, repeat, currents, voltage=None):
    if voltage is None:
        voltage = list(range(len(currents)))
    return dict(device_id=device, group_id=group, repeat_id=repeat, voltage_v=voltage,
                enclosures=[None if y is None else [y, y] for y in currents])


class TestRepeatedApertures(unittest.TestCase):
    def test_categories_and_nonindependent_repeat_denominator(self):
        rows = [
            row("d1", "g1", "r1", [0, 1, 0, 0, 0]),
            row("d1", "g1", "r2", [0, -1, 2, 0, 0]),
            row("d1", "g1", "r3", [0, None, 1, 0, 0]),
            row("d2", "g2", "r1", [-1, 0, 0, 0, 0]),
            row("d2", "g2", "r2", [0, 0, 0, 0, 0]),
            row("d2", "g2", "r3", [0, 0, 1, 0, 0]),
        ]
        out = summarize_repeated_apertures(rows, 1, 2)
        self.assertEqual([r["classification"] for r in out["rows"]],
                         ["COARSE_MISSED_LATER", "COARSE_DELAYED_LATER", "UNKNOWN_COMPARISON",
                          "SAME_ATTAINMENT", "SAME_ATTAINMENT", "SAME_ATTAINMENT"])
        self.assertEqual((out["planned_devices"], out["planned_repeats"], out["planned_groups"]), (2, 6, 2))
        self.assertEqual(out["device_any_class_counts"]["SAME_ATTAINMENT"], 1)
        self.assertEqual(out["repeat_class_counts"]["SAME_ATTAINMENT"], 3)
        self.assertEqual(out["groups"][0]["planned_repeats"], 3)
        self.assertEqual(out["devices"][0]["identified_later_repeats"], 2)
        self.assertEqual(out["devices"][0]["identified_later_bracket_intersection_v"], [0, 1])
        unchanged = out["rows"][-1]
        self.assertEqual(unchanged["full"]["later_brackets_v"][0]["bracket_v"], [1, 2])
        self.assertEqual(unchanged["coarse"]["later_brackets_v"][0]["bracket_v"], [0, 2])

    def test_descending_brackets_can_have_disconnected_repeat_support(self):
        rows = [row("d", "g", "ra", [0, 2, 0, 0], [1, 0, -1, -2]),
                row("d", "g", "rb", [0, 0, 0, 2], [1, 0, -1, -2])]
        out = summarize_repeated_apertures(rows, 1, 2)
        self.assertEqual(out["rows"][1]["retained_indices"], [0, 2, 3])
        self.assertEqual(out["rows"][1]["full"]["later_brackets_v"][0]["bracket_v"], [-1, -2])
        self.assertEqual(out["devices"][0]["identified_later_bracket_hull_v"], [-2, 1])
        self.assertIsNone(out["devices"][0]["identified_later_bracket_intersection_v"])

    def test_exhaustive_nested_binary_paths(self):
        tested = 0
        for n in range(2, 9):
            for values in itertools.product((0, 1), repeat=n):
                fine = next((k for k, y in enumerate(values) if y), n)
                for stride in (1, 2, 3, 4, n + 3):
                    kept = [k for k in range(n) if k % stride == 0 or k == n - 1]
                    coarse = next((k for k in kept if values[k]), n)
                    expected = ("SAME_ATTAINMENT" if fine == coarse else
                                "COARSE_MISSED_LATER" if coarse == n else "COARSE_DELAYED_LATER")
                    report = summarize_repeated_apertures([row("d", "g", "r", values)], 1, stride)
                    self.assertEqual(report["rows"][0]["classification"], expected)
                    self.assertEqual(report["rows"][0]["retained_indices"], kept)
                    tested += 1
        self.assertEqual(tested, 2540)

    def test_rejects_duplicate_inconsistent_or_malformed_rosters(self):
        ok = row("d", "g", "r", [0, 0, 1])
        for bad in ([ok, ok],
                    [ok, row("d", "other", "new", [0, 1])],
                    [row("d", "g", "r", [0, 1], [0, 0])],
                    [dict(ok, extra=0)],
                    [dict(ok, enclosures=[None, [1, 1], [2, 0]])],
                    []):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                summarize_repeated_apertures(bad, 1, 2)
        for q, s in ((0, 1), (True, 1), (1, False), (1, 0)):
            with self.subTest(q=q, s=s), self.assertRaises(ValueError):
                summarize_repeated_apertures([ok], q, s)
