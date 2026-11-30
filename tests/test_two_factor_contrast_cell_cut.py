from itertools import combinations, product
import unittest

from groupbench.process_contract import audit_two_factor_contrast_cell_cut as audit


def connected(rows, u, v):
    seen = {u}
    while True:
        before = len(seen)
        for a, b in rows:
            x, y = (0, a), (1, b)
            if x in seen or y in seen:
                seen.update((x, y))
        if len(seen) == before:
            return v in seen


def exhaustive_cut(rows, u, v):
    for k in range(len(rows) + 1):
        for removed in combinations(rows, k):
            if not connected(set(rows) - set(removed), u, v):
                return k
    raise AssertionError("empty design must be disconnected")


class TestTwoFactorContrastCellCut(unittest.TestCase):
    def test_repeats_do_not_strengthen_structural_minimum_cut(self):
        a, b = ("a", "b"), ("x", "y", "z")
        for k in (2, 3):
            rows = list(product(a, b[:k]))
            with self.subTest(k=k):
                out = audit(rows + [("a", "x")]*30, a_levels=a, b_levels=b,
                            within_factor="A", from_level="a", to_level="b")
                self.assertTrue(out.initially_estimable)
                self.assertEqual(out.minimum_cells_to_disconnect, k)
                self.assertEqual(len(out.one_minimum_cut), k)
                self.assertFalse(connected(set(rows) - {(a[i], b[j])
                    for i, j, _ in out.one_minimum_cut}, (0, "a"), (0, "b")))

    def test_all_three_by_three_designs_against_whole_cell_deletions(self):
        a, b = ("a", "b", "c"), ("x", "y", "z")
        cells = tuple(product(a, b))
        for k in range(1, len(cells)+1):
            for rows in combinations(cells, k):
                for n, levels in enumerate((a, b)):
                    for u, v in combinations(levels, 2):
                        expected = exhaustive_cut(rows, (n, u), (n, v))
                        out = audit(rows, a_levels=a, b_levels=b, within_factor="AB"[n],
                                    from_level=u, to_level=v)
                        self.assertEqual(out.initially_estimable, expected > 0)
                        self.assertEqual(out.minimum_cells_to_disconnect, expected)
                        deleted = {(a[i], b[j]) for i, j, count in out.one_minimum_cut if count == 1}
                        self.assertEqual(len(deleted), expected)
                        self.assertTrue(deleted <= set(rows))
                        self.assertFalse(connected(set(rows) - deleted, (n, u), (n, v)))

    def test_bounded_cost_and_no_hidden_cell_count_conversion(self):
        a = ("s", "t")
        b = tuple(f"cell{i}" for i in range(1025))
        out = audit(list(product(a, b[:1024])), a_levels=a, b_levels=b, within_factor="A",
                    from_level="s", to_level="t")
        self.assertEqual(out.minimum_cells_to_disconnect, 1024)
        with self.assertRaisesRegex(ValueError, "2048 distinct"):
            audit(list(product(a, b)), a_levels=a, b_levels=b, within_factor="A",
                  from_level="s", to_level="t")
