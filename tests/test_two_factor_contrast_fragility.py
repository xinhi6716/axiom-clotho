import unittest
from itertools import combinations, product

from groupbench.process_contract import audit_two_factor_contrast_fragility as audit


def connected(rows, u, v):
    seen = {u}
    while True:
        before = len(seen)
        for a, b in rows:
            left, right = (0, a), (1, b)
            if left in seen or right in seen:
                seen.update((left, right))
        if len(seen) == before:
            return v in seen


class TestContrastFragility(unittest.TestCase):
    def test_replication_in_bridge_does_not_replace_missing_cell(self):
        a, b = ("a", "b", "c"), ("x", "y", "z")
        rows = [("a", "x"), ("a", "y"), ("b", "x"), ("b", "y"),
                ("b", "z"), ("c", "z"), ("c", "z")]
        results = [
            audit(rows, a_levels=a, b_levels=b, within_factor="A", from_level="a", to_level=v)
            for v in ("b", "c")
        ]
        self.assertEqual(results[0].status, "single_cell_loss_robust")
        self.assertEqual(results[1].status, "single_cell_loss_fragile")
        self.assertEqual(results[1].essential_cells, ((1, 2, 1), (2, 2, 2)))

    def test_compare_every_design_against_remove_then_reachability(self):
        a, b = ("a", "b", "c"), ("x", "y", "z")
        cells = tuple(product(a, b))
        for size in range(1, len(cells) + 1):
            for rows in combinations(cells, size):
                for n, levels in enumerate((a, b)):
                    for u, v in combinations(levels, 2):
                        supported = connected(rows, (n, u), (n, v))
                        essentials = tuple(
                            (a.index(x), b.index(y), 1)
                            for i, (x, y) in enumerate(rows)
                            if supported and not connected(rows[:i] + rows[i+1:], (n, u), (n, v))
                        )
                        out = audit(rows, a_levels=a, b_levels=b, within_factor="AB"[n],
                                    from_level=v, to_level=u)
                        status = ("not_estimable" if not supported else
                                  "single_cell_loss_fragile" if essentials else
                                  "single_cell_loss_robust")
                        self.assertEqual((out.status, out.essential_cells),
                                         (status, essentials), (rows, u, v))

    def test_large_path_is_iterative(self):
        a = tuple(f"a{i}" for i in range(4000))
        b = tuple(f"b{i}" for i in range(len(a) - 1))
        rows = [(a[i+j], x) for i, x in enumerate(b) for j in (0, 1)]
        out = audit(rows, a_levels=a, b_levels=b, within_factor="A",
                    from_level=a[-1], to_level=a[0])
        self.assertEqual(len(out.essential_cells), 7998)

    def test_undeclared_and_degenerate_requests_refused(self):
        for f, u, v in (("A", "a", "a"), ("B", "a", "b"), ("C", "a", "b")):
            with self.subTest(f=f, u=u, v=v), self.assertRaises(ValueError):
                audit([("a", "x")], a_levels=("a", "b"), b_levels=("x",),
                      within_factor=f, from_level=u, to_level=v)
