"""Independent literal order checks for possible first-marker prefixes."""

from itertools import combinations, permutations, product
import unittest

from tests.test_audit_observed_marker_precedence import (
    NAMES, audit, fixture, naive, timed, timing_fixture,
)


class FirstMarkerPrefixes(unittest.TestCase):
    def test_all_small_single_epoch_declarations_against_literal_orders(self):
        orders = tuple(permutations(range(4)))
        pairs = tuple(combinations(range(4), 2))
        for tail in product((0, 1), repeat=3):
            bins = (0, *tail)
            for bitmask in (0, 1, 19, 42, 63):
                edges = {p for i, p in enumerate(pairs) if bitmask & (1 << i)}
                if any(bins[a] > bins[b] for a, b in edges):
                    continue
                required = edges | {(a, b) for a, b in product(range(4), repeat=2)
                                    if bins[a] < bins[b]}
                feasible = [order for order in orders
                            if all(order.index(a) < order.index(b) for a, b in required)]
                for marks in product(range(4), repeat=4):
                    if not any(m in (1, 3) for m in marks) or not any(m in (2, 3) for m in marks):
                        continue
                    docs = fixture(bins, marks, [(NAMES[a], NAMES[b]) for a, b in sorted(edges)])
                    docs[0]["report_first_marker_prefixes"] = True
                    out = audit(docs)
                    candidates = {}
                    for order in feasible:
                        through = next(i for i, k in enumerate(order) if marks[k])+1
                        candidates.setdefault(naive(marks, order), set()).add(
                            tuple(NAMES[k] for k in order[:through]))
                    reported = out["first_marker_order_prefixes"]
                    self.assertEqual(set(reported), set(candidates))
                    for tag, prefix in reported.items():
                        self.assertIn(tuple(prefix), candidates[tag])
                        self.assertEqual(prefix[-1], out["possible_first_row_witness"][tag])

    def test_timing_and_virtual_bin_predecessors_include_only_real_rows(self):
        docs, records = timing_fixture(("2", "3"), edges=[("r1", "r2")])
        # The weak timing enclosure leaves cross-epoch order to the actual
        # bridge, which requires r0→(bin barrier)→r1→r2. r0 is unmarked.
        docs[1]["marker_bits"].update(r0=0, r1=0, r2=1, r3=2)
        docs[0]["report_first_marker_prefixes"] = True
        self.assertEqual(timed(docs, records)["first_marker_order_prefixes"],
                         {"A_FIRST": ["r0", "r1", "r2"]})
        docs[0]["row_bins"].update(r1=0)
        docs[2]["edges"] = [["r0", "r1"], ["r1", "r0"]]
        self.assertNotIn("first_marker_order_prefixes", timed(docs, records))

    def test_deterministic_nonproof_flags_and_disjoint_opposing_prefixes(self):
        docs = fixture((0, 1, 0, 1), (0, 1, 0, 2))
        docs[0].update(report_first_marker_prefixes=True,
                       row_epochs=dict(zip(NAMES, ("x", "x", "y", "y"))))
        expected = {"A_FIRST": ["r0", "r1"], "B_FIRST": ["r2", "r3"]}
        self.assertEqual(audit(docs)["first_marker_order_prefixes"], expected)
        for row_key, doc in (("row_bins", docs[0]), ("row_epochs", docs[0]),
                             ("marker_bits", docs[1])):
            doc[row_key] = dict(reversed(list(doc[row_key].items())))
        self.assertEqual(audit(docs)["first_marker_order_prefixes"], expected)
        docs[0]["report_first_marker_prefixes"] = False
        self.assertNotIn("first_marker_order_prefixes", audit(docs))
        docs[0]["report_first_marker_prefixes"] = 1
        with self.assertRaisesRegex(ValueError, "must be boolean"):
            audit(docs)
