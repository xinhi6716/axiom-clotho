"""Exact coincidence constrains third-row ordering without merging rows."""

from itertools import permutations, product
import unittest

from tests.test_audit_observed_marker_precedence import (
    NAMES, app, naive, quant_fixture, quantized, rate_fixture, rated, timed, timing_fixture,
)


class CoincidentAcquisitionOrder(unittest.TestCase):
    def test_inherits_both_directions_through_bin_barrier(self):
        # r0 and r2 coincide; r0 < r1 in epoch x. Without propagation,
        # r1 could falsely appear before r2's mark.
        docs, receipts = timing_fixture(("9", "9"), (("0", "0"), ("0", "0")))
        docs[1]["marker_bits"].update(r0=0, r1=2, r2=1, r3=0)
        docs[0]["report_first_marker_prefixes"] = True
        out = timed(docs, receipts)
        self.assertEqual(out["coincident_acquisition_rows"], ["r0", "r2"])
        self.assertEqual(out["possible_classes"], ["A_FIRST"])
        self.assertEqual(out["first_marker_order_prefixes"], {"A_FIRST": ["r2"]})
        self.assertIsNone(out["latency_bridge"]["strict_edge"])
        # A nonzero-width enclosure merely touching zero doesn't assert equality.
        receipts[1]["endpoints"]["r2"]["max_delay"] = "1"
        out = timed(docs, receipts)
        self.assertNotIn("coincident_acquisition_rows", out)
        self.assertIn("first_marker_order_prefixes", out)
        self.assertEqual(out["possible_classes"], ["A_FIRST"])
        self.assertIsNone(out["latency_bridge"]["strict_edge"])

        # r1 < r0 in epoch x; r0 coincides with r2 in epoch y.
        docs, receipts = rate_fixture(elapsed=(0, 0))
        docs[0]["row_bins"].update(r1=0, r0=1)
        docs[0]["report_first_marker_prefixes"] = True
        docs[1]["marker_bits"].update(r0=0, r1=2, r2=1, r3=0)
        out = rated(docs, receipts)
        self.assertEqual(out["first_marker_order_prefixes"], {"B_FIRST": ["r1"]})
        docs[1]["marker_bits"].update(r1=0, r3=2)
        out = rated(docs, receipts)
        self.assertEqual(out["first_marker_order_prefixes"], {"A_FIRST": ["r1", "r2"]})

    def test_physical_tie_does_not_merge_distinct_row_markers(self):
        docs, receipts = rate_fixture(elapsed=(0, 0))
        out = rated(docs, receipts)
        self.assertEqual(out["possible_classes"], ["A_FIRST", "B_FIRST"])
        self.assertNotIn("first_marker_order_prefixes", out)
        self.assertIn("coincident_acquisition_rows", out)

    def test_rate_and_quantized_weak_order_transfer_only_strict_neighbors(self):
        cases = (
            (rated, *rate_fixture(elapsed=(9, 11)), "rate_bridge"),
            (quantized, *quant_fixture(codes=(0, 2), widths=(2, 4), phases=(7, 0),
                                       semantics=(app._NEAREST_EVEN, app._FLOOR)),
             "quantization_bridge"),
        )
        for check, docs, receipts, bridge in cases:
            bare = check(docs, receipts)
            self.assertEqual(bare["possible_classes"], ["A_FIRST", "B_FIRST"])
            self.assertIsNone(bare[bridge]["strict_edge"])
            docs[0]["row_bins"].update(r1=0, r0=1)
            docs[0]["report_first_marker_prefixes"] = True
            docs[1]["marker_bits"].update(r0=0, r1=1, r2=2, r3=0)
            out = check(docs, receipts)
            self.assertEqual(out["first_marker_order_prefixes"], {"A_FIRST": ["r1"]})
            self.assertNotIn("coincident_acquisition_rows", out)
            self.assertIsNone(out[bridge]["strict_edge"])

    def test_against_literal_timestamp_assignments_with_real_prefixes(self):
        # Four original rows, two independently pinned epochs. Enumerate
        # every timestamp placement over four distinct ranks; any feasible
        # strict DAG on four rows admits such a rank representation.
        for direction in (0, 1, -1):
            self.check_literal_timestamp_assignments(direction)

    def check_literal_timestamp_assignments(self, direction):
        ranks = tuple(t for t in product(range(4), repeat=4)
                      if (t[0] == t[2] if not direction else direction*(t[2]-t[0]) >= 0))
        delays = (("0","3" if direction==1 else "0"),("0","3" if direction==-1 else "0"))
        permutations_ = tuple(permutations(range(4)))
        for bx, by in product((0, 1, 2), repeat=2):
            local = [(k, k+1) if b==1 else (k+1,k)
                     for k,b in ((0,bx),(2,by)) if b]
            for cross in ((), ((0,3),), ((1,2),), ((3,1),), ((0,2),), ((2,0),)):
                valid = [t for t in ranks if all(t[x] < t[y] for x,y in local+list(cross))]
                orders = [o for o in permutations_ if any(
                    all(t[x] <= t[y] for x,y in zip(o,o[1:])) for t in valid)]
                docs, receipts = timing_fixture(("0","0"), delays,
                                               [(NAMES[x],NAMES[y]) for x,y in cross])
                docs[0]["row_bins"] = dict(zip(NAMES, (int(bx==2), int(bx==1),
                                                        int(by==2), int(by==1))))
                docs[0]["report_first_marker_prefixes"] = True
                for bits in ((0,2,1,0),(1,0,2,0),(3,2,1,0),(0,1,0,2),(1,2,3,0)):
                    docs[1]["marker_bits"] = dict(zip(NAMES,bits))
                    out = timed(docs,receipts)
                    if not orders:
                        self.assertEqual(out["status"],"HOLD")
                        self.assertNotIn("first_marker_order_prefixes",out)
                        continue
                    expected = {}
                    for order in orders:
                        through = next(i for i,k in enumerate(order) if bits[k])+1
                        expected.setdefault(naive(bits,order),set()).add(
                            tuple(NAMES[k] for k in order[:through]))
                    self.assertEqual(set(out["possible_classes"]),set(expected))
                    for tag,prefix in out["first_marker_order_prefixes"].items():
                        self.assertIn(tuple(prefix),expected[tag])
