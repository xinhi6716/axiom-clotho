"""The opt-in prefix audit can explain why a present class cannot be first."""

import unittest

from tests.test_audit_observed_marker_precedence import timed, timing_fixture


class ExcludedFirstExamples(unittest.TestCase):
    def test_replays_closed_weak_transfer_through_original_bin_barrier(self):
        docs, receipts = timing_fixture(("0", "0"), (("0", "3"), ("0", "0")))
        docs[0]["row_bins"].update(r0=1, r1=0, r2=0, r3=0)
        docs[1]["marker_bits"].update(r0=0, r1=1, r2=2, r3=0)
        docs[0]["report_first_marker_prefixes"] = True
        out = timed(docs, receipts)
        self.assertEqual(out["possible_classes"], ["A_FIRST"])
        self.assertIsNone(out["latency_bridge"]["strict_edge"])
        self.assertEqual(out["blocked_first_marker_examples"], {"B_FIRST": {
            "blocked_row": "r2", "blocking_marked_row": "r1", "strict_path": [
                {"before": {"row": "r1"}, "after": {"bin_barrier": {"epoch": "x", "lower_bin": 0}},
                 "basis": "STRICT_WITHIN_EPOCH_BIN_ORDER"},
                {"before": {"bin_barrier": {"epoch": "x", "lower_bin": 0}}, "after": {"row": "r2"},
                 "basis": "STRICT_VIA_CLOSED_WEAK_BOUND",
                 "strict_step": {
                     "before": {"bin_barrier": {"epoch": "x", "lower_bin": 0}},
                     "after": {"row": "r0"}, "basis": "STRICT_WITHIN_EPOCH_BIN_ORDER"},
                 "weak_before_or_equal": ["r0", "r2"]},
            ]}})
        docs[0]["report_first_marker_prefixes"] = False
        self.assertNotIn("blocked_first_marker_examples", timed(docs, receipts))

    def test_does_not_explain_an_absent_class_or_invent_a_blocker(self):
        docs, receipts = timing_fixture(("0", "0"), (("0", "3"), ("0", "0")))
        docs[1]["marker_bits"].update(r0=1, r1=0, r2=2, r3=0)
        docs[0]["report_first_marker_prefixes"] = True
        out = timed(docs, receipts)
        self.assertEqual(out["possible_classes"], ["A_FIRST", "B_FIRST"])
        self.assertNotIn("blocked_first_marker_examples", out)

    def test_strict_timing_step_has_timing_basis(self):
        docs, receipts = timing_fixture(("0", "9"), (("0", "1"), ("0", "1")))
        docs[1]["marker_bits"].update(r0=1, r1=0, r2=2, r3=0)
        docs[0]["report_first_marker_prefixes"] = True
        out = timed(docs, receipts)
        self.assertEqual(out["blocked_first_marker_examples"]["B_FIRST"]["strict_path"], [
            {"before": {"row": "r0"}, "after": {"row": "r2"}, "basis": "LATENCY_ENCLOSURE"}
        ])


    def test_matching_numeric_and_declared_receipts_keep_both_provenance_roles(self):
        docs, receipts = timing_fixture(("0", "9"), (("0", "1"), ("0", "1")),
                                        edges=[("r0", "r2")])
        docs[1]["marker_bits"].update(r0=1, r1=0, r2=2, r3=0)
        docs[0]["report_first_marker_prefixes"] = True
        out = timed(docs, receipts)
        self.assertEqual(out["possible_classes"], ["A_FIRST"])
        self.assertEqual(out["blocked_first_marker_examples"]["B_FIRST"]["strict_path"], [
            {"before": {"row": "r0"}, "after": {"row": "r2"}, "basis": "DECLARED_EPOCH_BRIDGE",
             "also_supported_by": "LATENCY_ENCLOSURE"}
        ])

        docs[2]["bridge_edges"].append(["r2", "r0"])
        out = timed(docs, receipts)
        self.assertEqual((out["status"], out["reason"]), ("HOLD", "CYCLIC_PRECEDENCE"))
        self.assertEqual(out["contradictory_timing_cycle"], {
            "timing_edge": {"before": "r0", "after": "r2", "basis": "LATENCY_ENCLOSURE"},
            "declared_return_path": [{"before": "r2", "after": "r0", "basis": "DECLARED_EPOCH_BRIDGE"}],
            "declared_cycle_without_timing": True,
        })


if __name__ == "__main__":
    unittest.main()
