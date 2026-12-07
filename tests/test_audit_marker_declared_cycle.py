"""Declared-only precedence conflicts can be replayed without timing inputs."""

import unittest

from tests.test_audit_observed_marker_precedence import audit, fixture, timing_fixture


class DeclaredCycle(unittest.TestCase):
    def test_replays_closed_declared_cycle_through_two_bin_barriers(self):
        docs, _ = timing_fixture(edges=[("r1", "r2"), ("r3", "r0")])
        self.assertNotIn("declared_cycle_example", audit(docs))
        docs[0]["report_first_marker_prefixes"] = True
        out = audit(docs)
        self.assertEqual((out["status"], out["reason"]), ("HOLD", "CYCLIC_PRECEDENCE"))
        self.assertNotIn("first_marker_order_prefixes", out)
        cycle = out["declared_cycle_example"]
        self.assertEqual([(x["before"], x["after"], x["basis"]) for x in cycle], [
            ("r0", "r1", "STRICT_WITHIN_EPOCH_BIN_ORDER"),
            ("r1", "r2", "DECLARED_EPOCH_BRIDGE"),
            ("r2", "r3", "STRICT_WITHIN_EPOCH_BIN_ORDER"),
            ("r3", "r0", "DECLARED_EPOCH_BRIDGE"),
        ])
        docs[2]["bridge_edges"].reverse()
        docs[0]["row_bins"] = dict(reversed(list(docs[0]["row_bins"].items())))
        self.assertEqual(audit(docs)["declared_cycle_example"], cycle)

    def test_real_cycle_can_be_deeper_than_recursion_limit(self):
        n = 1500
        names = [f"n{i:04d}" for i in range(n)]
        docs = fixture()
        docs[0].update(report_first_marker_prefixes=True, row_bins=dict.fromkeys(names, 0))
        docs[1]["marker_bits"] = {k: 1 if i == 0 else 2 if i == 1 else 0
                                   for i, k in enumerate(names)}
        docs[2]["edges"] = [list(pair) for pair in zip(names, names[1:]+names[:1])]
        cycle = audit(docs)["declared_cycle_example"]
        self.assertEqual(len(cycle), n)
        for i, hop in enumerate(cycle):
            self.assertEqual(hop, {"before": names[i], "after": names[(i+1) % n],
                                   "basis": "DECLARED_WITHIN_BIN_EDGE"})

    def test_does_not_attribute_cycle_to_downstream_residual_row(self):
        docs = fixture(bins=(0, 0, 0, 0), edges=(("r1","r2"), ("r2","r1"),
                                                  ("r2","r0"), ("r0","r3")))
        docs[0]["report_first_marker_prefixes"] = True
        self.assertEqual([(x["before"], x["after"]) for x in audit(docs)["declared_cycle_example"]],
                         [("r1","r2"), ("r2","r1")])


if __name__ == "__main__":
    unittest.main()
