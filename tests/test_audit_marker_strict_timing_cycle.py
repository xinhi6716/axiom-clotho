"""Replay strict timing-versus-precedence contradictions from observed rows."""

from copy import deepcopy
import unittest

from tests.test_audit_observed_marker_precedence import (
    quant_fixture, quantized, rate_fixture, rated, timing_fixture, timed,
)


def hop(a, b, basis):
    return {"before": a, "after": b, "basis": basis}


class StrictTimingCycle(unittest.TestCase):
    def test_certificate_modes_replay_deterministic_return_path(self):
        # Quantized cells touch at an open bound; the timing order is
        # strict even when neither attainable lag is a positive minimum.
        for basis, encode, fixtures in (
                ("LATENCY_ENCLOSURE", timed, lambda: timing_fixture(
                    ("10", "13"), edges=[("r3", "r1")])),
                ("RATE_ENCLOSURE", rated, lambda: rate_fixture(
                    elapsed=(10, 30), edges=[("r3", "r1")])),
                ("QUANTIZATION_ENCLOSURE", quantized, lambda: quant_fixture(
                    edges=[("r3", "r1")]))):
            docs, records = fixtures()
            expected = {
                "timing_edge": hop("r0", "r2", basis),
                "declared_return_path": [
                    hop("r2", "spare-a", "STRICT_WITHIN_EPOCH_BIN_ORDER"),
                    hop("spare-a", "r3", "STRICT_WITHIN_EPOCH_BIN_ORDER"),
                    hop("r3", "r1", "DECLARED_EPOCH_BRIDGE"),
                    hop("r1", "r0", "DECLARED_WITHIN_BIN_EDGE"),
                ],
            }
            for insertion in (("spare-a", "spare-b"), ("spare-b", "spare-a")):
                inputs = deepcopy(docs)
                inputs[0]["row_bins"].update(r0=1, r3=2)
                for row in insertion:
                    inputs[0]["row_bins"][row] = 1
                    inputs[0]["row_epochs"][row] = "y"
                    inputs[1]["marker_bits"][row] = 0
                inputs[2]["edges"] = [["r1", "r0"]]
                with self.subTest(basis=basis, insertion=insertion):
                    out = encode(inputs, records)
                    self.assertEqual((out["status"], out["reason"]),
                                     ("HOLD", "CYCLIC_PRECEDENCE"))
                    self.assertEqual(out["contradictory_timing_cycle"], expected)

    def test_reversed_and_unrelated_cycles_are_distinguished(self):
        out = timed(*timing_fixture(("13", "10"), edges=[("r0", "r2")]))
        self.assertEqual(out["contradictory_timing_cycle"], {
            "timing_edge": hop("r2", "r0", "LATENCY_ENCLOSURE"),
            "declared_return_path": [hop("r0", "r2", "DECLARED_EPOCH_BRIDGE")],
        })
        docs, records = timing_fixture(("10", "13"))
        # Cyclic receipt in y points nowhere back to the timing origin r0.
        docs[0]["row_bins"]["r3"] = 0
        docs[2]["edges"] = [["r2", "r3"], ["r3", "r2"]]
        out = timed(docs, records)
        self.assertEqual(out["reason"], "CYCLIC_PRECEDENCE")
        self.assertNotIn("contradictory_timing_cycle", out)

    def test_weak_boundary_retains_its_own_diagnostic(self):
        out = timed(*timing_fixture(("10", "12"), edges=[("r2", "r0")]))
        self.assertEqual(out["reason"], "CONTRADICTS_LATENCY_ENCLOSURE")
        self.assertEqual(out["conflicting_strict_path"], [
            hop("r2", "r0", "DECLARED_EPOCH_BRIDGE")])
        self.assertNotIn("contradictory_timing_cycle", out)
