"""Independent plan assertions for rate-bridge coordinate identity."""

from copy import deepcopy
import unittest

from tests.test_audit_observed_marker_precedence import (
    app, bracket_bytes, bracket_fixture, pin, rate_bytes, rate_fixture,
)


class RateClockBasis(unittest.TestCase):
    @staticmethod
    def run_case(inputs, records, basis=None):
        docs = deepcopy(inputs)
        if len(records) == 3:
            args, anchor, rates, close = bracket_bytes(docs, records)
        else:
            args, anchor, rates = rate_bytes(docs, records)
            close = None
        if basis is not None:
            docs[0]["rate_bridge"]["rate_clock_basis"] = basis
        docs[0]["rate_bridge"]["endpoint_acquisitions"] = {"r0": "acq-r0", "r2": "acq-r2"}
        args[:2] = pin(docs[0])
        return app.audit(*args, acquisition_anchor_raw=anchor, effective_rates_raw=rates,
                         closing_anchor_raw=close)

    def test_joint_coordinate_substitution_reverses_legacy_verdict(self):
        docs, records = rate_fixture(rate_ranges=(("11", "11"), ("9", "9")))
        basis = dict(opening_anchor_id="cal-anchor", reference_unit="s",
                     endpoint_tick_units={"r0": "tick-x", "r2": "tick-y"})
        original = self.run_case(docs, records, basis)
        self.assertEqual(original["certified_class"], "A_FIRST")
        self.assertEqual(original["rate_bridge"]["frozen_rate_clock_basis"], basis)
        substituted = deepcopy(records)
        for receipt in substituted:
            receipt["endpoints"]["r0"]["tick_unit"] = "different-tick"
        substituted[1]["endpoints"]["r0"].update(min_rate="8", max_rate="8")
        self.assertEqual(self.run_case(docs, substituted)["certified_class"], "B_FIRST")
        with self.assertRaisesRegex(ValueError, "tick unit differs from frozen clock basis"):
            self.run_case(docs, substituted, basis)
        for key, wrong in (("anchor_id", "other-anchor"), ("reference_unit", "ms")):
            variant = [dict(receipt, **{key: wrong}) for receipt in records]
            self.assertEqual(self.run_case(docs, variant)["certified_class"], "A_FIRST")
            with self.assertRaisesRegex(ValueError, "reference unit or anchor differs"):
                self.run_case(docs, variant, basis)

    def test_bracket_pins_close_handle_and_keeps_legacy_bounds(self):
        docs, records = bracket_fixture()
        basis = dict(opening_anchor_id="cal-anchor", closing_anchor_id="close-anchor",
                     reference_unit="s", endpoint_tick_units={"r0": "tick-x", "r2": "tick-y"})
        legacy = self.run_case(docs, records)
        valid = self.run_case(docs, records, basis)
        self.assertEqual(valid["rate_bridge"]["acquisition_b_minus_a"],
                         legacy["rate_bridge"]["acquisition_b_minus_a"])
        replaced = deepcopy(records)
        replaced[1]["closing_anchor_id"] = replaced[2]["anchor_id"] = "different-close"
        self.assertEqual(self.run_case(docs, replaced)["rate_bridge"]["acquisition_b_minus_a"],
                         legacy["rate_bridge"]["acquisition_b_minus_a"])
        with self.assertRaisesRegex(ValueError, "reference unit or anchor differs"):
            self.run_case(docs, replaced, basis)
        with self.assertRaisesRegex(ValueError, "must cover both marker rows"):
            self.run_case(docs, records, dict(basis, endpoint_tick_units={"r0": "tick-x"}))
        missing_close = dict(basis)
        del missing_close["closing_anchor_id"]
        with self.assertRaises(ValueError):
            self.run_case(docs, records, missing_close)
