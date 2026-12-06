"""Independent ordered physical anchor pins for shared-span rate bridges."""

import unittest

from tests.test_audit_observed_marker_precedence import SCOPE, app, bracket_bytes, bracket_fixture, pin


PAIR = dict(opening_physical_event_sha256="1"*64, closing_physical_event_sha256="2"*64)
OTHER = dict(opening_physical_event_sha256="3"*64, closing_physical_event_sha256="4"*64)


def run_case(elapsed=(1, 2), ticks=(4, 3), actual=PAIR, frozen=None, shared_mode=True):
    inputs, rec = bracket_fixture(elapsed, ticks)
    opening, rates, closing = rec
    if shared_mode:
        del closing["reference_span"]
        opening["physical_event_sha256"] = actual["opening_physical_event_sha256"]
        closing["physical_event_sha256"] = actual["closing_physical_event_sha256"]
    for role in rates["endpoints"].values():
        role.update(min_rate="1", max_rate="2")
    _, opening_raw, rates_raw, closing_raw = bracket_bytes(inputs, rec)
    plan = inputs[0]["rate_bridge"]
    plan["endpoint_acquisitions"] = {"r0": "acq-r0", "r2": "acq-r2"}
    plan["rate_clock_basis"] = dict(opening_anchor_id="cal-anchor",
        closing_anchor_id="close-anchor", reference_unit="s",
        endpoint_tick_units={"r0": "tick-x", "r2": "tick-y"})
    if frozen is not None:
        plan["shared_physical_anchor_pair"] = frozen
    span_raw = None
    if shared_mode:
        span_raw, plan["shared_span_sha256"] = pin(dict(
            context_sha256=SCOPE, reference_unit="s", opening_anchor_id=opening["anchor_id"],
            closing_anchor_id=closing["anchor_id"], reference_span_bounds=["2","3"], **actual))
    return app.audit(*(v for document in inputs for v in pin(document)),
        acquisition_anchor_raw=opening_raw, effective_rates_raw=rates_raw,
        closing_anchor_raw=closing_raw, shared_span_raw=span_raw)


class SharedPhysicalPair(unittest.TestCase):
    def test_substitution_can_reverse_order_despite_matching_labels(self):
        old = run_case()
        accepted = run_case(frozen=PAIR)
        self.assertEqual(accepted["certified_class"], "A_FIRST")
        self.assertEqual(accepted["rate_bridge"]["acquisition_b_minus_a"], ["1/2", "3/2"])
        self.assertEqual(accepted["rate_bridge"]["frozen_shared_physical_anchor_pair"], PAIR)
        self.assertNotIn("frozen_shared_physical_anchor_pair", old["rate_bridge"])
        args = ((2, 1), (3, 4), OTHER)
        self.assertEqual(run_case(*args)["certified_class"], "B_FIRST")
        with self.assertRaisesRegex(ValueError, "differ from frozen physical anchor pair"):
            run_case(*args, frozen=PAIR)

    def test_order_and_scope_are_required(self):
        flipped = dict(zip(PAIR, reversed(list(PAIR.values()))))
        with self.assertRaisesRegex(ValueError, "differ from frozen physical anchor pair"):
            run_case(frozen=flipped)
        with self.assertRaisesRegex(ValueError, "must be distinct"):
            run_case(frozen=dict.fromkeys(PAIR, "1"*64))
        with self.assertRaisesRegex(ValueError, "requires shared span evidence"):
            run_case(frozen=PAIR, shared_mode=False)
        with self.assertRaises(ValueError):
            run_case(frozen=dict(PAIR, opening_physical_event_sha256=True))
