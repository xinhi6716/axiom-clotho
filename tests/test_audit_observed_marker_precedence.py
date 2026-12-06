"""Finite controls for the externally pinned first-observed-marker audit."""

from copy import deepcopy
from hashlib import sha256
from itertools import permutations, product
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools import audit_observed_marker_precedence as app


NAMES = ("r0", "r1", "r2", "r3")
SCOPE, SOURCE = "a"*64, "b"*64
TOOL = Path(app.__file__).resolve()


def fixture(bins=(0, 0, 1, 1), marks=(1, 2, 0, 0), edges=()):
    return [
        dict(context_sha256=SCOPE, precedence_source_sha256=SOURCE,
             strictly_ordered_bins=True, row_bins=dict(zip(NAMES, bins))),
        dict(context_sha256=SCOPE, marker_bits=dict(zip(NAMES, marks))),
        dict(context_sha256=SCOPE, precedence_source_sha256=SOURCE,
             edges=[list(x) for x in edges]),
    ]


def pin(obj):
    raw = json.dumps(obj).encode()
    return raw, sha256(raw).hexdigest()


def audit(inputs):
    return app.audit(*(v for obj in inputs for v in pin(obj)))


def naive(marks, order):
    a = next(i for i, row in enumerate(order) if marks[row] in (1, 3))
    b = next(i for i, row in enumerate(order) if marks[row] in (2, 3))
    return "A_FIRST" if a < b else "B_FIRST" if a > b else "SAME_ROW"


def timing_fixture(ticks=("2", "3"), delays=(("0", "2"), ("0", "2")), edges=()):
    inputs = fixture(bins=(0, 1, 0, 1), marks=(1, 0, 2, 0))
    inputs[0]["row_epochs"] = dict(zip(NAMES, ("x", "x", "y", "y")))
    if edges:
        inputs[0]["epoch_bridge_source_sha256"] = "c"*64
        inputs[2].update(epoch_bridge_source_sha256="c"*64, bridge_edges=[list(x) for x in edges])
    records = [{}, {}]
    for k, row in enumerate(("r0", "r2")):
        event = dict(acquisition_id="acq-"+row, route_id="route-"+row,
                     event_semantics="ACQUISITION_START")
        records[0][row] = {**event, "receipt_tick": ticks[k]}
        records[1][row] = {**event, "min_delay": delays[k][0], "max_delay": delays[k][1]}
    return inputs, [dict(context_sha256=SCOPE, host_clock="host-1", tick_unit="ns", endpoints=r)
                    for r in records]


def timed_bytes(inputs, records):
    host, hp = pin(records[0])
    latency, lp = pin(records[1])
    inputs[0]["latency_bridge"] = dict(endpoint_order=["r0", "r2"],
                                      host_receipts_sha256=hp, latency_bounds_sha256=lp)
    return [v for document in inputs for v in pin(document)], host, latency


def timed(inputs, records):
    args, host, latency = timed_bytes(inputs, records)
    return app.audit(*args, host_receipts_raw=host, latency_bounds_raw=latency)



def rate_fixture(elapsed=(55, 54), rate_ranges=(("9", "11"), ("9", "11")),
                 origins=(100, -50), edges=()):
    inputs, _ = timing_fixture(edges=edges)
    events, bounds = {}, {}
    for i, (row, epoch) in enumerate((("r0", "x"), ("r2", "y"))):
        role = dict(event_semantics="ACQUISITION_START", acquisition_id="acq-"+row,
                    clock_epoch=epoch, tick_unit="tick-"+epoch)
        events[row] = {**role, "anchor_tick": str(origins[i]),
                       "acquisition_tick": str(origins[i]+elapsed[i])}
        bounds[row] = {**role, "min_rate": rate_ranges[i][0], "max_rate": rate_ranges[i][1],
                       "max_elapsed_ticks": "220"}
    scope = dict(context_sha256=SCOPE, anchor_id="cal-anchor", reference_unit="s")
    return inputs, [
        {**scope, "anchor_relation": "EXACT_SIMULTANEOUS_ACQUISITION_ANCHOR", "endpoints":events},
        {**scope, "endpoints":bounds},
    ]


def rate_bytes(inputs, records):
    anchor, anchor_sha = pin(records[0])
    bounds, bounds_sha = pin(records[1])
    inputs[0]["rate_bridge"] = dict(endpoint_order=["r0", "r2"],
                                   acquisition_anchor_sha256=anchor_sha,
                                   effective_rates_sha256=bounds_sha)
    return [v for document in inputs for v in pin(document)], anchor, bounds


def rated(inputs, records):
    args, anchor, bounds = rate_bytes(inputs, records)
    return app.audit(*args, acquisition_anchor_raw=anchor, effective_rates_raw=bounds)



def bracket_fixture(elapsed=(55, 54), ticks=(120, 120), origins=(100, -50)):
    inputs, records = rate_fixture(elapsed, origins=origins)
    opening, rates = records
    closing = {**opening, "anchor_id": "close-anchor", "opening_anchor_id": opening["anchor_id"],
               "reference_span": "12", "endpoints": {}}
    for j, (row, event) in enumerate(opening["endpoints"].items()):
        closing["endpoints"][row] = {k: v for k, v in event.items() if k != "acquisition_tick"}
        closing["endpoints"][row]["anchor_tick"] = str(origins[j]+ticks[j])
    rates.update(closing_anchor_id="close-anchor", rate_support="HARD_ALL_SUBSEGMENTS_IN_BRACKET")
    return inputs, [opening, rates, closing]


def bracket_bytes(inputs, records):
    _, opening, rates = rate_bytes(inputs, records)
    closing, closing_pin = pin(records[2])
    inputs[0]["rate_bridge"]["closing_anchor_sha256"] = closing_pin
    return [v for document in inputs for v in pin(document)], opening, rates, closing


def bracketed(inputs, records):
    args, opening, rates, closing = bracket_bytes(inputs, records)
    return app.audit(*args, acquisition_anchor_raw=opening, effective_rates_raw=rates,
                     closing_anchor_raw=closing)


def quant_fixture(codes=(3, 2), widths=(2, 4), phases=(0, 0), edges=(),
                  semantics=(app._FLOOR, app._FLOOR)):
    inputs, _ = timing_fixture(edges=edges)
    fields = dict(context_sha256=SCOPE, physical_reference_sha256="d"*64, reference_unit="s")
    events, certs = {}, {}
    for i, (row, epoch) in enumerate((("r0", "x"), ("r2", "y"))):
        role = dict(event_semantics="ACQUISITION_START", acquisition_id="acq-"+row,
                    clock_epoch=epoch, clock_domain="clock-"+epoch)
        events[row] = dict(role, code=str(codes[i]))
        certs[row] = dict(role, semantics=semantics[i],
                          phase=str(phases[i]), width=str(widths[i]), first_code="-2", last_code="20")
    return inputs, [dict(fields, endpoints=events), dict(fields, endpoints=certs)]


def quant_bytes(inputs, records):
    eraw, epin = pin(records[0])
    qraw, qpin = pin(records[1])
    inputs[0]["quantization_bridge"] = dict(endpoint_order=["r0", "r2"],
                                          quantized_events_sha256=epin,
                                          quantizer_certificates_sha256=qpin)
    return [v for doc in inputs for v in pin(doc)], eraw, qraw


def quantized(inputs, records):
    args, eraw, qraw = quant_bytes(inputs, records)
    return app.audit(*args, quantized_events_raw=eraw, quantizer_certificates_raw=qraw)


class TestObservedPrecedence(unittest.TestCase):
    def test_quantized_touching_excluded_boundary_and_graph_conflict(self):
        out = quantized(*quant_fixture())
        q = out["quantization_bridge"]
        self.assertEqual(q["physical_cells"], {
            "r0": {"bounds": ["6", "8"], "closed": [True, False]},
            "r2": {"bounds": ["8", "12"], "closed": [True, False]}})
        self.assertEqual(q["acquisition_b_minus_a"], {"bounds": ["0", "6"], "closed": [False, False]})
        self.assertEqual(out["certified_class"], "A_FIRST")
        contradictory = quantized(*quant_fixture(edges=[("r2", "r0")]))
        self.assertEqual((contradictory["status"], contradictory["reason"]), ("HOLD", "CYCLIC_PRECEDENCE"))
        reverse = quantized(*quant_fixture(codes=(2, 3), widths=(4, 2)))
        self.assertEqual(reverse["certified_class"], "B_FIRST")
        overlap = quantized(*quant_fixture(codes=(3, 1)))
        self.assertIsNone(overlap["certified_class"])
        self.assertEqual(overlap["possible_classes"], ["A_FIRST", "B_FIRST"])

    def test_quantized_rational_roles_bounds_and_missing_receipts(self):
        inputs, records = quant_fixture(codes=(0, -1), widths=("1/3", "1/2"),
                                        phases=("1/6", "1/6"))
        out = quantized(inputs, records)
        self.assertEqual(out["quantization_bridge"]["acquisition_b_minus_a"],
                         {"bounds": ["-5/6", "0"], "closed": [False, False]})
        args, eraw, qraw = quant_bytes(inputs, records)
        with self.assertRaisesRegex(ValueError, "both frozen"):
            app.audit(*args, quantized_events_raw=eraw)
        with self.assertRaisesRegex(ValueError, "externally pinned"):
            app.audit(*args, quantized_events_raw=eraw, quantizer_certificates_raw=qraw+b" ")
        for side, field, value, reason in (
            (1, "semantics", "NEAREST", "half-open"), (1, "width", "0", "positive"),
            (1, "first_code", "1", "certified scope"), (0, "code", "0.0", "integer"),
            (0, "clock_domain", "wrong", "target role"), (1, "acquisition_id", "wrong", "target role"),
        ):
            mutated = deepcopy(records)
            mutated[side]["endpoints"]["r0"][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, reason):
                quantized(deepcopy(inputs), mutated)
        mutated = deepcopy(records)
        mutated[1]["physical_reference_sha256"] = "e"*64
        with self.assertRaisesRegex(ValueError, "reference domain"):
            quantized(deepcopy(inputs), mutated)
        inputs[0]["rate_bridge"] = {}
        with self.assertRaisesRegex(ValueError, "not multiple"):
            quantized(inputs, records)

    def test_quantized_crosswalk_rejects_coherent_relabeling(self):
        def run(records, crosswalk):
            docs, _ = quant_fixture()
            args, eraw, qraw = quant_bytes(docs, records)
            if crosswalk is not None:
                docs[0]["quantization_bridge"]["endpoint_acquisitions"] = crosswalk
                args[:2] = pin(docs[0])
            return app.audit(*args, quantized_events_raw=eraw, quantizer_certificates_raw=qraw)

        _, records = quant_fixture()
        crosswalk = {row: e["acquisition_id"] for row, e in records[0]["endpoints"].items()}
        clean = run(records, crosswalk)
        self.assertEqual(clean["certified_class"], "A_FIRST")
        self.assertEqual(clean["quantization_bridge"]["frozen_endpoint_acquisitions"], crosswalk)

        swap = deepcopy(records)
        for receipt in swap:
            a, b = receipt["endpoints"]["r0"], receipt["endpoints"]["r2"]
            a["acquisition_id"], b["acquisition_id"] = b["acquisition_id"], a["acquisition_id"]
        self.assertEqual(run(swap, None)["certified_class"], "A_FIRST")
        with self.assertRaisesRegex(ValueError, "differs from frozen marker-row crosswalk"):
            run(swap, crosswalk)
        for bad in ({}, {"r0": "x", "r2": "x"}, {"r0": "x", "r3": "y"},
                    {"r0": "x", "r2": "invalid blank"}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                run(records, bad)

    def test_quantized_clock_and_reference_pins_detect_coherent_scope_substitution(self):
        def run(records, **plan_pins):
            docs, _ = quant_fixture()
            args, eraw, qraw = quant_bytes(docs, records)
            docs[0]["quantization_bridge"].update(plan_pins)
            args[:2] = pin(docs[0])
            return app.audit(*args, quantized_events_raw=eraw, quantizer_certificates_raw=qraw)

        _, records = quant_fixture()
        domains = {row: role["clock_domain"] for row, role in records[0]["endpoints"].items()}
        reference = {k: records[0][k] for k in ("physical_reference_sha256", "reference_unit")}
        acquisitions = {row: role["acquisition_id"] for row, role in records[0]["endpoints"].items()}
        pins = dict(endpoint_clock_domains=domains, reference_identity=reference,
                    endpoint_acquisitions=acquisitions)
        result = run(records, **pins)
        self.assertEqual(result["certified_class"], "A_FIRST")
        self.assertEqual(result["quantization_bridge"]["frozen_endpoint_clock_domains"], domains)
        self.assertEqual(result["quantization_bridge"]["frozen_reference_identity"], reference)

        # Rebuild both receipt byte pins, but retain the separate endpoint
        # acquisition crosswalk. A different transfer reverses the verdict.
        substitution = deepcopy(records)
        for receipt in substitution:
            receipt["endpoints"]["r2"]["clock_domain"] = "clock-other"
        substitution[1]["endpoints"]["r2"]["phase"] = "-10"
        self.assertEqual(run(substitution, endpoint_acquisitions=acquisitions)["certified_class"],
                         "B_FIRST")
        with self.assertRaisesRegex(ValueError, "clock domain differs from frozen marker-row"):
            run(substitution, **pins)

        # Domain labels may also be reused under a different reference identity.
        for field, other in (("physical_reference_sha256", "e"*64), ("reference_unit", "ms")):
            substitution = deepcopy(records)
            for receipt in substitution:
                receipt[field] = other
            substitution[1]["endpoints"]["r2"]["phase"] = "-10"
            with self.subTest(field=field):
                self.assertEqual(run(substitution, endpoint_clock_domains=domains)["certified_class"],
                                 "B_FIRST")
                with self.assertRaisesRegex(ValueError, "differs from frozen reference identity"):
                    run(substitution, **pins)

        # A physical domain may be shared across distinct epochs; an omitted
        # or extra row, bad identity or malformed reference is not a pin.
        common = dict.fromkeys(domains, "clock-x")
        shared = deepcopy(records)
        for receipt in shared:
            receipt["endpoints"]["r2"]["clock_domain"] = "clock-x"
        self.assertEqual(run(shared, endpoint_clock_domains=common)["certified_class"], "A_FIRST")
        for bad in (None, {}, {"r0": "a"}, {**domains, "extra": "x"}, {**domains, "r2": False}):
            with self.subTest(domain=bad), self.assertRaises(ValueError):
                run(records, endpoint_clock_domains=bad)
        for bad in (None, {}, {**reference, "reference_unit": "not a unit"},
                    {**reference, "physical_reference_sha256": "not-a-digest"}):
            with self.subTest(reference=bad), self.assertRaises(ValueError):
                run(records, reference_identity=bad)

    def test_quantized_exact_frozen_floor_replay(self):
        raw = raw_bad = edge = edge_bad = closed = open_calls = open_bad = 0
        for qa, qb, pa, pb, ta, tb in product((2, 4), (2, 4), (0, 1), (0, 1), range(16), range(16)):
            ka, kb = (ta-pa)//qa, (tb-pb)//qb
            a, b = pa+ka*qa, pb+kb*qb
            truth = (tb>ta)-(tb<ta)
            r, e = (kb>ka)-(kb<ka), (b>a)-(b<a)
            raw += bool(r)
            raw_bad += bool(r and r != truth)
            edge += bool(e)
            edge_bad += bool(e and e != truth)
            closed += b>a+qa or b+qb<a
            out = quantized(*quant_fixture(codes=(ka, kb), widths=(qa, qb), phases=(pa, pb)))
            inferred = {"A_FIRST": 1, "B_FIRST": -1, None: 0}[out["certified_class"]]
            open_calls += bool(inferred)
            open_bad += bool(inferred and inferred != truth)
        self.assertEqual((raw, raw_bad, edge, edge_bad, closed, open_calls, open_bad),
                         (3482, 452, 3788, 242, 2472, 2976, 0))

    def test_nearest_even_touching_closed_and_open_boundaries(self):
        nearest = (app._NEAREST_EVEN,) * 2
        even_settings = dict(codes=(2, 2), widths=(2, 4), phases=(1, 0), semantics=nearest)
        out = quantized(*quant_fixture(**even_settings))
        q = out["quantization_bridge"]
        self.assertEqual(q["physical_cells"], {
            "r0": {"bounds": ["4", "6"], "closed": [True, True]},
            "r2": {"bounds": ["6", "10"], "closed": [True, True]}})
        self.assertEqual(q["acquisition_b_minus_a"], {"bounds": ["0", "6"], "closed": [True, True]})
        self.assertIsNone(q["strict_edge"])
        self.assertIsNone(out["certified_class"])
        wrong = quantized(*quant_fixture(**even_settings, edges=[("r2", "r0")]))
        self.assertEqual((wrong["status"], wrong["reason"]),
                         ("HOLD", "CONTRADICTS_QUANTIZATION_ENCLOSURE"))
        agreed = quantized(*quant_fixture(**even_settings, edges=[("r0", "r2")]))
        self.assertEqual(agreed["certified_class"], "A_FIRST")
        reversed_settings = dict(codes=(2, 2), widths=(4, 2), phases=(0, 1), semantics=nearest)
        wrong = quantized(*quant_fixture(**reversed_settings, edges=[("r0", "r2")]))
        self.assertEqual(wrong["reason"], "CONTRADICTS_QUANTIZATION_ENCLOSURE")

        odd_settings = dict(codes=(1, 1), widths=(2, 4), phases=(0, 1), semantics=nearest)
        out = quantized(*quant_fixture(**odd_settings))
        self.assertEqual(out["certified_class"], "A_FIRST")
        self.assertEqual(out["quantization_bridge"]["acquisition_b_minus_a"],
                         {"bounds": ["0", "6"], "closed": [False, False]})
        wrong = quantized(*quant_fixture(**odd_settings, edges=[("r2", "r0")]))
        self.assertEqual(wrong["reason"], "CYCLIC_PRECEDENCE")

    def test_mixed_models_negative_codes_and_singleton_calibration_scope(self):
        floor, nearest = app._FLOOR, app._NEAREST_EVEN
        for types, phases, expected_cells, expected_difference, label in (
            ((nearest, floor), (0, 1), ((True, True), (True, False)),
             {"bounds": ["0", "4"], "closed": [True, False]}, None),
            ((floor, nearest), (1, 0), ((True, False), (True, True)),
             {"bounds": ["-4", "0"], "closed": [False, True]}, None),
            ((floor, nearest), (-1, 0), ((True, False), (True, True)),
             {"bounds": ["-2", "2"], "closed": [False, True]}, None),
        ):
            inputs, records = quant_fixture(codes=(-2, -2), widths=(2, 2), phases=phases, semantics=types)
            for item in records[1]["endpoints"].values():
                item.update(first_code="-2", last_code="-2")
            out = quantized(inputs, records)
            bridge = out["quantization_bridge"]
            self.assertEqual(bridge["acquisition_b_minus_a"], expected_difference)
            self.assertEqual(tuple(tuple(bridge["physical_cells"][row]["closed"]) for row in ("r0", "r2")),
                             expected_cells)
            self.assertEqual(out["certified_class"], label)
        out = quantized(*quant_fixture(codes=(-1, -2), widths=(2, 2), phases=(0, 4),
                                       semantics=(floor, nearest)))
        self.assertEqual(out["quantization_bridge"]["acquisition_b_minus_a"],
                         {"bounds": ["-1", "3"], "closed": [False, True]})
        self.assertIsNone(out["certified_class"])
        out = quantized(*quant_fixture(codes=(-1, -2), widths=(2, 2), phases=(0, 5),
                                       semantics=(floor, nearest)))
        self.assertEqual(out["quantization_bridge"]["acquisition_b_minus_a"],
                         {"bounds": ["0", "4"], "closed": [False, True]})
        self.assertEqual(out["certified_class"], "A_FIRST")

    def test_nearest_even_frozen_replay_and_naive_open_negative_control(self):
        def nearest(t, p, q):
            low, rem = divmod(t-p, q)
            return low + int(2*rem > q or (2*rem == q and low % 2 != 0))

        closed = all_open = all_open_wrong = typed = typed_wrong = guessed_floor = guessed_wrong = 0
        for qa, qb, pa, pb, ta, tb in product((2, 4), (2, 4), (0, 1), (0, 1), range(16), range(16)):
            ka, kb = nearest(ta, pa, qa), nearest(tb, pb, qb)
            a, b = pa+ka*qa, pb+kb*qb
            truth = (tb>ta)-(tb<ta)
            lower, upper = 2*(b-a)-qa-qb, 2*(b-a)+qa+qb
            closed += lower>0 or upper<0
            guessed_open = (lower>=0)-(upper<=0)
            all_open += bool(guessed_open)
            all_open_wrong += bool(guessed_open and guessed_open != truth)
            floor = (b>=a+qa)-(b+qb<=a)
            guessed_floor += bool(floor)
            guessed_wrong += bool(floor and floor != truth)
            out = quantized(*quant_fixture(codes=(ka, kb), widths=(qa, qb), phases=(pa, pb),
                                           semantics=(app._NEAREST_EVEN,) * 2))
            inferred = {"A_FIRST": 1, "B_FIRST": -1, None: 0}[out["certified_class"]]
            typed += bool(inferred)
            typed_wrong += bool(inferred and inferred != truth)
        self.assertEqual((closed, all_open, all_open_wrong, guessed_floor, guessed_wrong, typed, typed_wrong),
                         (2600, 3072, 8, 3016, 12, 2976, 0))

    def test_equal_time_no_order_and_declared_anchor(self):
        raw = fixture()
        self.assertEqual(audit(raw)["possible_classes"], ["A_FIRST", "B_FIRST"])
        for x, y, want in [("r0", "r1", "A_FIRST"), ("r1", "r0", "B_FIRST")]:
            out = audit(fixture(edges=[(x, y)]))
            self.assertEqual((out["status"], out["certified_class"]), ("PASS", want))
            self.assertEqual(out["possible_first_row_witness"], {want: x})
        out = audit(fixture(marks=(3, 3, 2, 1)))
        self.assertEqual(out["certified_class"], "SAME_ROW")

    def test_no_surrogate_order_from_serialization_and_transitive_unmarked_rows(self):
        raw = fixture(bins=(0, 0, 0, 1), marks=(1, 0, 2, 3),
                      edges=[("r2", "r1"), ("r1", "r0")])
        want = audit(raw)
        self.assertEqual(want["certified_class"], "B_FIRST")
        raw[0]["row_bins"] = dict(reversed(list(raw[0]["row_bins"].items())))
        raw[1]["marker_bits"] = dict(reversed(list(raw[1]["marker_bits"].items())))
        raw[2]["edges"].reverse()
        actual = audit(raw)
        for key in ("certified_class", "possible_classes", "possible_first_row_witness"):
            self.assertEqual(actual[key], want[key])

    def test_holds_on_unverified_association_or_later_contradiction(self):
        options = [
            (fixture(marks=(1, 0, 0, 0)), "MISSING_MARKER"),
            (fixture(edges=[("r2", "r3"), ("r3", "r2")]), "CYCLIC_PRECEDENCE"),
            (fixture(edges=[("r3", "r0")]), "CONTRADICTS_STRICT_BIN_ORDER"),
            (fixture(edges=[("r0", "new")]), "FROZEN_ROW_ROSTER_MISMATCH"),
            (fixture(edges=[("r0", "r0")]), "CYCLIC_PRECEDENCE"),
        ]
        base = fixture()
        missing = deepcopy(base)
        missing[1]["marker_bits"].pop("r3")
        options.append((missing, "FROZEN_ROW_ROSTER_MISMATCH"))
        stale = deepcopy(base)
        stale[2]["precedence_source_sha256"] = "c"*64
        options.append((stale, "FROZEN_CONTEXT_OR_SOURCE_MISMATCH"))
        for x, why in options:
            with self.subTest(why=why):
                result = audit(x)
                self.assertEqual((result["status"], result["reason"]), ("HOLD", why))
                self.assertNotIn("certified_class", result)

    def test_refuses_unpinned_and_malformed_inputs(self):
        raw = fixture()
        pins = [v for x in raw for v in pin(x)]
        pins[3] = "c"*64
        with self.assertRaisesRegex(ValueError, "pinned"):
            app.audit(*pins)
        pins[3] = pins[1]
        with self.assertRaisesRegex(ValueError, "independent"):
            app.audit(*pins)
        raw[0]["strictly_ordered_bins"] = 1
        with self.assertRaisesRegex(ValueError, "explicitly"):
            audit(raw)
        raw = fixture(marks=(True, 1, 2, 3))
        with self.assertRaisesRegex(ValueError, "invalid marker bits"):
            audit(raw)
        raw = fixture(edges=[("r0","r1")]*2)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            audit(raw)

    def test_exhaustive_cases_against_linear_extensions(self):
        universe = list(permutations(NAMES))
        edges = [(a, b) for i, a in enumerate(NAMES) for b in NAMES[i+1:]]
        configurations = 0
        for bins in ((0,0,0,0), (0,0,1,1)):
            row_bin = dict(zip(NAMES, bins))
            for flag in product((False, True), repeat=6):
                selected = [p for i,p in enumerate(edges) if flag[i]]
                legal = [order for order in universe if
                         [row_bin[k] for k in order] == sorted(bins) and
                         all(order.index(a) < order.index(b) for a,b in selected)]
                self.assertTrue(legal)
                for marks in product(range(4), repeat=4):
                    got = audit(fixture(bins, marks, selected))
                    if not any(m&1 for m in marks) or not any(m&2 for m in marks):
                        self.assertEqual(got["reason"], "MISSING_MARKER")
                    else:
                        want = {naive(dict(zip(NAMES, marks)), o) for o in legal}
                        self.assertEqual(set(got["possible_classes"]), want)
                        self.assertEqual(got["status"], "PASS" if len(want) == 1 else "HOLD")
                    configurations += 1
        self.assertEqual(configurations, 32_768)

    def test_epoch_reset_does_not_order_globally_and_anchor_orders_endpoints(self):
        raw = fixture(bins=(90, 100, 1, 2), marks=(1, 0, 2, 0))
        self.assertEqual(audit(raw)["certified_class"], "B_FIRST")
        raw[0]["row_epochs"] = dict(zip(NAMES, ("x", "x", "y", "y")))
        result = audit(raw)
        self.assertEqual(result["possible_classes"], ["A_FIRST", "B_FIRST"])
        self.assertNotIn("earliest_marked_bin", result)
        # The bridge r1→r2 orders both chains transitively.
        raw[0]["epoch_bridge_source_sha256"] = "c"*64
        raw[2].update(epoch_bridge_source_sha256="c"*64, bridge_edges=[["r1", "r2"]])
        self.assertEqual(audit(raw)["certified_class"], "A_FIRST")
        # A bridge between later endpoints does not order both early markers.
        raw[2]["bridge_edges"] = [["r1", "r3"]]
        self.assertEqual(audit(raw)["possible_classes"], ["A_FIRST", "B_FIRST"])
        raw[2]["bridge_edges"].append(["r3", "r0"])
        self.assertEqual(audit(raw)["reason"], "CYCLIC_PRECEDENCE")

    def test_epoch_roster_and_anchor_source_roles(self):
        raw = fixture()
        raw[0]["row_epochs"] = dict(zip(NAMES, ("x", "x", "y", "y")))
        raw[2]["edges"] = [["r0","r2"]]
        self.assertEqual(audit(raw)["reason"], "PRECEDENCE_EDGE_ROLE_MISMATCH")
        raw[2]["edges"] = []
        raw[0]["epoch_bridge_source_sha256"] = "c"*64
        with self.assertRaisesRegex(ValueError, "unexpected marker"):
            audit(raw)
        raw[2].update(epoch_bridge_source_sha256="d"*64, bridge_edges=[["r0", "r2"]])
        self.assertEqual(audit(raw)["reason"], "FROZEN_BRIDGE_SOURCE_MISMATCH")
        raw[2]["epoch_bridge_source_sha256"] = "c"*64
        raw[2]["bridge_edges"] = [["r0","r1"]]
        self.assertEqual(audit(raw)["reason"], "PRECEDENCE_EDGE_ROLE_MISMATCH")
        raw[2]["bridge_edges"] = [["r0","r2"]]
        raw[0]["row_epochs"].pop("r3")
        self.assertEqual(audit(raw)["reason"], "FROZEN_ROW_ROSTER_MISMATCH")

    def test_epoch_bridges_against_all_legal_permutations(self):
        universe = list(permutations(NAMES))
        # Each epoch declares an independent strict bin order. Include bridge
        # cycles, which may only emerge when composed with implicit bin edges.
        bridges = [("r0","r2"), ("r2","r0"), ("r1","r3"), ("r3","r1"),
                   ("r1","r2"), ("r3","r0")]
        checked = 0
        for flags in product((False, True), repeat=len(bridges)):
            selected = [p for p, on in zip(bridges, flags) if on]
            legal = [o for o in universe if all(o.index(a) < o.index(b)
                     for a, b in [("r0","r1"), ("r2","r3"), *selected])]
            for marks in product(range(4), repeat=4):
                raw = fixture(bins=(90, 100, 1, 2), marks=marks)
                raw[0].update(row_epochs=dict(zip(NAMES, ("x","x","y","y"))),
                              epoch_bridge_source_sha256="c"*64)
                raw[2].update(epoch_bridge_source_sha256="c"*64,
                              bridge_edges=[list(p) for p in selected])
                result = audit(raw)
                if not legal:
                    self.assertEqual(result["reason"], "CYCLIC_PRECEDENCE")
                elif not any(m&1 for m in marks) or not any(m&2 for m in marks):
                    self.assertEqual(result["reason"], "MISSING_MARKER")
                else:
                    want = {naive(dict(zip(NAMES, marks)), o) for o in legal}
                    self.assertEqual(set(result["possible_classes"]), want)
                    self.assertEqual(result["status"], "PASS" if len(want) == 1 else "HOLD")
                checked += 1
        self.assertEqual(checked, 16_384)

    def test_latency_bridge_exact_asymmetric_interval_and_reverse_sign(self):
        for ticks, delays, interval, label in (
                (("1/5", "9/10"), (("1/5", "2/5"), ("1/10", "3/5")), ["3/10", "1"], "A_FIRST"),
                (("9", "3"), (("0", "2"), ("1", "3")), ["-9", "-5"], "B_FIRST"),
                # Here receive order is B first but exact corrected order is A first.
                (("2", "1"), (("2", "2"), ("0", "0")), ["1", "1"], "A_FIRST")):
            with self.subTest(ticks=ticks):
                out = timed(*timing_fixture(ticks, delays))
                self.assertEqual(out["latency_bridge"]["acquisition_b_minus_a"], interval)
                self.assertEqual(out["certified_class"], label)

    def test_latency_bridge_zero_never_orders_or_merges_and_checks_conflicts(self):
        for d in (-2, 0, 2):
            out = timed(*timing_fixture(("10", str(10+d))))
            self.assertEqual(out["possible_classes"], ["A_FIRST", "B_FIRST"])
            self.assertIsNone(out["latency_bridge"]["strict_edge"])
        for ticks, delays, contrary, reason in (
                (("10", "8"), (("0", "2"), ("0", "2")), ("r0", "r2"), "CONTRADICTS_LATENCY_ENCLOSURE"),
                (("10", "12"), (("0", "2"), ("0", "2")), ("r2", "r0"), "CONTRADICTS_LATENCY_ENCLOSURE"),
                (("10", "10"), (("0", "0"), ("0", "0")), ("r0", "r2"), "CONTRADICTS_LATENCY_ENCLOSURE"),
                (("10", "13"), (("0", "2"), ("0", "2")), ("r2", "r0"), "CYCLIC_PRECEDENCE")):
            out = timed(*timing_fixture(ticks, delays, [contrary]))
            self.assertEqual((out["status"], out["reason"]), ("HOLD", reason))
        # Indirect r2→r3→r0 already implies the opposite of the weak certificate.
        out = timed(*timing_fixture(("10", "12"), edges=[("r3", "r0")]))
        self.assertEqual(out["reason"], "CONTRADICTS_LATENCY_ENCLOSURE")
        out = timed(*timing_fixture(("10", "13"), edges=[("r0", "r2")]))
        self.assertEqual(out["certified_class"], "A_FIRST")

    def test_boundary_conflict_reports_real_replayable_hops(self):
        inputs, records = timing_fixture(("10", "12"), edges=[("r3", "r1")])
        # r2 -> one of two tied rows -> r3 -> r1 -> r0.
        for rows in (("extra-a", "extra-b"), ("extra-b", "extra-a")):
            docs = deepcopy(inputs)
            docs[0]["row_bins"]["r3"] = 2
            docs[0]["row_bins"]["r0"] = 1
            for row in rows:
                docs[0]["row_bins"][row] = 1
                docs[0]["row_epochs"][row] = "y"
                docs[1]["marker_bits"][row] = 0
            docs[2]["edges"] = [["r1", "r0"]]
            out = timed(docs, records)
            self.assertEqual(out["reason"], "CONTRADICTS_LATENCY_ENCLOSURE")
            self.assertEqual(out["conflicting_strict_path"], [
                {"before": "r2", "after": "extra-a", "basis": "STRICT_WITHIN_EPOCH_BIN_ORDER"},
                {"before": "extra-a", "after": "r3", "basis": "STRICT_WITHIN_EPOCH_BIN_ORDER"},
                {"before": "r3", "after": "r1", "basis": "DECLARED_EPOCH_BRIDGE"},
                {"before": "r1", "after": "r0", "basis": "DECLARED_WITHIN_BIN_EDGE"},
            ])

    def test_frozen_route_rejects_coherently_relabelled_latency_pair(self):
        inputs, receipt = timing_fixture(("2", "1"), (("2", "2"), ("0", "0")))
        pins = {row: e["route_id"] for row, e in receipt[0]["endpoints"].items()}
        for item in receipt:
            item["endpoints"]["r2"]["route_id"] = "foreign-route"
        self.assertEqual(timed(deepcopy(inputs), receipt)["certified_class"], "A_FIRST")

        def run(routes, receipt):
            docs = deepcopy(inputs)
            args, host, latency = timed_bytes(docs, receipt)
            docs[0]["latency_bridge"]["endpoint_routes"] = routes
            args[:2] = pin(docs[0])
            return app.audit(*args, host_receipts_raw=host, latency_bounds_raw=latency)

        with self.assertRaisesRegex(ValueError, "differs from frozen marker-row route"):
            run(pins, receipt)
        for item in receipt:
            item["endpoints"]["r2"]["route_id"] = pins["r2"]
        self.assertEqual(run(pins, receipt)["latency_bridge"]["frozen_endpoint_routes"], pins)
        for bad in (None, {}, {"r0":"x","r2":" "}, {"r0":"x","r3":"y"}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                run(bad, receipt)
        # Two properly pinned acquisitions may use the same route.
        for item in receipt:
            item["endpoints"]["r2"]["route_id"] = pins["r0"]
        shared = dict.fromkeys(pins, pins["r0"])
        self.assertEqual(run(shared, receipt)["certified_class"], "A_FIRST")

    def test_frozen_continuous_host_clock_blocks_reset_reversal(self):
        # When B is recorded after a reset, its small local tick does not
        # imply that B preceded A. Both records still use the same host name,
        # unit and acquisition/route IDs. Legacy real-tick subtraction would
        # instead declare the opposite order.
        identity = dict(host_clock="host-1", tick_unit="ns", host_clock_epoch="boot-1")
        delays = (("0", "0"), ("0", "0"))

        def run(docs, records, clock_identity):
            args, host, latency = timed_bytes(docs, records)
            scope = docs[0]["latency_bridge"]
            scope["host_clock_identity"] = clock_identity
            for field, key in (("endpoint_acquisitions", "acquisition_id"),
                               ("endpoint_routes", "route_id")):
                scope[field] = {row: event[key] for row, event
                                in records[0]["endpoints"].items()}
            args[:2] = pin(docs[0])
            return app.audit(*args, host_receipts_raw=host, latency_bounds_raw=latency)

        for offset in (0, 7, 1000):
            d, r = timing_fixture((str(99+offset), str(101+offset)), delays)
            for receipt in r:
                for endpoint in receipt["endpoints"].values():
                    endpoint["host_clock_epoch"] = "boot-1"
            out = run(d, r, identity)
            self.assertEqual(out["certified_class"], "A_FIRST")
            self.assertEqual(out["latency_bridge"]["acquisition_b_minus_a"], ["2", "2"])
            self.assertEqual(out["latency_bridge"]["frozen_host_clock_identity"], identity)

        d, r = timing_fixture(("99", "1"), delays)
        self.assertEqual(timed(deepcopy(d), r)["certified_class"], "B_FIRST")
        for receipt in r:
            receipt["endpoints"]["r0"]["host_clock_epoch"] = "boot-1"
            receipt["endpoints"]["r2"]["host_clock_epoch"] = "boot-2"
        with self.assertRaisesRegex(ValueError, "frozen continuous host clock epoch"):
            run(d, r, identity)
        for receipt in r:
            receipt["endpoints"]["r0"]["host_clock_epoch"] = "boot-2"
        with self.assertRaisesRegex(ValueError, "frozen continuous host clock epoch"):
            run(d, r, identity)
        for receipt in r:
            for endpoint in receipt["endpoints"].values():
                endpoint["host_clock_epoch"] = "boot-1"
        for field, changed in (("host_clock", "another-host"), ("tick_unit", "ms")):
            other = deepcopy(r)
            for receipt in other:
                receipt[field] = changed
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "frozen clock identity"):
                run(d, other, identity)
        del r[1]["endpoints"]["r2"]["host_clock_epoch"]
        with self.assertRaises(ValueError):
            run(d, r, identity)
        for invalid in (None, {}, dict(identity, host_clock_epoch=" ")):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                run(d, r, invalid)

    def test_latency_bridge_rejects_wrong_identity_domain_or_missing_bytes(self):
        a, r = timing_fixture()
        args, host, latency = timed_bytes(a, r)
        with self.assertRaisesRegex(ValueError, "both frozen"):
            app.audit(*args, host_receipts_raw=host)
        with self.assertRaisesRegex(ValueError, "externally pinned"):
            app.audit(*args, host_receipts_raw=host+b" ", latency_bounds_raw=latency)
        for attr, value in (("host_clock", "other"), ("tick_unit", "ms"), ("context_sha256", "d"*64)):
            a, r = timing_fixture()
            r[1][attr] = value
            self.assertEqual(timed(a, r)["reason"], "FROZEN_TIMING_DOMAIN_MISMATCH")
        for attr, value, what in (
                ("event_semantics", "OUTPUT_START", "acquisition start"),
                ("acquisition_id", "other", "acquisition/route"),
                ("route_id", "other", "acquisition/route"),
                ("min_delay", "-1", "nonnegative"),
                ("max_delay", "1e80", "exact timing numeral"),
                ("max_delay", 2.0, "exact timing numeral")):
            a, r = timing_fixture()
            r[1]["endpoints"]["r0"][attr] = value
            with self.assertRaisesRegex(ValueError, what):
                timed(a, r)
        a, r = timing_fixture()
        a[0]["row_epochs"]["r2"] = "x"
        self.assertEqual(timed(a, r)["reason"], "PRECEDENCE_EDGE_ROLE_MISMATCH")

    def test_latency_certificate_exhaustive_host_offset_and_delivery_delays(self):
        inferred = naive_wrong = naive_calls = 0
        for a, b, offset, ea, eb in product(range(5), range(5), range(3), range(3), range(3)):
            u, v = a+offset+ea, b+offset+eb
            out = timed(*timing_fixture((str(u), str(v))))
            lo, hi = map(app.Fraction, out["latency_bridge"]["acquisition_b_minus_a"])
            self.assertTrue(lo <= b-a <= hi)
            if out["certified_class"] is not None:
                inferred += 1
                self.assertEqual(out["certified_class"], "A_FIRST" if b > a else "B_FIRST")
                self.assertNotEqual(a, b)
            if u != v:
                naive_calls += 1
                naive_wrong += (v > u)-(v < u) != (b > a)-(b < a)
        self.assertEqual((inferred, naive_calls, naive_wrong), (198, 564, 114))

    def test_latency_certificate_cli(self):
        with TemporaryDirectory() as tmp:
            a, r = timing_fixture(("0", "3"))
            args, host, latency = timed_bytes(a, r)
            root = Path(tmp)
            base = [sys.executable, str(TOOL)]
            opts = []
            for i, name in enumerate(("plan", "markers", "precedence")):
                path = root/name
                path.write_bytes(args[i*2])
                base.append(str(path))
                opts += ["--"+name+"-sha256", args[i*2+1]]
            for name, raw in (("host-receipts", host), ("latency-bounds", latency)):
                (root/name).write_bytes(raw)
                opts += ["--"+name, str(root/name)]
            proc = subprocess.run(base+opts, capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(json.loads(proc.stdout)["certified_class"], "A_FIRST")

    def test_latency_and_rate_crosswalk_bind_independent_acquisition_identity(self):
        for bridge, fixture, encode, args_names in (
                ("latency_bridge", timing_fixture, timed_bytes, ("host_receipts_raw", "latency_bounds_raw")),
                ("rate_bridge", rate_fixture, rate_bytes, ("acquisition_anchor_raw", "effective_rates_raw"))):
            with self.subTest(bridge=bridge):
                docs, receipts = fixture()
                pins = {row: e["acquisition_id"] for row, e in receipts[0]["endpoints"].items()}

                def run(receipts, crosswalk):
                    plan = deepcopy(docs)
                    args, data1, data2 = encode(plan, receipts)
                    if crosswalk is not None:
                        plan[0][bridge]["endpoint_acquisitions"] = crosswalk
                        args[:2] = pin(plan[0])
                    return app.audit(*args, **dict(zip(args_names, (data1, data2))))

                original = run(receipts, None)
                fixed = run(receipts, pins)
                self.assertEqual(fixed[bridge]["acquisition_b_minus_a"],
                                 original[bridge]["acquisition_b_minus_a"])
                self.assertEqual(fixed[bridge]["frozen_endpoint_acquisitions"], pins)
                shifted = deepcopy(receipts)
                for receipt in shifted:
                    for row, e in receipt["endpoints"].items():
                        e["acquisition_id"] = "wrong-" + row
                self.assertEqual(run(shifted, None)[bridge]["acquisition_b_minus_a"],
                                 original[bridge]["acquisition_b_minus_a"])
                with self.assertRaisesRegex(ValueError, "differs from frozen marker-row crosswalk"):
                    run(shifted, pins)
                for bad in ({}, {"r0": "x", "r2": "x"}, {"r0": "", "r2": "id"}):
                    with self.assertRaisesRegex(ValueError, "distinct acquisition|invalid timing identity"):
                        run(receipts, bad)

    def test_rate_bridge_exact_range_refuses_skew_reversal(self):
        out = rated(*rate_fixture())
        self.assertEqual(out["rate_bridge"]["acquisition_b_minus_a"], ["-119/99", "1"])
        self.assertEqual(out["possible_classes"], ["A_FIRST", "B_FIRST"])
        for bounds, interval, label in (
                ((("11", "11"), ("9", "9")), ["1", "1"], "A_FIRST"),
                ((("10", "10"), ("10", "10")), ["-1/10", "-1/10"], "B_FIRST"),
                ((("20/3", "11"), ("7", "9")), ["-9/4", "19/7"], None)):
            out = rated(*rate_fixture(rate_ranges=bounds))
            self.assertEqual(out["rate_bridge"]["acquisition_b_minus_a"], interval)
            self.assertEqual(out["certified_class"], label)

    def test_rate_bridge_zero_touch_no_equality_and_conflicting_order_held(self):
        for elapsed, edge in (((9, 11), ("r2", "r0")), ((11, 9), ("r0", "r2")),
                              ((0, 0), ("r0", "r2"))):
            out = rated(*rate_fixture(elapsed))
            self.assertEqual(out["possible_classes"], ["A_FIRST", "B_FIRST"])
            self.assertIsNone(out["rate_bridge"]["strict_edge"])
            out = rated(*rate_fixture(elapsed, edges=[edge]))
            self.assertEqual(out["reason"], "CONTRADICTS_RATE_ENCLOSURE")
        out = rated(*rate_fixture((9, 12), edges=[("r3", "r0")]))
        self.assertEqual(out["reason"], "CYCLIC_PRECEDENCE")

    def test_rate_bridge_rejects_missing_or_inconsistent_scope_and_support(self):
        inputs, records = rate_fixture()
        args, anchor, bounds = rate_bytes(inputs, records)
        with self.assertRaisesRegex(ValueError, "both frozen"):
            app.audit(*args, acquisition_anchor_raw=anchor)
        with self.assertRaisesRegex(ValueError, "externally pinned"):
            app.audit(*args, acquisition_anchor_raw=anchor+b" ", effective_rates_raw=bounds)
        for attr, value in (("anchor_id", "other"), ("reference_unit", "day"),
                            ("context_sha256", "d"*64)):
            inputs, records = rate_fixture()
            records[1][attr] = value
            self.assertEqual(rated(inputs, records)["reason"], "FROZEN_RATE_DOMAIN_MISMATCH")
        for side, key, bad, why in (
                (0, "acquisition_tick", "99", "forward rate support"),
                (1, "max_elapsed_ticks", "54", "forward rate support"),
                (1, "min_rate", "0", "positive effective-rate"),
                (1, "max_rate", "8", "positive effective-rate"),
                (1, "max_rate", 12.0, "exact timing numeral"),
                (1, "acquisition_id", "acq-r2", "identities differ"),
                (1, "clock_epoch", "y", "identities differ"),
                (1, "tick_unit", "seconds", "identities differ"),
                (0, "event_semantics", "HOST_RECEIPT", "acquisition start")):
            inputs, records = rate_fixture()
            records[side]["endpoints"]["r0"][key] = bad
            with self.assertRaisesRegex(ValueError, why):
                rated(inputs, records)
        inputs, records = rate_fixture()
        for rec in records:
            rec["endpoints"]["r0"]["clock_epoch"] = "y"
        with self.assertRaisesRegex(ValueError, "frozen row epoch"):
            rated(inputs, records)
        inputs, records = rate_fixture()
        records[0]["anchor_relation"] = "NAMED_BUT_NOT_SIMULTANEOUS"
        with self.assertRaisesRegex(ValueError, "exact simultaneous"):
            rated(inputs, records)
        inputs, records = rate_fixture()
        inputs[0]["latency_bridge"] = {}
        with self.assertRaisesRegex(ValueError, "not both"):
            rated(inputs, records)

    def test_rate_certificate_exhaustive_independent_clock_rates(self):
        inferred = naive_wrong = naive_calls = 0
        for a, b, ra, rb in product(range(21), range(21), (9, 10, 11), (9, 10, 11)):
            u, v = a*ra, b*rb
            out = rated(*rate_fixture((u, v)))
            lo, hi = map(app.Fraction, out["rate_bridge"]["acquisition_b_minus_a"])
            self.assertTrue(lo <= b-a <= hi)
            if out["certified_class"] is not None:
                inferred += 1
                self.assertEqual(out["certified_class"], "A_FIRST" if b > a else "B_FIRST")
                self.assertNotEqual(a, b)
            if u != v:
                naive_calls += 1
                naive_wrong += (v > u)-(v < u) != (b > a)-(b < a)
        self.assertEqual((inferred, naive_calls, naive_wrong), (3266, 3892, 214))

    def test_shared_span_exact_vertices_and_witnesses(self):
        from fractions import Fraction as F
        old = new = narrow = worlds = 0
        for T in (2, 3):
            for ta,tb,ra,sa,rb,sb in product(range(T+1), range(T+1), (1,2),(1,2),(1,2),(1,2)):
                pairs = [(ta*ra,(T-ta)*sa), (tb*rb,(T-tb)*sb)]
                segs = [(*map(F,p),F(1),F(2)) for p in pairs]
                lo,hi,independent,detail = app._shared_bracket(segs,(F(2),F(3)))
                # Independently enumerate half-grid vertices from original
                # two-segment inequalities (integer ticks, rates 1/2).
                legal = set()
                for t in range(4,7):
                    roles = [[q for q in range(t+1) if q<=2*x<=2*q and
                              t-q<=2*y<=2*(t-q)] for x,y in pairs]
                    legal.update((F(b-a,2),F(t,2),F(a,2),F(b,2))
                                 for a,b in product(*roles))
                self.assertEqual((lo,hi),(min(legal)[0],max(legal)[0]))
                for label, value in (("lower",lo),("upper",hi)):
                    w = detail["difference_extrema_witness"][label]
                    self.assertIn((value, *(F(w[k]) for k in (
                        "reference_span","a_from_opening","b_from_opening"))), legal)
                (al,ah),(bl,bh) = independent
                base = bl-ah,bh-al
                old += base[0]>0 or base[1]<0
                new += lo>0 or hi<0
                narrow += (lo,hi) != base
                worlds += 1
                self.assertTrue(lo <= tb-ta <= hi)
        self.assertEqual((worlds,old,new,narrow),(400,248,272,66))

    def test_shared_span_join_and_certificate(self):
        def records(edges=()):
            inputs, _ = timing_fixture(edges=edges)
            _, rec = bracket_fixture((1,2),(4,3))
            opening, rates, closing = rec
            del closing["reference_span"]
            opening["physical_event_sha256"] = "1"*64
            closing["physical_event_sha256"] = "2"*64
            for role in rates["endpoints"].values():
                role.update(min_rate="1",max_rate="2")
            shared = dict(context_sha256=SCOPE, reference_unit="s",
                opening_anchor_id=opening["anchor_id"], closing_anchor_id=closing["anchor_id"],
                opening_physical_event_sha256="1"*64, closing_physical_event_sha256="2"*64,
                reference_span_bounds=["2","3"])
            return inputs, rec, shared

        def evaluate(inputs, rec, shared, override=None):
            _, opening, rates, closing = bracket_bytes(inputs,rec)
            raw, digest = pin(shared)
            inputs[0]["rate_bridge"]["shared_span_sha256"]=digest
            return app.audit(*(v for document in inputs for v in pin(document)),
                acquisition_anchor_raw=opening, effective_rates_raw=rates,
                closing_anchor_raw=closing, shared_span_raw=raw if override is None else override)

        out=evaluate(*records())
        self.assertEqual(out["certified_class"],"A_FIRST")
        self.assertEqual(out["rate_bridge"]["acquisition_b_minus_a"],["1/2","3/2"])
        self.assertEqual(out["rate_bridge"]["feasible_reference_span"],["2","3"])
        self.assertEqual(evaluate(*records(edges=[("r2","r0")]))["reason"],"CYCLIC_PRECEDENCE")
        with self.assertRaisesRegex(ValueError,"externally pinned"):
            evaluate(*records(),override=b"{}")
        for key, value, message in (
            ("opening_physical_event_sha256","2"*64,"pinned physical anchor"),
            ("closing_anchor_id","cal-anchor","pinned physical anchor"),
            ("reference_unit","ms","pinned physical anchor"),
            ("reference_span_bounds",["4","5"],"inconsistent"),
            ("reference_span_bounds",["0","3"],"positive ordered"),
        ):
            inputs, rec, shared = records()
            shared[key]=value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError,message):
                evaluate(inputs,rec,shared)

    def test_closing_anchor_rejects_linear_interpolation_reversal(self):
        out = bracketed(*bracket_fixture())
        br = out["rate_bridge"]
        self.assertEqual(br["acquisition_from_opening"],
                         {"r0": ["5", "67/11"], "r2": ["54/11", "6"]})
        self.assertEqual(br["acquisition_b_minus_a"], ["-13/11", "1"])
        self.assertIsNone(br["strict_edge"])
        self.assertEqual(out["possible_classes"], ["A_FIRST", "B_FIRST"])
        out = bracketed(*bracket_fixture((0, 120)))
        self.assertEqual(out["certified_class"], "A_FIRST")
        self.assertEqual(out["rate_bridge"]["acquisition_b_minus_a"], ["12", "12"])
        out = bracketed(*bracket_fixture((120, 120)))
        self.assertIsNone(out["certified_class"])
        self.assertEqual(out["rate_bridge"]["acquisition_b_minus_a"], ["0", "0"])

    def test_bracketed_certificates_exhaustively_cover_piecewise_rate_worlds(self):
        old = new = affine = wrong = 0
        for ta, tb, ra, rb in product(range(13), range(13), (9, 10, 11), (9, 10, 11)):
            def tick(t, r):
                return min(t, 6)*r+max(0, t-6)*(20-r)

            xa, xb = tick(ta, ra), tick(tb, rb)
            legacy = rated(*rate_fixture((xa, xb)))
            out = bracketed(*bracket_fixture((xa, xb)))
            lo, hi = map(app.Fraction, out["rate_bridge"]["acquisition_b_minus_a"])
            a, b = ta, tb
            self.assertTrue(lo <= b-a <= hi)
            old += legacy["certified_class"] is not None
            if out["certified_class"] is not None:
                new += 1
                self.assertNotEqual(a, b)
                self.assertEqual(out["certified_class"], "A_FIRST" if b>a else "B_FIRST")
            if xa != xb:
                affine += 1
                wrong += (xb>xa)-(xb<xa) != (b>a)-(b<a)
        self.assertEqual((affine, wrong, old, new), (1470, 70, 1246, 1354))

    def test_closing_anchor_rejects_wrong_pin_scope_chronology_and_average_only(self):
        args, opening, rates, closing = bracket_bytes(*bracket_fixture())
        with self.assertRaisesRegex(ValueError, "matching frozen pin"):
            app.audit(*args, acquisition_anchor_raw=opening, effective_rates_raw=rates)
        with self.assertRaisesRegex(ValueError, "externally pinned"):
            app.audit(*args, acquisition_anchor_raw=opening, effective_rates_raw=rates,
                      closing_anchor_raw=closing+b" ")
        for side, field, value, reason in [
                (1, "rate_support", "FULL_SPAN_AVERAGE", "all subsegments"),
                (1, "closing_anchor_id", "wrong", "context, unit or identity"),
                (2, "context_sha256", "0"*64, "context, unit or identity"),
                (2, "reference_unit", "ms", "context, unit or identity"),
                (2, "anchor_id", "cal-anchor", "context, unit or identity"),
                (2, "opening_anchor_id", "wrong", "context, unit or identity"),
                (2, "anchor_relation", "NOT_SIMULTANEOUS", "exact simultaneous"),
                (2, "reference_span", "0", "must be positive"),
                (2, "reference_span", "30", "inconsistent"),
        ]:
            inputs, records = bracket_fixture()
            records[side][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, reason):
                bracketed(inputs, records)
        for field, value, reason in [
                ("anchor_tick", "99", "supported local bracket"),
                ("anchor_tick", "151", "supported local bracket"),
                ("anchor_tick", "321", "supported local bracket"),
                ("clock_epoch", "y", "identities differ"),
                ("acquisition_id", "acq-r2", "identities differ"),
                ("tick_unit", "tick-y", "identities differ"),
        ]:
            inputs, records = bracket_fixture()
            records[2]["endpoints"]["r0"][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, reason):
                bracketed(inputs, records)

    def test_rate_bridge_cli(self):
        for bracketed in (False, True):
            with TemporaryDirectory() as tmp:
                if bracketed:
                    args, anchor, bounds, closing = bracket_bytes(*bracket_fixture((0, 2)))
                else:
                    args, anchor, bounds = rate_bytes(*rate_fixture((0, 2)))
                receipts = [("acquisition-anchor", anchor), ("effective-rates", bounds)]
                if bracketed:
                    receipts.append(("closing-anchor", closing))
                root = Path(tmp)
                base = [sys.executable, str(TOOL)]
                opts = []
                for i, name in enumerate(("plan", "markers", "precedence")):
                    path = root/name
                    path.write_bytes(args[i*2])
                    base.append(str(path))
                    opts += ["--"+name+"-sha256", args[i*2+1]]
                for name, raw in receipts:
                    (root/name).write_bytes(raw)
                    opts += ["--"+name, str(root/name)]
                if bracketed:
                    missing = subprocess.run(base+opts[:-2], capture_output=True, text=True, check=False)
                    self.assertEqual(missing.returncode, 2)
                    self.assertIn("matching frozen pin", missing.stderr)
                proc = subprocess.run(base+opts, capture_output=True, text=True, check=False)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertEqual(json.loads(proc.stdout)["certified_class"], "A_FIRST")

    def test_cli_distinct_pins_pass_hold_invalid(self):
        with TemporaryDirectory() as tmp:
            paths = [Path(tmp)/role for role in ("plan","markers","precedence")]
            for want, x in [(0, fixture(edges=[("r0", "r1")])), (1, fixture()), (2, fixture())]:
                cmd = [sys.executable, str(TOOL), *map(str, paths)]
                for role, path, obj in zip(("plan","markers","precedence"), paths, x):
                    raw, sha = pin(obj)
                    path.write_bytes(raw)
                    cmd.extend(["--"+role+"-sha256", sha if want != 2 else "d"*64])
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                self.assertEqual(proc.returncode, want, proc.stderr)
                if want != 2:
                    self.assertEqual(json.loads(proc.stdout)["status"], ["PASS","HOLD"][want])


if __name__ == "__main__":
    unittest.main()
