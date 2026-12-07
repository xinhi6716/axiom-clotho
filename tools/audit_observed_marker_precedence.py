#!/usr/bin/env python3
"""Classify the first observed A/B marks under independently pinned row order.

The plan assigns row identities to ordered bin ordinals. Strict order between
different bins is an external assumption, not inferred from exported times.
An optional row_epochs map makes bin ordinals local to each epoch. No order
between different epochs is implied; cross-epoch edges may only come from
bridge_edges under an independently pinned receipt and matching frozen bridge
source, or from an optional latency certificate joining two independently
pinned receipts, or a separately declared simultaneous acquisition anchor
and independently bounded local effective rates. The latency certificate holds host-receipt ticks and nonnegative
per-route delays to the same acquisition-start event in the same tick unit.
Any common additive host clock origin cancels. The entire exact difference
interval must exclude zero to order the pair; a tie never implies SAME_ROW.
A bridge orders its endpoints and consequences, not a whole epoch.
When first-marker prefixes are requested, the report also gives a marked
ancestor example for each present class excluded from first place. Virtual
bin barriers in that proof are bookkeeping, not acquisition rows. An
included zero boundary transfers strict relationships through its weak
orientation; an exact zero does so in both directions. Neither inserts a
strict endpoint edge or merges marker bits.
If a boundary touching zero contradicts a strict path, the HOLD report
identifies a reproducible path of real rows and the evidence for each hop.
A strictly ordering timing certificate can also close a cycle against an
existing strict return path. In that case a cycle witness isolates the
timing edge and a replayable return path, without attributing unrelated
cycles to the timing certificate.

Optional plan.latency_bridge freezes endpoint_order (exactly two row IDs),
host_receipts_sha256 and latency_bounds_sha256. Supply the corresponding JSON
bytes via --host-receipts and --latency-bounds. Each receipt carries the same
context_sha256, host_clock, tick_unit, and an endpoints object keyed by row
ID. Each endpoint declares event_semantics=ACQUISITION_START, acquisition_id
and route_id; the host file adds receipt_tick, the bounds file adds min_delay
and max_delay. Timing numerals are exact signed strings (integer, decimal,
or fraction), not JSON floats. Named clock identity presumes a common clock
scale with no unmodeled offset or rate drift over this particular pair.
The bounds must already cover all non-common delays; the CLI checks their
declared join and arithmetic, not how they were calibrated. An optional
endpoint_routes map pins each row to a separately known route on the same
plan. Matching receipt route tags alone cannot detect a joint relabeling.
Optionally pin host_clock_identity, containing host_clock, tick_unit and
host_clock_epoch, from evidence that the host counter stayed in one
continuous epoch. In this mode each endpoint of both receipts must also
declare host_clock_epoch and match the frozen epoch. Equal clock names
without an epoch pin cannot rule out resetting the counter between rows.

Optional plan.rate_bridge freezes endpoint_order, acquisition_anchor_sha256
and effective_rates_sha256. Use --acquisition-anchor and --effective-rates
for the independent receipts. Both identify the context, anchor_id,
reference_unit and exact two endpoint rows. The acquisition receipt declares
anchor_relation=EXACT_SIMULTANEOUS_ACQUISITION_ANCHOR and provides local
anchor_tick and acquisition_tick. Both receipts bind acquisition-start
semantics, identity, clock epoch and local tick unit for each row. The
effective-rates receipt adds positive min_rate/max_rate (local ticks per
reference unit) and max_elapsed_ticks. These are independently justified
hard bounds on the effective average rate across each particular comparison
span; bounds are combined without assuming shared rate error. An exact
common physical anchor and unambiguous local ticks are declared, not inferred.
Clock reset, quantization and transport ambiguity must already be ruled out.
An optional plan.rate_bridge.closing_anchor_sha256 adds a third independent
receipt (--closing-anchor): same context and reference unit, a distinct
anchor_id, opening_anchor_id, exact positive reference_span, exact
simultaneous anchor_relation, and the same endpoint roles with closing
anchor_tick. In this mode the rates receipt must name closing_anchor_id
and declare rate_support=HARD_ALL_SUBSEGMENTS_IN_BRACKET. A bound only on
the full span average is not enough. Each event is constrained from both
anchors; an empty exact intersection invalidates the certificate. The
tool does not establish that the clock stayed uninterrupted or that the
declared hard bounds were calibrated. Plans may additionally freeze rate_clock_basis: opening_anchor_id,
reference_unit, and endpoint_tick_units keyed by the two marker rows,
plus closing_anchor_id exactly when bracketed. This checks independently
declared names and units, not the physical simultaneity of either anchor.
Shared-span plans may independently pin shared_physical_anchor_pair as
opening_physical_event_sha256 and closing_physical_event_sha256. This fixes
which physical events may define the span, not their physical simultaneity.
Rate and latency alternatives cannot be combined in one plan.

The observation lists marker bits by row identity; the separate precedence
receipt supplies declared before/after edges. This checks bytes and declared
scope, not physical clock alignment, sample completeness, edge authenticity,
or time of a physical transition. SAME_ROW is not physical simultaneity.

With both anchors, optional plan.rate_bridge.shared_span_sha256 and a
separately pinned --shared-span receipt replace the exact reference span
with closed positive bounds. Opening and closing receipts each declare their
distinct physical_event_sha256, joined to the span receipt in fixed order
and context. Exact tight difference and witnesses use the same unknown T for
both clocks. The digests bind declarations, not physical clock calibration.
Optional plan.quantization_bridge freezes an ordered cross-epoch row pair
and two separately pinned receipts for acquisition-start codes and exact
typed transfer certificates on one declared physical reference. Each
certificate is scoped to named epoch, domain, acquisition and code range;
it must describe exact floor or nearest with ties to even, not nominal
resolution or presentation rounding. Floor cells are left-closed and
right-open; nearest-even cells are closed for even codes and open for
odd codes. A difference endpoint is included only if both contributing
endpoints are included. Exclusive zero can prove strict order without a
positive minimum lag; inclusive zero cannot. A plan may separately pin the
reference digest and unit together via reference_identity, and each row's
clock_domain via endpoint_clock_domains. Mutual agreement of the two
receipts alone cannot detect a jointly substituted reference or clock domain.
A clock domain may serve two epochs. These optional pins bind declarations
from the frozen plan, not the validity of a transfer calibration.
Optionally freeze endpoint_acquisitions in any timing bridge from an
independent marker-row crosswalk, assigning an acquisition ID to each of
the two rows. Matching receipt IDs alone cannot detect a joint relabeling.
An optional boolean report_first_marker_prefixes in the frozen plan emits,
for each possible class, a replayable order prefix of original observed rows.
The prefix contains the selected first-marker row and every predecessor
required by the declared order, without asserting actual acquisition order.
This verifies conditional evidence and does not attest instrument behavior.
"""

import argparse
from collections import deque
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import sys

if __package__:
    from .audit_paired_current_dwell import unique_fields
else:
    from audit_paired_current_dwell import unique_fields


MAX_BYTES = 4_000_000
MAX_ROWS = 20_000
MAX_EDGES = 80_000
SHA = re.compile(r"[a-f0-9]{64}\Z")
ROW_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}\Z")
RATIONAL = re.compile(r"-?[0-9]{1,36}(?:\.[0-9]{1,36}|/[1-9][0-9]{0,35})?\Z")
LABEL = {1: "A_FIRST", 2: "B_FIRST", 3: "SAME_ROW"}


def _schema(value, fields):
    if type(value) is not dict or value.keys() != set(fields.split()):
        raise ValueError("unexpected marker plan or receipt fields")


def _digest(value):
    if type(value) is not str or SHA.fullmatch(value) is None:
        raise ValueError("expected lowercase SHA-256")
    return value


def _open(raw, digest):
    if type(raw) is not bytes or not 0 < len(raw) <= MAX_BYTES:
        raise ValueError("invalid bounded marker input")
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("marker input does not match externally pinned SHA-256")
    return json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields)


def _frozen_name(value):
    if type(value) is not str or not ROW_ID.fullmatch(value):
        raise ValueError("invalid timing identity")
    return value


def _tick(value):
    if type(value) is not str or not RATIONAL.fullmatch(value):
        raise ValueError("expected bounded exact timing numeral")
    return Fraction(value)


def _endpoint_acquisition_pins(timing, names):
    if "endpoint_acquisitions" not in timing:
        return None
    pins = timing["endpoint_acquisitions"]
    if (type(pins) is not dict or set(pins) != set(names)
            or len({_frozen_name(v) for v in pins.values()}) != 2):
        raise ValueError("frozen marker-row crosswalk needs two distinct acquisition identities")
    return pins


def _check_acquisition_pin(pins, row, actual):
    if pins is not None and actual != pins[row]:
        raise ValueError("acquisition identity differs from frozen marker-row crosswalk")


def _latency_interval(host, latency, names, acquisition_pins=None, route_pins=None,
                      clock_pin=None):
    for receipt in (host, latency):
        _schema(receipt, "context_sha256 host_clock tick_unit endpoints")
        for field in ("host_clock", "tick_unit"):
            _frozen_name(receipt[field])
            if clock_pin is not None and receipt[field] != clock_pin[field]:
                raise ValueError("latency host clock or unit differs from frozen clock identity")
        if type(receipt["endpoints"]) is not dict or set(receipt["endpoints"]) != set(names):
            raise ValueError("timing endpoint roster must match the frozen ordered pair")
    elapsed = []
    for row in names:
        seen, bound = host["endpoints"][row], latency["endpoints"][row]
        scoped_epoch = " host_clock_epoch" if clock_pin is not None else ""
        _schema(seen, "event_semantics acquisition_id route_id receipt_tick" + scoped_epoch)
        _schema(bound, "event_semantics acquisition_id route_id min_delay max_delay" + scoped_epoch)
        derived = []
        for endpoint in (seen, bound):
            if (clock_pin is not None and
                    _frozen_name(endpoint["host_clock_epoch"]) != clock_pin["host_clock_epoch"]):
                raise ValueError("latency endpoint differs from frozen continuous host clock epoch")
            if endpoint["event_semantics"] != "ACQUISITION_START":
                raise ValueError("host and latency endpoints must target acquisition start")
            derived.append([_frozen_name(endpoint[k]) for k in ("acquisition_id", "route_id")])
        if derived[0] != derived[1]:
            raise ValueError("host and latency endpoint acquisition/route identities differ")
        _check_acquisition_pin(acquisition_pins, row, derived[0][0])
        if route_pins is not None and derived[0][1] != route_pins[row]:
            raise ValueError("latency route differs from frozen marker-row route crosswalk")
        lo, hi = (_tick(bound[k]) for k in ("min_delay", "max_delay"))
        if not 0 <= lo <= hi:
            raise ValueError("invalid nonnegative latency enclosure")
        t = _tick(seen["receipt_tick"])
        elapsed.append((t-hi, t-lo, derived[0][0]))
    a, b = elapsed
    if a[2] == b[2]:
        raise ValueError("timing endpoints must have distinct acquisition identities")
    return b[0]-a[1], b[1]-a[0]


_RATE_ROLE = "event_semantics acquisition_id clock_epoch tick_unit"


def _shared_bracket(segments, span):
    # At a fixed T each event has an exact interval under independent
    # local rate bounds. The difference's endpoints are piecewise affine
    # in the *same* T; do not combine extrema at different spans.
    lo = max(span[0], *((x+y)/u for x,y,l,u in segments))
    hi = min(span[1], *((x+y)/l for x,y,l,u in segments))
    if lo > hi:
        raise ValueError("shared anchor span and subsegment rates are inconsistent")
    cuts = {lo, hi}
    for x,y,l,u in segments:
        cuts.update(q for q in (x/u+y/l, x/l+y/u) if lo <= q <= hi)

    def at(seg, t):
        x,y,l,u = seg
        return max(x/u, t-y/l), min(x/l, t-y/u)

    lower, upper = [], []
    for t in sorted(cuts):
        (al,ah), (bl,bh) = (at(seg,t) for seg in segments)
        lower.append((bl-ah,t,ah,bl))
        upper.append((bh-al,t,al,bh))
    low, high = min(lower), max(upper)
    return low[0], high[0], [(at(seg,lo)[0],at(seg,hi)[1]) for seg in segments], {
        "feasible_reference_span": list(map(str,(lo,hi))),
        "difference_extrema_witness": {
            k: dict(zip(("reference_span", "a_from_opening", "b_from_opening"), map(str,w[1:])))
            for k,w in (("lower",low),("upper",high))
        },
    }


def _rate_interval(anchor, rates, names, epochs, closing=None, shared=None,
                   acquisition_pins=None, clock_basis=None, physical_pair=None):
    bracketed = closing is not None
    receipt_roles = [(anchor, " anchor_relation" + (" physical_event_sha256" if shared is not None else "")),
                     (rates, " closing_anchor_id rate_support" if bracketed else "")]
    if bracketed:
        receipt_roles.append((closing, " anchor_relation opening_anchor_id" +
                              (" physical_event_sha256" if shared is not None else " reference_span")))
    for receipt, extras in receipt_roles:
        _schema(receipt, "context_sha256 anchor_id reference_unit endpoints" + extras)
        for key in ("anchor_id", "reference_unit"):
            _frozen_name(receipt[key])
        if type(receipt["endpoints"]) is not dict or set(receipt["endpoints"]) != set(names):
            raise ValueError("rate endpoint roster must match the frozen ordered pair")
    if clock_basis is not None:
        if (any(r["reference_unit"] != clock_basis["reference_unit"] for r, _ in receipt_roles)
                or any(r["anchor_id"] != clock_basis["opening_anchor_id"] for r in (anchor, rates))
                or (bracketed and closing["anchor_id"] != clock_basis["closing_anchor_id"])):
            raise ValueError("rate reference unit or anchor differs from frozen clock basis")
    if anchor["anchor_relation"] != "EXACT_SIMULTANEOUS_ACQUISITION_ANCHOR":
        raise ValueError("rate bridge requires a declared exact simultaneous acquisition anchor")
    reference_span = None
    if bracketed:
        if closing["anchor_relation"] != anchor["anchor_relation"]:
            raise ValueError("closing anchor must be declared exact simultaneous")
        if (closing["context_sha256"] != anchor["context_sha256"] or
                closing["reference_unit"] != anchor["reference_unit"] or
                _frozen_name(closing["opening_anchor_id"]) != anchor["anchor_id"] or
                closing["anchor_id"] == anchor["anchor_id"] or
                _frozen_name(rates["closing_anchor_id"]) != closing["anchor_id"]):
            raise ValueError("closing anchor context, unit or identity does not match bracket")
        if rates["rate_support"] != "HARD_ALL_SUBSEGMENTS_IN_BRACKET":
            raise ValueError("bracket needs hard local rate bounds for all subsegments")
        if shared is None:
            reference_span = _tick(closing["reference_span"])
            if reference_span <= 0:
                raise ValueError("bracket reference span must be positive")
        else:
            _schema(shared, "context_sha256 reference_unit opening_anchor_id closing_anchor_id "
                    "opening_physical_event_sha256 closing_physical_event_sha256 reference_span_bounds")
            opening_id, closing_id = (
                _digest(r["physical_event_sha256"]) for r in (anchor, closing))
            if (opening_id == closing_id or
                    _digest(shared["opening_physical_event_sha256"]) != opening_id or
                    _digest(shared["closing_physical_event_sha256"]) != closing_id or
                    shared["opening_anchor_id"] != anchor["anchor_id"] or
                    shared["closing_anchor_id"] != closing["anchor_id"] or
                    _digest(shared["context_sha256"]) != anchor["context_sha256"] or
                    shared["reference_unit"] != anchor["reference_unit"]):
                raise ValueError("shared span requires the same distinct pinned physical anchor pair")
            if physical_pair is not None and (opening_id, closing_id) != (
                    physical_pair["opening_physical_event_sha256"],
                    physical_pair["closing_physical_event_sha256"]):
                raise ValueError("shared span anchor events differ from frozen physical anchor pair")
            bound = shared["reference_span_bounds"]
            if type(bound) is not list or len(bound) != 2:
                raise ValueError("expected two closed shared span bounds")
            span = tuple(map(_tick,bound))
            if not 0 < span[0] <= span[1]:
                raise ValueError("expected positive ordered shared span bounds")
    elapsed, segments = [], []
    for row in names:
        event, bound = anchor["endpoints"][row], rates["endpoints"][row]
        _schema(event, _RATE_ROLE + " anchor_tick acquisition_tick")
        _schema(bound, _RATE_ROLE + " min_rate max_rate max_elapsed_ticks")
        for endpoint in (event, bound):
            if endpoint["event_semantics"] != "ACQUISITION_START":
                raise ValueError("rate endpoints must target acquisition start")
            for key in ("acquisition_id", "clock_epoch", "tick_unit"):
                _frozen_name(endpoint[key])
        if any(event[k] != bound[k] for k in _RATE_ROLE.split()):
            raise ValueError("rate endpoint acquisition/clock/unit identities differ")
        if clock_basis is not None and event["tick_unit"] != clock_basis["endpoint_tick_units"][row]:
            raise ValueError("rate endpoint tick unit differs from frozen clock basis")
        if event["clock_epoch"] != epochs[row]:
            raise ValueError("rate endpoint clock epoch differs from frozen row epoch")
        min_rate, max_rate, max_span = map(_tick, (bound["min_rate"], bound["max_rate"],
                                                  bound["max_elapsed_ticks"]))
        if not 0 < min_rate <= max_rate or max_span < 0:
            raise ValueError("invalid positive effective-rate or nonnegative span bound")
        t0 = _tick(event["anchor_tick"])
        x = _tick(event["acquisition_tick"]) - t0
        if not 0 <= x <= max_span:
            raise ValueError("acquisition is outside the forward rate support span")
        lo, hi = x / max_rate, x / min_rate
        if bracketed:
            stop = closing["endpoints"][row]
            _schema(stop, _RATE_ROLE + " anchor_tick")
            if any(stop[k] != event[k] for k in _RATE_ROLE.split()):
                raise ValueError("closing endpoint acquisition/clock/unit identities differ")
            local_span = _tick(stop["anchor_tick"]) - t0
            if not 0 < local_span <= max_span or x > local_span:
                raise ValueError("closing tick or acquisition outside supported local bracket")
            remaining = local_span - x
            if shared is not None:
                segments.append((x, remaining, min_rate, max_rate))
            else:
                lo = max(lo, reference_span - remaining / min_rate)
                hi = min(hi, reference_span - remaining / max_rate)
                if lo > hi:
                    raise ValueError("anchor and subsegment rate enclosures are inconsistent")
        _check_acquisition_pin(acquisition_pins, row, event["acquisition_id"])
        elapsed.append((lo, hi, event["acquisition_id"]))
    a, b = elapsed
    if a[2] == b[2]:
        raise ValueError("rate endpoints must have distinct acquisition identities")
    if shared is not None:
        return _shared_bracket(segments, span)
    return b[0]-a[1], b[1]-a[0], [a[:2], b[:2]], {}


_QUANT_ROLE = "event_semantics acquisition_id clock_epoch clock_domain"
_FLOOR = "EXACT_FLOOR_LEFT_CLOSED_RIGHT_OPEN"
_NEAREST_EVEN = "EXACT_NEAREST_TIES_TO_EVEN"
_CODE = re.compile(r"-?[0-9]{1,36}\Z")


def _code(value):
    if type(value) is not str or not _CODE.fullmatch(value):
        raise ValueError("expected bounded integer quantizer code")
    return int(value)


def _quantized_bins(events, certificates, names, epochs, scope, acquisition_pins=None,
                    domain_pins=None, reference_pin=None):
    for receipt in (events, certificates):
        _schema(receipt, "context_sha256 physical_reference_sha256 reference_unit endpoints")
        if _digest(receipt["context_sha256"]) != scope:
            raise ValueError("quantizer evidence scope mismatch")
        _digest(receipt["physical_reference_sha256"])
        _frozen_name(receipt["reference_unit"])
        if type(receipt["endpoints"]) is not dict or set(receipt["endpoints"]) != set(names):
            raise ValueError("quantizer endpoint roster mismatch")
    if any(events[k] != certificates[k] for k in ("physical_reference_sha256", "reference_unit")):
        raise ValueError("quantizer evidence reference domain mismatch")
    if reference_pin is not None and any(events[k] != v for k, v in reference_pin.items()):
        raise ValueError("quantizer reference differs from frozen reference identity")
    if events["physical_reference_sha256"] == scope:
        raise ValueError("quantizer physical reference needs a distinct identity")
    bins, acquisitions = [], set()
    for row in names:
        event, cert = (receipt["endpoints"][row] for receipt in (events, certificates))
        _schema(event, _QUANT_ROLE + " code")
        _schema(cert, _QUANT_ROLE + " semantics phase width first_code last_code")
        for field in _QUANT_ROLE.split():
            if _frozen_name(event[field]) != _frozen_name(cert[field]):
                raise ValueError("quantizer target role mismatch")
        if event["event_semantics"] != "ACQUISITION_START" or event["clock_epoch"] != epochs[row]:
            raise ValueError("quantizer requires acquisition start in its frozen epoch")
        if domain_pins is not None and event["clock_domain"] != domain_pins[row]:
            raise ValueError("quantizer clock domain differs from frozen marker-row crosswalk")
        semantics = cert["semantics"]
        if semantics not in (_FLOOR, _NEAREST_EVEN):
            raise ValueError("quantizer requires exact floor with half-open cells or exact nearest ties to even")
        n = _code(event["code"])
        if not _code(cert["first_code"]) <= n <= _code(cert["last_code"]):
            raise ValueError("quantizer code lies outside the certified scope")
        phase, width = (_tick(cert[k]) for k in ("phase", "width"))
        if width <= 0:
            raise ValueError("quantizer width must be positive")
        value = phase + n*width
        if semantics == _FLOOR:
            bins.append(((value, value + width), (True, False)))
        else:
            half = width / 2
            even = n % 2 == 0
            bins.append(((value - half, value + half), (even, even)))
        _check_acquisition_pin(acquisition_pins, row, event["acquisition_id"])
        acquisitions.add(event["acquisition_id"])
    if len(acquisitions) != 2:
        raise ValueError("quantizer endpoints require distinct acquisitions")
    return bins


def audit(plan_raw, plan_sha, markers_raw, markers_sha, precedence_raw, precedence_sha,
          *, host_receipts_raw=None, latency_bounds_raw=None,
          acquisition_anchor_raw=None, effective_rates_raw=None, closing_anchor_raw=None, shared_span_raw=None,
          quantized_events_raw=None, quantizer_certificates_raw=None):
    pins = {_digest(p) for p in (plan_sha, markers_sha, precedence_sha)}
    if len(pins) != 3:
        raise ValueError("plan, markers and precedence need independent byte identities")
    plan, markers, order = (_open(raw, sha) for raw, sha in (
        (plan_raw, plan_sha), (markers_raw, markers_sha), (precedence_raw, precedence_sha)))
    epochs_mode = type(plan) is dict and "row_epochs" in plan
    bridge_mode = type(plan) is dict and "epoch_bridge_source_sha256" in plan
    timing_mode = type(plan) is dict and "latency_bridge" in plan
    rate_mode = type(plan) is dict and "rate_bridge" in plan
    quant_mode = type(plan) is dict and "quantization_bridge" in plan
    prefix_mode = type(plan) is dict and "report_first_marker_prefixes" in plan
    if timing_mode and rate_mode:
        raise ValueError("choose either latency or rate bridge, not both")
    if sum((timing_mode, rate_mode, quant_mode)) > 1:
        raise ValueError("choose either latency or rate bridge, or quantization, not multiple")
    if quant_mode and not epochs_mode:
        raise ValueError("a quantization bridge requires explicit row epochs")
    if (quant_mode != (quantized_events_raw is not None)
            or quant_mode != (quantizer_certificates_raw is not None)):
        raise ValueError("quantization bridge needs both frozen quantizer receipts, or neither")
    if rate_mode and not epochs_mode:
        raise ValueError("a rate bridge requires explicit row epochs")
    if rate_mode != (acquisition_anchor_raw is not None) or rate_mode != (effective_rates_raw is not None):
        raise ValueError("rate bridge needs both frozen rate receipts, or neither")
    if (closing_anchor_raw is not None or shared_span_raw is not None) and not rate_mode:
        raise ValueError("a closing anchor requires a frozen rate bridge")
    if timing_mode and not epochs_mode:
        raise ValueError("a latency bridge requires explicit row epochs")
    if timing_mode != (host_receipts_raw is not None) or timing_mode != (latency_bounds_raw is not None):
        raise ValueError("latency bridge needs both frozen timing receipts, or neither")
    if bridge_mode and not epochs_mode:
        raise ValueError("a bridge source requires explicit row epochs")
    _schema(plan, "context_sha256 precedence_source_sha256 strictly_ordered_bins row_bins"
            + (" row_epochs" if epochs_mode else "")
            + (" epoch_bridge_source_sha256" if bridge_mode else "")
            + (" latency_bridge" if timing_mode else "")
            + (" rate_bridge" if rate_mode else "")
            + (" quantization_bridge" if quant_mode else "")
            + (" report_first_marker_prefixes" if prefix_mode else ""))
    prefix = plan.get("report_first_marker_prefixes", False)
    if type(prefix) is not bool:
        raise ValueError("report_first_marker_prefixes must be boolean")
    _schema(markers, "context_sha256 marker_bits")
    _schema(order, "context_sha256 precedence_source_sha256 edges"
            + (" epoch_bridge_source_sha256 bridge_edges" if bridge_mode else ""))
    scope = _digest(plan["context_sha256"])
    source = _digest(plan["precedence_source_sha256"])
    bridge_source = _digest(plan["epoch_bridge_source_sha256"]) if bridge_mode else None
    if bridge_mode and bridge_source in pins | {scope, source}:
        raise ValueError("bridge source must be a distinct declared identity")
    if len(pins | {scope, source}) != 5:
        raise ValueError("context and precedence source must be distinct declared identities")
    if plan["strictly_ordered_bins"] is not True:
        raise ValueError("strict between-bin order must be explicitly declared")
    rows, bits, edges = plan["row_bins"], markers["marker_bits"], order["edges"]
    if type(rows) is not dict or not 0 < len(rows) <= MAX_ROWS:
        raise ValueError("invalid bounded row roster")
    if type(bits) is not dict or len(bits) > MAX_ROWS:
        raise ValueError("invalid bounded marker roster")
    epochs = plan.get("row_epochs") if epochs_mode else dict.fromkeys(rows, "")
    if epochs_mode and (type(epochs) is not dict or len(epochs) > MAX_ROWS or not all(
            ROW_ID.fullmatch(k) and type(v) is str and ROW_ID.fullmatch(v)
            for k, v in epochs.items())):
        raise ValueError("invalid bounded row epoch roster")
    bridges = order["bridge_edges"] if bridge_mode else []
    if type(edges) is not list or type(bridges) is not list or len(edges) + len(bridges) > MAX_EDGES:
        raise ValueError("invalid bounded edge roster")
    if not all(ROW_ID.fullmatch(k) and type(v) is int and 0 <= v <= 2**31-1
               for k, v in rows.items()):
        raise ValueError("invalid row identity or bin ordinal")
    if not all(ROW_ID.fullmatch(k) and type(v) is int and 0 <= v <= 3 for k, v in bits.items()):
        raise ValueError("invalid marker bits")
    def pairs_from(records):
        pairs = set()
        for edge in records:
            if type(edge) is not list or len(edge) != 2 or not all(
                    type(k) is str and ROW_ID.fullmatch(k) for k in edge):
                raise ValueError("invalid precedence endpoint")
            pair = tuple(edge)
            if pair in pairs:
                raise ValueError("duplicate precedence edge")
            pairs.add(pair)
        return pairs

    pairs, bridge_pairs = pairs_from(edges), pairs_from(bridges)
    if pairs & bridge_pairs:
        raise ValueError("duplicate precedence edge across anchor roles")
    report = {"scope": "FIRST_OBSERVED_MARKERS_ONLY", "context_sha256": scope,
              "precedence_source_sha256": source, "plan_sha256": plan_sha,
              "markers_sha256": markers_sha, "precedence_sha256": precedence_sha,
              "rows": len(rows), "declared_edges": len(edges)}
    if epochs_mode:
        report.update(bin_order_scope="WITHIN_DECLARED_EPOCH_ONLY",
                      epochs=len(set(epochs.values())), declared_bridge_edges=len(bridges))
    if bridge_mode:
        report["epoch_bridge_source_sha256"] = bridge_source
        if _digest(order["epoch_bridge_source_sha256"]) != bridge_source:
            return {**report, "status": "HOLD", "reason": "FROZEN_BRIDGE_SOURCE_MISMATCH"}
    if (_digest(markers["context_sha256"]) != scope or
            _digest(order["context_sha256"]) != scope or
            _digest(order["precedence_source_sha256"]) != source):
        return {**report, "status": "HOLD", "reason": "FROZEN_CONTEXT_OR_SOURCE_MISMATCH"}
    timing_pair = exact_tie = None
    weak_conflicts = []
    if timing_mode:
        timing = plan["latency_bridge"]
        crosswalk = type(timing) is dict and "endpoint_acquisitions" in timing
        routed = type(timing) is dict and "endpoint_routes" in timing
        clock_scoped = type(timing) is dict and "host_clock_identity" in timing
        _schema(timing, "endpoint_order host_receipts_sha256 latency_bounds_sha256"
                + (" endpoint_acquisitions" if crosswalk else "")
                + (" endpoint_routes" if routed else "")
                + (" host_clock_identity" if clock_scoped else ""))
        host_pin, delay_pin = (_digest(timing[k]) for k in ("host_receipts_sha256", "latency_bounds_sha256"))
        if host_pin == delay_pin or {host_pin, delay_pin} & (pins | {scope, source, bridge_source}):
            raise ValueError("timing receipts must have independent byte identities")
        names = timing["endpoint_order"]
        if (type(names) is not list or len(names) != 2 or
                _frozen_name(names[0]) == _frozen_name(names[1])):
            raise ValueError("latency bridge needs a distinct ordered endpoint pair")
        a, b = names
        if any(k not in rows or k not in epochs for k in names) or epochs[a] == epochs[b]:
            return {**report, "status": "HOLD", "reason": "PRECEDENCE_EDGE_ROLE_MISMATCH"}
        if len(edges) + len(bridges) >= MAX_EDGES:
            raise ValueError("invalid bounded edge roster")
        host = _open(host_receipts_raw, host_pin)
        latency = _open(latency_bounds_raw, delay_pin)
        acquisitions = _endpoint_acquisition_pins(timing, names)
        routes = timing.get("endpoint_routes")
        if routed:
            if type(routes) is not dict or set(routes) != set(names):
                raise ValueError("frozen route crosswalk must cover both marker rows")
            for value in routes.values():
                _frozen_name(value)
        clock_pin = timing.get("host_clock_identity")
        if clock_scoped:
            _schema(clock_pin, "host_clock tick_unit host_clock_epoch")
            for value in clock_pin.values():
                _frozen_name(value)
        lo, hi = _latency_interval(host, latency, names, acquisitions, routes, clock_pin)
        if (any(_digest(r["context_sha256"]) != scope for r in (host, latency)) or
                any(host[k] != latency[k] for k in ("host_clock", "tick_unit"))):
            return {**report, "status": "HOLD", "reason": "FROZEN_TIMING_DOMAIN_MISMATCH"}
        if lo > 0:
            timing_pair = (a, b)
        elif hi < 0:
            timing_pair = (b, a)
        else:
            # A pre-existing strict path can contradict an interval merely
            # touching zero. Check this without inserting any weak/tie edge.
            if lo == hi == 0:
                exact_tie = (a, b)
            if hi == 0:
                weak_conflicts.append((a, b))
            if lo == 0:
                weak_conflicts.append((b, a))
        report["latency_bridge"] = {
            "host_receipts_sha256": host_pin, "latency_bounds_sha256": delay_pin,
            "endpoint_order": names, "host_clock": host["host_clock"], "tick_unit": host["tick_unit"],
            "acquisition_b_minus_a": [str(lo), str(hi)],
            "strict_edge": list(timing_pair) if timing_pair is not None else None,
        }
        if crosswalk:
            report["latency_bridge"]["frozen_endpoint_acquisitions"] = acquisitions
        if routed:
            report["latency_bridge"]["frozen_endpoint_routes"] = routes
        if clock_scoped:
            report["latency_bridge"]["frozen_host_clock_identity"] = clock_pin
    elif rate_mode:
        timing = plan["rate_bridge"]
        crosswalk = type(timing) is dict and "endpoint_acquisitions" in timing
        bracketed = type(timing) is dict and "closing_anchor_sha256" in timing
        shared_mode = type(timing) is dict and "shared_span_sha256" in timing
        basis_scoped = type(timing) is dict and "rate_clock_basis" in timing
        pair_scoped = type(timing) is dict and "shared_physical_anchor_pair" in timing
        _schema(timing, "endpoint_order acquisition_anchor_sha256 effective_rates_sha256" +
                (" closing_anchor_sha256" if bracketed else "") +
                (" shared_span_sha256" if shared_mode else "") +
                (" endpoint_acquisitions" if crosswalk else "") +
                (" rate_clock_basis" if basis_scoped else "") +
                (" shared_physical_anchor_pair" if pair_scoped else ""))
        physical_pair = timing.get("shared_physical_anchor_pair")
        if pair_scoped:
            if not shared_mode:
                raise ValueError("frozen physical anchor pair requires shared span evidence")
            _schema(physical_pair, "opening_physical_event_sha256 closing_physical_event_sha256")
            if len({_digest(value) for value in physical_pair.values()}) != 2:
                raise ValueError("frozen opening and closing physical events must be distinct")
        if shared_mode != (shared_span_raw is not None) or (shared_mode and not bracketed):
            raise ValueError("shared span requires matching frozen pin, receipt and both anchors")
        if bracketed != (closing_anchor_raw is not None):
            raise ValueError("closing anchor requires matching frozen pin and receipt")
        anchor_pin, rate_pin = (_digest(timing[k]) for k in (
            "acquisition_anchor_sha256", "effective_rates_sha256"))
        rate_pins = [anchor_pin, rate_pin]
        closing_pin = _digest(timing["closing_anchor_sha256"]) if bracketed else None
        if bracketed:
            rate_pins.append(closing_pin)
        shared_pin = _digest(timing["shared_span_sha256"]) if shared_mode else None
        if shared_mode:
            rate_pins.append(shared_pin)
        if len(set(rate_pins)) != len(rate_pins) or set(rate_pins) & (pins | {scope, source, bridge_source}):
            raise ValueError("rate receipts must have independent byte identities")
        names = timing["endpoint_order"]
        if (type(names) is not list or len(names) != 2 or
                _frozen_name(names[0]) == _frozen_name(names[1])):
            raise ValueError("rate bridge needs a distinct ordered endpoint pair")
        a, b = names
        if any(k not in rows or k not in epochs for k in names) or epochs[a] == epochs[b]:
            return {**report, "status": "HOLD", "reason": "PRECEDENCE_EDGE_ROLE_MISMATCH"}
        if len(edges) + len(bridges) >= MAX_EDGES:
            raise ValueError("invalid bounded edge roster")
        anchor = _open(acquisition_anchor_raw, anchor_pin)
        rates = _open(effective_rates_raw, rate_pin)
        closing = _open(closing_anchor_raw, closing_pin) if bracketed else None
        shared = _open(shared_span_raw, shared_pin) if shared_mode else None
        acquisitions = _endpoint_acquisition_pins(timing, names)
        clock_basis = timing.get("rate_clock_basis")
        if basis_scoped:
            _schema(clock_basis, "opening_anchor_id reference_unit endpoint_tick_units" +
                    (" closing_anchor_id" if bracketed else ""))
            fields = ("opening_anchor_id", "reference_unit") + (("closing_anchor_id",) if bracketed else ())
            for key in fields:
                _frozen_name(clock_basis[key])
            units = clock_basis["endpoint_tick_units"]
            if type(units) is not dict or set(units) != set(names):
                raise ValueError("frozen rate tick-unit map must cover both marker rows")
            for unit in units.values():
                _frozen_name(unit)
        lo, hi, event_intervals, detail = _rate_interval(anchor, rates, names, epochs,
                                                        closing, shared, acquisitions, clock_basis,
                                                        physical_pair)
        if (any(_digest(r["context_sha256"]) != scope for r in (anchor, rates)) or
                any(anchor[k] != rates[k] for k in ("anchor_id", "reference_unit"))):
            return {**report, "status": "HOLD", "reason": "FROZEN_RATE_DOMAIN_MISMATCH"}
        if lo > 0:
            timing_pair = (a, b)
        elif hi < 0:
            timing_pair = (b, a)
        else:
            if lo == hi == 0:
                exact_tie = (a, b)
            if hi == 0:
                weak_conflicts.append((a, b))
            if lo == 0:
                weak_conflicts.append((b, a))
        report["rate_bridge"] = {
            "acquisition_anchor_sha256": anchor_pin, "effective_rates_sha256": rate_pin,
            "endpoint_order": names, "anchor_id": anchor["anchor_id"],
            "reference_unit": anchor["reference_unit"],
            "acquisition_b_minus_a": [str(lo), str(hi)],
            "strict_edge": list(timing_pair) if timing_pair is not None else None,
        }
        if crosswalk:
            report["rate_bridge"]["frozen_endpoint_acquisitions"] = acquisitions
        if basis_scoped:
            report["rate_bridge"]["frozen_rate_clock_basis"] = clock_basis
        if pair_scoped:
            report["rate_bridge"]["frozen_shared_physical_anchor_pair"] = physical_pair
        if bracketed:
            report["rate_bridge"].update(
                closing_anchor_id=closing["anchor_id"],
                closing_anchor_sha256=closing_pin,
                acquisition_from_opening={row: list(map(str, interval))
                                          for row, interval in zip(names, event_intervals)},
            )
            if shared_mode:
                report["rate_bridge"].update(
                    shared_span_sha256=shared_pin,
                    declared_reference_span=list(map(str,map(_tick,shared["reference_span_bounds"]))),
                    opening_physical_event_sha256=shared["opening_physical_event_sha256"],
                    closing_physical_event_sha256=shared["closing_physical_event_sha256"],
                    **detail,
                )
            else:
                report["rate_bridge"]["reference_span"] = str(_tick(closing["reference_span"]))
    if quant_mode:
        qplan = plan["quantization_bridge"]
        crosswalk = type(qplan) is dict and "endpoint_acquisitions" in qplan
        scoped = type(qplan) is dict and "reference_identity" in qplan
        domain_mapped = type(qplan) is dict and "endpoint_clock_domains" in qplan
        _schema(qplan, "endpoint_order quantized_events_sha256 quantizer_certificates_sha256"
                + (" endpoint_acquisitions" if crosswalk else "")
                + (" reference_identity" if scoped else "")
                + (" endpoint_clock_domains" if domain_mapped else ""))
        epin, qpin = (_digest(qplan[k]) for k in ("quantized_events_sha256",
                                                "quantizer_certificates_sha256"))
        if epin == qpin or {epin, qpin} & (pins | {scope, source, bridge_source}):
            raise ValueError("quantizer receipts must have independent byte identities")
        names = qplan["endpoint_order"]
        if (type(names) is not list or len(names) != 2 or
                _frozen_name(names[0]) == _frozen_name(names[1])):
            raise ValueError("quantization bridge needs a distinct ordered endpoint pair")
        a, b = names
        if any(k not in rows or k not in epochs for k in names) or epochs[a] == epochs[b]:
            return {**report, "status": "HOLD", "reason": "PRECEDENCE_EDGE_ROLE_MISMATCH"}
        if len(edges) + len(bridges) >= MAX_EDGES:
            raise ValueError("invalid bounded edge roster")
        events, certs = _open(quantized_events_raw, epin), _open(quantizer_certificates_raw, qpin)
        reference = events.get("physical_reference_sha256") if type(events) is dict else None
        if _digest(reference) in pins | {scope, source, bridge_source, epin, qpin}:
            raise ValueError("quantizer physical reference must have a distinct identity")
        acquisitions = _endpoint_acquisition_pins(qplan, names)
        reference_identity = qplan.get("reference_identity")
        if scoped:
            _schema(reference_identity, "physical_reference_sha256 reference_unit")
            _digest(reference_identity["physical_reference_sha256"])
            _frozen_name(reference_identity["reference_unit"])
        domains = qplan.get("endpoint_clock_domains")
        if domain_mapped:
            if type(domains) is not dict or set(domains) != set(names):
                raise ValueError("frozen clock-domain crosswalk must cover both marker rows")
            for value in domains.values():
                _frozen_name(value)
        (ia, ca), (ib, cb) = _quantized_bins(events, certs, names, epochs, scope,
                                               acquisitions, domains, reference_identity)
        lo, hi = ib[0]-ia[1], ib[1]-ia[0]
        lower_closed, upper_closed = cb[0] and ca[1], cb[1] and ca[0]
        # Zero at an excluded boundary gives strict order, not a positive
        # minimum gap. Included zero blocks the incompatible strict path
        # without adding a new edge or asserting simultaneity.
        if lo > 0 or (lo == 0 and not lower_closed):
            timing_pair = (a, b)
        elif hi < 0 or (hi == 0 and not upper_closed):
            timing_pair = (b, a)
        elif lo == 0:
            weak_conflicts.append((b, a))
        elif hi == 0:
            weak_conflicts.append((a, b))
        report["quantization_bridge"] = {
            "quantized_events_sha256": epin, "quantizer_certificates_sha256": qpin,
            "endpoint_order": names, "physical_reference_sha256": reference,
            "reference_unit": events["reference_unit"],
            "physical_cells": {k: {"bounds": list(map(str, interval)), "closed": list(closed)}
                               for k, (interval, closed) in zip(names, ((ia, ca), (ib, cb)))},
            "acquisition_b_minus_a": {"bounds": [str(lo), str(hi)],
                                      "closed": [lower_closed, upper_closed]},
            "strict_edge": list(timing_pair) if timing_pair is not None else None,
        }
        if crosswalk:
            report["quantization_bridge"]["frozen_endpoint_acquisitions"] = acquisitions
        if scoped:
            report["quantization_bridge"]["frozen_reference_identity"] = reference_identity
        if domain_mapped:
            report["quantization_bridge"]["frozen_endpoint_clock_domains"] = domains
    if rows.keys() != bits.keys() or rows.keys() != epochs.keys() or any(
            a not in rows or b not in rows for a, b in pairs | bridge_pairs):
        return {**report, "status": "HOLD", "reason": "FROZEN_ROW_ROSTER_MISMATCH"}
    if any(epochs[a] != epochs[b] for a, b in pairs) or any(
            epochs[a] == epochs[b] for a, b in bridge_pairs):
        return {**report, "status": "HOLD", "reason": "PRECEDENCE_EDGE_ROLE_MISMATCH"}
    if any(rows[a] > rows[b] for a, b in pairs):
        return {**report, "status": "HOLD", "reason": "CONTRADICTS_STRICT_BIN_ORDER"}

    # Add only linear-size barriers for strict bin order: all rows of one
    # occupied bin precede a barrier, which precedes all rows of the next.
    # Barriers are unmarked and keys cannot collide with original row IDs.
    children = {k: [] for k in rows}
    indegree = dict.fromkeys(rows, 0)
    graph_bits = dict(bits)
    parents = {k: [] for k in rows} if prefix or weak_conflicts else None

    def connect(a, b):
        children[a].append(b)
        indegree[b] += 1
        if parents is not None:
            parents[b].append(a)

    groups = {}
    for k, epoch in epochs.items():
        groups.setdefault(epoch, {}).setdefault(rows[k], []).append(k)
    for epoch, bins in groups.items():
        ordered = sorted(bins)
        for low, high in zip(ordered, ordered[1:]):
            barrier = (epoch, low)
            children[barrier], indegree[barrier], graph_bits[barrier] = [], 0, 0
            if parents is not None:
                parents[barrier] = []
            for k in bins[low]:
                connect(k, barrier)
            for k in bins[high]:
                connect(barrier, k)

    for a, b in pairs:
        if rows[a] == rows[b]:
            connect(a, b)
    for a, b in bridge_pairs:
        connect(a, b)
    if timing_pair is not None and timing_pair not in bridge_pairs:
        connect(*timing_pair)

    def conflicting_path(start, end):
        # Search the existing compressed graph. Bin barriers are internal
        # vertices; crossing one is one independently declared bin-order hop.
        todo, parent = deque([start]), {start: None}
        while todo and end not in parent:
            node = todo.popleft()
            for nxt in sorted(children[node], key=lambda key: (isinstance(key, tuple), key)):
                if nxt not in parent:
                    parent[nxt] = node
                    todo.append(nxt)
        if end not in parent:
            return None
        path = []
        node = end
        while node is not None:
            if isinstance(node, str):
                path.append(node)
            node = parent[node]
        path.reverse()
        return declared_hops(path)

    def declared_hops(path):
        return [
            {"before": a, "after": b, "basis": (
                "DECLARED_EPOCH_BRIDGE" if (a, b) in bridge_pairs else
                "DECLARED_WITHIN_BIN_EDGE" if (a, b) in pairs and rows[a] == rows[b] else
                "STRICT_WITHIN_EPOCH_BIN_ORDER"
            )}
            for a, b in zip(path, path[1:])
        ]

    for a, b in weak_conflicts:
        witness = conflicting_path(a, b)
        if witness is not None:
            reason = ("CONTRADICTS_RATE_ENCLOSURE" if rate_mode else
                      "CONTRADICTS_QUANTIZATION_ENCLOSURE" if quant_mode else
                      "CONTRADICTS_LATENCY_ENCLOSURE")
            return {**report, "status": "HOLD", "reason": reason,
                    "conflicting_strict_path": witness}
    # A closed boundary certifies a weak edge opposite each forbidden
    # strict path. For a <= b, propagate x < a to x < b, and b < y to
    # a < y. Snapshot both orientations before connecting to avoid a
    # direct endpoint edge: a legal timestamp tie is not strict order.
    inherited = {}

    def node_order(key):
        return isinstance(key, tuple), key

    for b, a in weak_conflicts:
        for previous in set(parents[a])-set(parents[b]):
            if previous != b:
                inherited.setdefault((previous, b), ((previous, a), (a, b)))
        for following in set(children[b])-set(children[a]):
            if following != a:
                inherited.setdefault((a, following), ((b, following), (a, b)))
    for a, b in sorted(inherited, key=lambda edge: tuple(map(node_order, edge))):
        connect(a, b)
    if exact_tie is not None:
        report["coincident_acquisition_rows"] = list(exact_tie)
    queue = [k for k in indegree if indegree[k] == 0]
    seen_mark = dict.fromkeys(indegree, False)
    depth = dict.fromkeys(indegree, 0) if prefix else None
    mask = 0
    earliest = None
    for k, b in bits.items():
        mask |= b
        if b and not epochs_mode:
            earliest = rows[k] if earliest is None else min(earliest, rows[k])
    witnesses = {}
    visited = 0
    while queue:
        k = queue.pop()
        visited += 1
        mark = graph_bits[k]
        if mark and not seen_mark[k]:
            label = LABEL[mark]
            witnesses[label] = min(k, witnesses.get(label, k))
        for nxt in children[k]:
            seen_mark[nxt] |= bool(mark) or seen_mark[k]
            if depth is not None:
                depth[nxt] = max(depth[nxt], depth[k]+1)
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                queue.append(nxt)

    if visited != len(indegree):
        out = {**report, "status": "HOLD", "reason": "CYCLIC_PRECEDENCE"}
        if timing_pair is not None:
            a, b = timing_pair
            # a→b cannot occur on a path to a if the search stops on
            # reaching a. This witnesses a reverse path independent of
            # the newly added timing edge, even if other cycles exist.
            return_path = conflicting_path(b, a)
            if return_path is not None:
                basis = ("RATE_ENCLOSURE" if rate_mode else
                         "QUANTIZATION_ENCLOSURE" if quant_mode else "LATENCY_ENCLOSURE")
                out["contradictory_timing_cycle"] = {
                    "timing_edge": {"before": a, "after": b, "basis": basis},
                    "declared_return_path": return_path,
                }
                if timing_pair in bridge_pairs:
                    # The declared evidence already closes this cycle;
                    # the numeric receipt independently corroborates its
                    # forward edge but did not introduce that edge.
                    out["contradictory_timing_cycle"]["declared_cycle_without_timing"] = True
        if prefix and "contradictory_timing_cycle" not in out:
            # Search only the Kahn residual and original declared graph.
            # An iterative DFS avoids recursion at the bounded row limit.
            residual = {k for k in indegree if indegree[k]}
            active, done = {}, set()

            def outgoing(k):
                return iter(sorted((v for v in children[k] if v in residual
                                    and (k, v) not in inherited
                                    and ((k, v) != timing_pair or (k, v) in bridge_pairs)),
                                   key=node_order))

            for start in sorted(residual, key=node_order):
                if start in done:
                    continue
                active[start] = 0
                stack = [(start, outgoing(start))]
                while stack:
                    k, neighbors = stack[-1]
                    nxt = next(neighbors, None)
                    if nxt is None:
                        stack.pop()
                        active.pop(k)
                        done.add(k)
                    elif nxt in active:
                        cycle = [v for v, _ in stack[active[nxt]:] if isinstance(v, str)]
                        if not cycle:
                            raise AssertionError("bin barriers cannot cycle without real rows")
                        out["declared_cycle_example"] = declared_hops(cycle+[cycle[0]])
                        return out
                    elif nxt not in done:
                        active[nxt] = len(stack)
                        stack.append((nxt, outgoing(nxt)))
        return out
    if mask != 3:
        return {**report, "status": "HOLD", "reason": "MISSING_MARKER",
                "observed_mask": mask}
    support = sorted(witnesses)
    if prefix:
        def order_prefix(witness):
            # The reverse-reachable set is a predecessor-closed ideal in
            # the graph, including virtual bin barriers. A topological sort
            # of that ideal can be extended to the whole graph. The sweep
            # assigned each vertex its longest-path depth, so sorting real
            # rows by depth (then row ID) is deterministic and respects
            # every path through any omitted virtual vertex.
            seen, todo = {witness}, [witness]
            while todo:
                for k in parents[todo.pop()]:
                    if k not in seen:
                        seen.add(k)
                        todo.append(k)
            return sorted((k for k in seen if isinstance(k, str)),
                          key=lambda k: (depth[k], k))
        report["first_marker_order_prefixes"] = {
            label: order_prefix(witnesses[label]) for label in support}
        # Existing prefixes witness legal possibilities, not why another
        # present marker class is blocked. This is one explicit example per
        # excluded class, rather than a certificate about every such row.
        def named(k):
            if isinstance(k, tuple):
                return {"bin_barrier": {"epoch": k[0], "lower_bin": k[1]}}
            return {"row": k}

        def strict_step(a, b):
            timing_basis = ("RATE_ENCLOSURE" if rate_mode else
                            "QUANTIZATION_ENCLOSURE" if quant_mode else "LATENCY_ENCLOSURE")
            basis = ("STRICT_WITHIN_EPOCH_BIN_ORDER" if isinstance(a, tuple) or isinstance(b, tuple)
                     else "DECLARED_WITHIN_BIN_EDGE" if (a, b) in pairs
                     else "DECLARED_EPOCH_BRIDGE" if (a, b) in bridge_pairs else timing_basis)
            step = {"before": named(a), "after": named(b), "basis": basis}
            if (a, b) == timing_pair and (a, b) in bridge_pairs:
                step["also_supported_by"] = timing_basis
            return step

        def blocker(candidate):
            todo = deque([candidate])
            onward = {candidate: None}
            while todo:
                node = todo.popleft()
                if node != candidate and graph_bits[node]:
                    break
                for previous in sorted(parents[node], key=node_order):
                    if previous not in onward:
                        onward[previous] = node
                        todo.append(previous)
            else:
                raise AssertionError("excluded marker must have a blocking marked ancestor")
            witness = node
            hops = []
            while onward[node] is not None:
                nxt = onward[node]
                edge = (node, nxt)
                if edge in inherited:
                    (sa, sb), weak = inherited[edge]
                    hops.append({"before": named(node), "after": named(nxt),
                                 "basis": "STRICT_VIA_CLOSED_WEAK_BOUND",
                                 "strict_step": strict_step(sa, sb),
                                 "weak_before_or_equal": list(weak)})
                else:
                    hops.append(strict_step(*edge))
                node = nxt
            return {"blocked_row": candidate, "blocking_marked_row": witness,
                    "strict_path": hops}

        excluded = {}
        for k, bit in bits.items():
            if bit and LABEL[bit] not in witnesses:
                label = LABEL[bit]
                excluded[label] = min(k, excluded.get(label, k))
        if excluded:
            report["blocked_first_marker_examples"] = {
                label: blocker(excluded[label]) for label in sorted(excluded)}
    if not epochs_mode:
        report["earliest_marked_bin"] = earliest
    return {**report, "status": "PASS" if len(support) == 1 else "HOLD",
            "reason": "OBSERVED_CLASS_INVARIANT" if len(support) == 1 else "AMBIGUOUS_PRECEDENCE",
            "possible_classes": support,
            "certified_class": support[0] if len(support) == 1 else None,
            "possible_first_row_witness": witnesses}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    roles = ("plan", "markers", "precedence")
    for role in roles:
        parser.add_argument(role, type=Path)
        parser.add_argument("--" + role + "-sha256", required=True)
    parser.add_argument("--host-receipts", type=Path)
    parser.add_argument("--latency-bounds", type=Path)
    parser.add_argument("--acquisition-anchor", type=Path)
    parser.add_argument("--effective-rates", type=Path)
    parser.add_argument("--closing-anchor", type=Path)
    parser.add_argument("--shared-span", type=Path)
    parser.add_argument("--quantized-events", type=Path)
    parser.add_argument("--quantizer-certificates", type=Path)
    args = parser.parse_args(argv)
    try:
        entries = []
        for role in roles:
            with getattr(args, role).open("rb") as stream:
                entries.extend((stream.read(MAX_BYTES+1), getattr(args, role + "_sha256")))
        optional = {}
        for role in ("host_receipts", "latency_bounds", "acquisition_anchor", "effective_rates",
                     "closing_anchor", "shared_span", "quantized_events", "quantizer_certificates"):
            path = getattr(args, role)
            if path is not None:
                with path.open("rb") as stream:
                    optional[role + "_raw"] = stream.read(MAX_BYTES+1)
        result = audit(*entries, **optional)
    except (ValueError, OSError, RecursionError) as exc:
        print("invalid marker precedence input: " + str(exc), file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
