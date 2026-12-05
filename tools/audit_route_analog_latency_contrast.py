#!/usr/bin/env python3
"""Audit Y−X onset on a common clock after declared route-specific latency.

A synchronized digital trigger does not establish equal analog/filter group
delay. See NI's OEM explanation of "Delta-Sigma Devices Group Delay Skew":
https://www.ni.com/en/support/documentation/supplemental/10/synchronization-explained.html
This is a general counterexample, not evidence of a particular B1500A path.

Specify the route and configuration (including signal bandwidth and the edge
definition) exactly as frozen for observation and calibration. Input times are
in seconds; observed markers use one externally established clock. Assume a
fixed pure delay per exact key over the relevant signal class; distinct keys
have no declared joint restriction. A separately acquired held passive-edge
reference must have its entire implied delay interval inside the prespecified
support, with its marker and reference in the same named clock/epoch (not
necessarily the measurement clock/epoch). A pass is a consistency check, not
proof of constant delay, adequate
bandwidth coverage, valid observer, or independence of acquisition IDs.
For transient shape dependence, unvalidated hardware, or an unmatched
configuration, do not interpret the output as a physical onset contrast.

Optional per-marker witness declarations bind capture ID, reference event ID
and SHA-256 of the common reference-edge evidence. Equal clock names alone
are not a witness. --require-reference-event withholds unknown pairings;
contradicted declarations always withhold. The receipt pin binds bytes,
not the physical acquisition, clock, or existence of the cited edge evidence.
"""
import argparse
import hashlib
import json
import re
import sys

if __package__:
    from .audit_paired_current_dwell import number, unique_fields
else:
    from audit_paired_current_dwell import number, unique_fields

MAX_BYTES = 16000
MODEL = "DECLARED_FIXED_PURE_DELAY_PER_ROUTE_CONFIGURATION"


def fields(obj, names, optional=()):
    required = set(names.split())
    if type(obj) is not dict or not required <= obj.keys() <= required | set(optional):
        raise ValueError("invalid fields in latency receipt")


def identifier(s):
    if type(s) is not str or not s or len(s) > 256 or s != s.strip():
        raise ValueError("expected bounded exact identifier")
    return s


def key(obj):
    return identifier(obj["route_id"]), identifier(obj["configuration_id"])


def interval(a):
    if type(a) is not list or len(a) != 2:
        raise ValueError("expected two interval endpoints")
    lo, hi = map(number, a)
    if lo > hi:
        raise ValueError("reversed interval")
    return lo, hi


def sign(lo, hi):
    if lo > 0:
        return "Y_AFTER_X"
    if hi < 0:
        return "Y_BEFORE_X"
    if lo == hi == 0:
        return "TIED"
    return "UNRESOLVED"


def witness(marker, name):
    if name not in marker:
        return None
    value = marker[name]
    fields(value, "capture_id reference_event_id evidence_sha256")
    capture = identifier(value["capture_id"])
    event = identifier(value["reference_event_id"])
    sha = value["evidence_sha256"]
    if type(sha) is not str or not re.fullmatch(r"[a-f0-9]{64}", sha):
        raise ValueError("reference event requires a lowercase evidence SHA-256")
    return capture, event, sha


def pairing(a, b, expected_capture):
    if any(w is not None and w[0] != expected_capture for w in (a, b)):
        return "CONTRADICTED"
    if a is None or b is None:
        return "NOT_VERIFIED"
    return "DECLARED_MATCH" if a == b else "CONTRADICTED"


def audit(obj, *, require_reference_event=False):
    fields(obj, "model common_clock_id measurement_capture_id x y calibrations")
    if obj["model"] != MODEL:
        raise ValueError("fixed pure-delay model must be explicitly declared")
    clock = identifier(obj["common_clock_id"])
    capture_id = identifier(obj["measurement_capture_id"])
    seen = {capture_id}
    keys, observed, events = [], [], []
    for k in ("x", "y"):
        item = obj[k]
        fields(item, "route_id configuration_id clock_id observed_marker_s", ("reference_event",))
        if identifier(item["clock_id"]) != clock:
            raise ValueError("observations must share the declared digital clock")
        keys.append(key(item))
        observed.append(number(item["observed_marker_s"]))
        events.append(witness(item, "reference_event"))
    measurement_pairing = pairing(*events, capture_id)
    unavailable = (measurement_pairing == "CONTRADICTED" or
                   require_reference_event and measurement_pairing == "NOT_VERIFIED")
    delta = None if unavailable else observed[1] - observed[0]

    rows = obj["calibrations"]
    if type(rows) is not list or len(rows) > 32:
        raise ValueError("expected at most 32 calibration rows")
    cal = {}
    for row in rows:
        fields(row, "route_id configuration_id frozen_capture_id latency_s held")
        k = key(row)
        if k in cal:
            raise ValueError("duplicate route/configuration calibration")
        lo, hi = interval(row["latency_s"])
        if lo < 0:
            raise ValueError("declared latency must be nonnegative")
        held = row["held"]
        fields(held, "capture_id observed_clock_id reference_clock_id "
                     "observed_marker_s reference_marker_s",
               ("observed_reference_event", "reference_reference_event"))
        if identifier(held["observed_clock_id"]) != identifier(held["reference_clock_id"]):
            raise ValueError("held observed and reference markers must share one clock/epoch")
        for capture in (row["frozen_capture_id"], held["capture_id"]):
            capture = identifier(capture)
            if capture in seen:
                raise ValueError("calibration, held and measurement captures must be distinct")
            seen.add(capture)
        o = number(held["observed_marker_s"])
        ref_lo, ref_hi = interval(held["reference_marker_s"])
        hlo, hhi = o - ref_hi, o - ref_lo
        state = pairing(witness(held, "observed_reference_event"),
                        witness(held, "reference_reference_event"), held["capture_id"])
        cal[k] = (lo, hi, lo <= hlo and hhi <= hi, state)

    out = {"observed_y_minus_x_s": None if unavailable else str(delta),
           "observed_order": None if unavailable else sign(delta, delta),
           "measurement_reference_event": measurement_pairing,
           "held_reference_events": {},
           "conditional_y_minus_x_s": None, "conditional_order": None, "holds": []}
    if unavailable:
        out["holds"].append(["measurement", "REFERENCE_EVENT_" + measurement_pairing])
    for arm, k in zip(("x", "y"), keys):
        if k not in cal:
            out["holds"].append([arm, "UNMATCHED_ROUTE_CONFIGURATION"])
        else:
            state = cal[k][3]
            out["held_reference_events"][arm] = state
            if state == "CONTRADICTED" or require_reference_event and state == "NOT_VERIFIED":
                out["holds"].append([arm, "HELD_REFERENCE_EVENT_" + state])
            elif not cal[k][2]:
                out["holds"].append([arm, "HELD_EDGE_OUTSIDE_FROZEN_SUPPORT"])
    if out["holds"]:
        return out

    if keys[0] == keys[1]:
        lo = hi = delta
    else:
        xlo, xhi, _, _ = cal[keys[0]]
        ylo, yhi, _, _ = cal[keys[1]]
        lo, hi = delta + xlo - yhi, delta + xhi - ylo
    out["conditional_y_minus_x_s"] = [str(lo), str(hi)]
    out["conditional_order"] = sign(lo, hi)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sha256", required=True, help="independently pinned receipt SHA-256")
    parser.add_argument("--require-reference-event", action="store_true",
                        help="hold unless both measurement and every used held pair declare a matching event")
    args = parser.parse_args()
    try:
        raw = sys.stdin.buffer.read(MAX_BYTES + 1)
        if not raw or len(raw) > MAX_BYTES:
            raise ValueError("expected a bounded nonempty receipt")
        if not re.fullmatch(r"[a-f0-9]{64}", args.sha256) or (
                hashlib.sha256(raw).hexdigest() != args.sha256):
            raise ValueError("receipt SHA-256 does not match")
        out = audit(json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields),
                    require_reference_event=args.require_reference_event)
    except (ValueError, RecursionError) as exc:
        print(f"route latency contrast unavailable: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(out, sort_keys=True))
    return int(bool(out["holds"]))


if __name__ == "__main__":
    raise SystemExit(main())
