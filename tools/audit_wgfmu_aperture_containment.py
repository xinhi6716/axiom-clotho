#!/usr/bin/env python3
"""Qualify complete WGFMU integration apertures against an attained plateau.

All inputs are exact seconds. The plateau is an externally established measured
terminal-voltage validity window, not the commanded pulse or its nominal edge.
The time role describes the reported event timestamp (START, CENTER, or END);
verify it for the producing instrument/export. The SAME additive unknown offset
relates each reported event time to the attained-window clock. The input offset
interval must be externally justified and predeclared; this tool does not fit it.

PASS means every offset in the declared interval places all observed apertures
inside the closed plateau. FAIL means no common offset can do so. CONTINGENT
means a proper subset is feasible and is not acceptance. Neither an aperture
nor these labels certify settling or clock bounds. Without an independent
roster a PASS is over observed events only. Supply --event-roster and its own
--expected-event-roster-sha256 for a separate {"event_ids":[...]} roster.
Missing or unexpected IDs produce HOLD (exit 2) with no containment result.
The roster describes expected labels, not native bytes or physical timing.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

if __package__:
    from .audit_paired_current_dwell import MAX_BYTES, budget, number, unique_fields
else:
    from audit_paired_current_dwell import MAX_BYTES, budget, number, unique_fields


ID = re.compile(r"[A-Za-z0-9_.:-]{1,80}\Z")
MAX_EVENTS = 4096
ROLES = {"START": 0, "CENTER": 1, "END": 2}


def _bound(obj, label):
    if type(obj) is not list or len(obj) != 2:
        raise ValueError(f"expected a closed {label} interval")
    lo, hi = map(number, obj)
    if lo > hi:
        raise ValueError(f"reversed {label} interval")
    return lo, hi


def _pair(lo, hi):
    return [str(lo), str(hi)] if lo <= hi else None


def _roster(payload):
    if type(payload) is not dict or payload.keys() != {"event_ids"}:
        raise ValueError("expected a separately pinned event_ids roster")
    names = payload["event_ids"]
    if (type(names) is not list or not 1 <= len(names) <= MAX_EVENTS or
            any(type(name) is not str or ID.fullmatch(name) is None for name in names) or
            len(set(names)) != len(names)):
        raise ValueError("invalid or repeated expected event ID")
    return set(names)


def audit(payload, *, expected_roster=None):
    """Return a certificate conditional on the supplied window and clock model."""
    if type(payload) is not dict or payload.keys() != {
        "time_role", "attained_plateau_s", "common_offset_s", "events"
    }:
        raise ValueError("expected time role, attained plateau, common offset and events")
    role = payload["time_role"]
    if type(role) is not str or role not in ROLES:
        raise ValueError("time_role must be an externally verified START, CENTER or END")
    left, right = _bound(payload["attained_plateau_s"], "attained plateau")
    dlo, dhi = _bound(payload["common_offset_s"], "common offset")
    events = payload["events"]
    expected = _roster(expected_roster) if expected_roster is not None else None
    minimum = int(expected is None)
    if left == right or type(events) is not list or not minimum <= len(events) <= MAX_EVENTS:
        raise ValueError("expected a positive-width attained plateau and bounded events")
    scope = "COMPLETE_APERTURE_CONTAINMENT_CONDITIONAL_ON_DECLARED_ATTAINED_PLATEAU"

    low, high = dlo, dhi
    low_source, high_source = None, None
    seen = set()
    reports = []
    for row in events:
        if type(row) is not dict or row.keys() != {"event_id", "time_s", "aperture_s"}:
            raise ValueError("expected event_id, time_s and aperture_s")
        name = row["event_id"]
        if type(name) is not str or ID.fullmatch(name) is None or name in seen:
            raise ValueError("invalid or repeated event ID")
        seen.add(name)
        stamp, duration = number(row["time_s"]), number(row["aperture_s"])
        if duration <= 0:
            raise ValueError("integration aperture must have positive duration")
        start = stamp - duration * ROLES[role] / 2
        end = start + duration
        # left <= start + delta and end + delta <= right.
        allow_lo, allow_hi = left - start, right - end
        outer_lo, outer_hi = start + dlo, end + dhi
        budget(start, end, allow_lo, allow_hi, outer_lo, outer_hi)
        if allow_lo > low:
            low, low_source = allow_lo, name
        if allow_hi < high:
            high, high_source = allow_hi, name
        reports.append({
            "event_id": name,
            "reported_aperture_s": _pair(start, end),
            "attained_clock_envelope_s": _pair(outer_lo, outer_hi),
            "allowed_offset_s": _pair(allow_lo, allow_hi),
            "feasible_offset_s": _pair(max(dlo, allow_lo), min(dhi, allow_hi)),
        })

    roster_check = {}
    if expected is not None:
        roster_check["event_roster"] = {
            "expected_count":len(expected), "observed_count":len(seen),
            "missing_event_ids":sorted(expected-seen), "unexpected_event_ids":sorted(seen-expected)}
        if seen != expected:
            return {"scope":scope, "status":"HOLD", "reason":"FROZEN_APERTURE_EVENT_ROSTER_MISMATCH",
                    **roster_check}
    status = "FAIL" if low > high else "PASS" if (low, high) == (dlo, dhi) else "CONTINGENT"
    return {
        "scope": scope,
        "status": status,
        "time_role": role,
        "attained_plateau_s": _pair(left, right),
        "common_offset_s": _pair(dlo, dhi),
        "feasible_common_offset_s": _pair(low, high),
        "limiting_events": {"lower": low_source, "upper": high_source},
        "events": reports,
        **roster_check,
    }


def _read_pinned(path, expected, label):
    with path.open("rb") as f:
        raw = f.read(MAX_BYTES + 1)
    if not 0 < len(raw) <= MAX_BYTES or sha256(raw).hexdigest() != expected:
        raise ValueError(f"missing, oversized or unpinned {label}")
    return json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--event-roster", type=Path)
    parser.add_argument("--expected-event-roster-sha256")
    args = parser.parse_args(argv)
    try:
        payload = _read_pinned(args.receipt, args.expected_sha256, "aperture receipt")
        roster = None
        pins = {"receipt_sha256":args.expected_sha256}
        if bool(args.event_roster) != bool(args.expected_event_roster_sha256):
            raise ValueError("event roster file and its external SHA-256 are required together")
        if args.event_roster:
            roster = _read_pinned(args.event_roster, args.expected_event_roster_sha256, "event roster")
            if roster is None:
                raise ValueError("expected a separately pinned event_ids roster")
            pins["event_roster_sha256"] = args.expected_event_roster_sha256
        result = audit(payload, expected_roster=roster)
    except (OSError, ValueError, RecursionError) as exc:
        parser.exit(2, f"WGFMU aperture audit HOLD: {exc}\n")
    print(json.dumps({**result, **pins}, sort_keys=True))
    return 2 if result["status"] == "HOLD" else 0



if __name__ == "__main__":
    raise SystemExit(main())
