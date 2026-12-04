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
nor these labels certify settling, clock bounds, or complete acquisition.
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


def audit(payload):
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
    if left == right or type(events) is not list or not 1 <= len(events) <= MAX_EVENTS:
        raise ValueError("expected a positive-width attained plateau and bounded nonempty events")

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

    status = "FAIL" if low > high else "PASS" if (low, high) == (dlo, dhi) else "CONTINGENT"
    return {
        "scope": "COMPLETE_APERTURE_CONTAINMENT_CONDITIONAL_ON_DECLARED_ATTAINED_PLATEAU",
        "status": status,
        "time_role": role,
        "attained_plateau_s": _pair(left, right),
        "common_offset_s": _pair(dlo, dhi),
        "feasible_common_offset_s": _pair(low, high),
        "limiting_events": {"lower": low_source, "upper": high_source},
        "events": reports,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--expected-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        with args.receipt.open("rb") as f:
            raw = f.read(MAX_BYTES + 1)
        pin = sha256(raw).hexdigest()
        if not 0 < len(raw) <= MAX_BYTES or pin != args.expected_sha256:
            raise ValueError("missing, oversized or unpinned aperture receipt")
        result = audit(json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields))
    except (OSError, ValueError, RecursionError) as exc:
        parser.exit(2, f"WGFMU aperture audit HOLD: {exc}\n")
    print(json.dumps({**result, "receipt_sha256": pin}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
