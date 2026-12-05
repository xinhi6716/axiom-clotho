#!/usr/bin/env python3
"""Check interval-valued feature availability against a pinned prediction plan.

Times are inclusive integer ticks in the same declared clock and reference
plane. The receipt contains no feature values or labels. This checks supplied
evidence, not timestamp authenticity or actual model input collection.
"""
import argparse
import json
from pathlib import Path
import sys

try:
    from .audit_benchmark_input_parity import IDENT, entries, fields, pinned, token
except ImportError:
    from audit_benchmark_input_parity import IDENT, entries, fields, pinned, token


def tick(value):
    if type(value) is not int or abs(value) > 2**63 - 1:
        raise ValueError("time must be a signed integer tick")
    return value


def audit(plan, receipt):
    fields(plan, {"clock", "cells"})
    fields(receipt, {"clock", "cells"})
    clock = token(plan["clock"], IDENT)
    if clock != token(receipt["clock"], IDENT):
        raise ValueError("no common declared timebase")

    def key(cell):
        return tuple(token(cell[k], IDENT) for k in ("origin_id", "feature_id"))

    expected = {}
    for cell in entries(plan["cells"]):
        fields(cell, {"origin_id", "feature_id", "origin_tick"})
        k = key(cell)
        if k in expected:
            raise ValueError("duplicate planned origin-feature cell")
        expected[k] = tick(cell["origin_tick"])
    seen = {}
    for cell in entries(receipt["cells"], 0):
        fields(cell, {"origin_id", "feature_id", "available"})
        k = key(cell)
        if k in seen:
            raise ValueError("duplicate availability receipt")
        interval = cell["available"]
        if interval is not None:
            if type(interval) is not list or len(interval) != 2:
                raise ValueError("availability must be null or a closed [lo,hi]")
            lo, hi = map(tick, interval)
            if lo > hi:
                raise ValueError("reversed availability interval")
            interval = lo, hi
        seen[k] = interval
    counts = dict.fromkeys(("AT_OR_BEFORE", "AFTER", "STRADDLES_ORIGIN", "UNKNOWN", "MISSING", "UNPLANNED"), 0)
    witnesses = []
    for k in sorted(expected.keys() | seen.keys()):
        stop, window = expected.get(k), seen.get(k)
        if k not in expected:
            reason = "UNPLANNED"
        elif k not in seen:
            reason = "MISSING"
        elif window is None:
            reason = "UNKNOWN"
        elif window[1] <= stop:
            reason = "AT_OR_BEFORE"
        elif window[0] > stop:
            reason = "AFTER"
        else:
            reason = "STRADDLES_ORIGIN"
        counts[reason] += 1
        if reason != "AT_OR_BEFORE":
            witnesses.append({"origin_id": k[0], "feature_id": k[1],
                              "origin_tick": stop, "available": window, "reason": reason})
    return {"status": "PASS" if not witnesses else "HOLD", "clock": clock,
            "scope": "DECLARED_AVAILABILITY_INTERVALS_NOT_ACTUAL_LOADER_ATTESTATION",
            "counts": counts, "witnesses": witnesses}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    p.add_argument("receipt", type=Path)
    p.add_argument("--plan-sha256", required=True)
    p.add_argument("--receipt-sha256", required=True)
    a = p.parse_args()
    try:
        report = audit(pinned(a.plan, a.plan_sha256), pinned(a.receipt, a.receipt_sha256))
    except (ValueError, OSError, RecursionError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps(report, sort_keys=True))
    return int(report["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
