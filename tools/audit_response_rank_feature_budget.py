#!/usr/bin/env python3
"""Maximum exact rank-one consensus of bounded two-perturbation responses.

Enumerate closed slope-interval events and separately test the vertical
direction. A declared whole-feature fault budget is deterministic: it is not
a confidence level, a tool for choosing a preferred subset, or evidence of
physical state count. Conflicting step bounds produce HOLD, never a free drop.
"""
from fractions import Fraction
import json
import sys

if __package__:
    from .audit_joint_response_rank import _nonnegative_bounds, solve_boxes
    from .audit_multi_response_rank import MAX_BYTES, audit as audit_minors, unique_fields
else:
    from audit_joint_response_rank import _nonnegative_bounds, solve_boxes
    from audit_multi_response_rank import MAX_BYTES, audit as audit_minors, unique_fields


def _best_nonnegative(intervals):
    """At closed endpoints, count starts, take the maximum, then count ends."""
    events = {}
    for lo, hi in intervals.values():
        events.setdefault(lo, [0, 0])[0] += 1
        if hi is not None:
            events.setdefault(hi, [0, 0])[1] += 1
    count, best, at = 0, 0, Fraction(0)
    for point, (starts, ends) in sorted(events.items()):
        count += starts
        if count > best:
            best, at = count, point
        count -= ends
    return tuple(i for i, (lo, hi) in intervals.items()
                 if lo <= at and (hi is None or at <= hi))


def max_consensus(rows):
    """Return retained indices and a feasible matrix witness (for nonempty boxes)."""
    candidates = []
    for sign in (1, -1):
        intervals = {i: bounds for i, row in enumerate(rows)
                     if (bounds := _nonnegative_bounds((row,), sign)) is not None}
        candidates.append(_best_nonnegative(intervals))
    candidates.append(tuple(i for i, ((a, b), _) in enumerate(rows) if a <= 0 <= b))
    # Deterministic ties: first nonnegative, then nonpositive, then vertical.
    retained = max(candidates, key=len)
    _, witness = solve_boxes([rows[i] for i in retained])
    return retained, witness


def audit(receipt):
    if not isinstance(receipt, dict) or receipt.keys() != {
            "feature_ids", "axes", "feature_drop_budget"}:
        raise ValueError("expected feature_ids, axes, and a declared feature_drop_budget")
    screen = audit_minors({key: receipt[key] for key in ("feature_ids", "axes")})
    ids = screen["feature_ids"]
    budget = receipt["feature_drop_budget"]
    if type(budget) is not int or not 0 <= budget <= len(ids) - 2:
        raise ValueError("feature_drop_budget must be an integer leaving at least two features")
    entries = screen["jacobian_entry_intervals"]
    result = {
        "scope": "LOCAL_DETERMINISTIC_SCALAR_WITH_DECLARED_WHOLE_FEATURE_FAULT_BUDGET",
        "feature_ids": ids,
        "feature_drop_budget": budget,
        "jacobian_entry_intervals": entries,
        "inconsistent_entries": screen["inconsistent_entries"],
        "decision": "HOLD_INCONSISTENT_ENTRY_BOUNDS",
        "minimum_feature_drops": None,
        "witness": None,
    }
    if entries is None:
        return result
    rows = [tuple(tuple(map(Fraction, interval)) for interval in entries[key]) for key in ids]
    retained, (kind, slope, points) = max_consensus(rows)
    drops = len(ids) - len(retained)
    result.update(
        decision=("EXCLUDED_RANK_AT_MOST_ONE_UNDER_FEATURE_BUDGET" if drops > budget
                  else "RANK_AT_MOST_ONE_COMPATIBLE_UNDER_FEATURE_BUDGET"),
        minimum_feature_drops=drops,
        witness={
            "kind": kind,
            "slope": None if slope is None else str(slope),
            "retained_feature_ids": [ids[i] for i in retained],
            "omitted_feature_ids": [key for i, key in enumerate(ids) if i not in retained],
            "jacobian_rows": {ids[i]: list(map(str, point))
                              for i, point in zip(retained, points)},
        },
    )
    return result


def main():
    try:
        raw = sys.stdin.buffer.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise ValueError("receipt exceeds byte limit")
        result = audit(json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields))
    except (ValueError, RecursionError) as error:
        print(f"response rank feature budget unavailable: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return int(result["decision"] == "HOLD_INCONSISTENT_ENTRY_BOUNDS")


if __name__ == "__main__":
    raise SystemExit(main())
