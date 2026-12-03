#!/usr/bin/env python3
"""Joint exact rank-one feasibility for two-perturbation derivative boxes.

Use the same finite-difference and endpoint bounds as the multi-response
minor screen. Each response row must meet one shared line through the
origin. Compatibility is algebraic, not evidence of a physical scalar model.
Exclusion is conditional on the declared simultaneous entry bounds and the
smooth deterministic scalar model with one common achieved future protocol.
"""
from fractions import Fraction
import json
import sys

if __package__:
    from .audit_multi_response_rank import MAX_BYTES, audit as audit_minors, unique_fields
else:
    from audit_multi_response_rank import MAX_BYTES, audit as audit_minors, unique_fields


def _nonnegative_bounds(rows, sign):
    """Closed interval of slope magnitudes, or None for infeasible."""
    lo, hi = Fraction(0), None
    for (a, b), (c, d) in rows:
        if sign < 0:
            a, b = -b, -a
        # If k >= 0, [ka,kb] must intersect [c,d].
        for lhs, rhs in ((a, d), (-b, -c)):
            if lhs > 0:
                value = rhs / lhs
                hi = value if hi is None else min(hi, value)
            elif lhs < 0:
                lo = max(lo, rhs / lhs)
            elif rhs < 0:
                return None
        if hi is not None and lo > hi:
            return None
    return lo, hi


def solve_boxes(rows):
    """Return feasible direction ranges and one matrix witness, if any."""
    positive = _nonnegative_bounds(rows, 1)
    negative = _nonnegative_bounds(rows, -1)
    vertical = all(a <= 0 <= b for (a, b), _ in rows)

    def show(bounds):
        if bounds is None:
            return None
        lo, hi = bounds
        return [str(lo), str(hi) if hi is not None else None]

    branches = {
        "nonnegative_slope": show(positive),
        "nonpositive_slope_magnitude": show(negative),
        "vertical": vertical,
    }
    zero = Fraction(0)
    if all(a <= 0 <= b and c <= 0 <= d for (a, b), (c, d) in rows):
        return branches, ("zero_matrix", None, [(zero, zero) for _ in rows])
    if positive is None and negative is None:
        if not vertical:
            return branches, None
        return branches, ("vertical", None, [(zero, c) for _, (c, _) in rows])
    k = positive[0] if positive is not None else -negative[0]
    witness = []
    for (a, b), (c, d) in rows:
        if k == 0:
            x = a
        else:
            x = max(a, min(c / k, d / k))
        witness.append((x, k * x))
    return branches, ("finite_slope", k, witness)


def audit(receipt):
    screen = audit_minors(receipt)
    result = {
        "scope": "JOINT_LOCAL_DETERMINISTIC_SCALAR_CONDITIONAL_ON_DECLARED_BOUNDS",
        "feature_ids": screen["feature_ids"],
        "minor_screen_decision": screen["decision"],
        "jacobian_entry_intervals": screen["jacobian_entry_intervals"],
        "inconsistent_entries": screen["inconsistent_entries"],
        "direction_branches": None,
        "witness": None,
        "decision": "HOLD_INCONSISTENT_ENTRY_BOUNDS",
    }
    if screen["jacobian_entry_intervals"] is None:
        return result
    ids = screen["feature_ids"]
    rows = [tuple(tuple(map(Fraction, interval)) for interval in
                  screen["jacobian_entry_intervals"][key]) for key in ids]
    branches, witness = solve_boxes(rows)
    result["direction_branches"] = branches
    if witness is None:
        result["decision"] = "EXCLUDED_RANK_AT_MOST_ONE_IN_DECLARED_BOX"
    else:
        kind, slope, points = witness
        result["decision"] = "RANK_AT_MOST_ONE_COMPATIBLE_IN_DECLARED_BOX"
        result["witness"] = {
            "kind": kind,
            "slope": None if slope is None else str(slope),
            "jacobian_rows": {key: list(map(str, point)) for key, point in zip(ids, points)},
        }
    return result


def main():
    try:
        raw = sys.stdin.buffer.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise ValueError("receipt exceeds byte limit")
        result = audit(json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields))
    except (ValueError, RecursionError) as error:
        print(f"joint response rank audit unavailable: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return int(result["decision"] == "HOLD_INCONSISTENT_ENTRY_BOUNDS")


if __name__ == "__main__":
    raise SystemExit(main())
