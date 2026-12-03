#!/usr/bin/env python3
"""Audit every 2x2 minor of a declared K-feature, two-preparation Jacobian.

The deterministic scalar null under an identical future protocol has rank
at most one. Each preparation axis holds a distinct positive step ladder at
the same center. Each ladder level measures all predeclared features, named
by ID, with separate absolute endpoint errors and a third derivative bound.
The caller establishes feature selection, common protocol and bound validity.
Individual minor intervals containing zero do not imply a common rank-one
matrix exists, nor can this audit establish a microscopic state dimension.
"""
from itertools import combinations
import json
import re
import sys

if __package__:
    from .audit_local_response_rank import MAX_BITS, MAX_LEVELS, _entry, _products, exact, unique_fields
else:
    from audit_local_response_rank import MAX_BITS, MAX_LEVELS, _entry, _products, exact, unique_fields

MAX_BYTES = 262144
MAX_FEATURES = 16
ID = re.compile(r"[A-Za-z][A-Za-z0-9_.-]{0,47}\Z")


def _column(levels, ids):
    if not isinstance(levels, list) or not 1 <= len(levels) <= MAX_LEVELS:
        raise ValueError("require a bounded nonempty step ladder on each axis")
    seen = set()
    bounds = {}
    for level in levels:
        if not isinstance(level, dict) or level.keys() != {"h", "features"}:
            raise ValueError("invalid ladder level")
        h = exact(level["h"])
        if h <= 0 or h in seen:
            raise ValueError("steps must be positive and distinct within each axis")
        seen.add(h)
        features = level["features"]
        if not isinstance(features, dict) or features.keys() != set(ids):
            raise ValueError("every level must use the exact declared feature roster")
        for key in ids:
            lo, hi = _entry(features[key], h)
            if key in bounds:
                p, q = bounds[key]
                lo, hi = max(lo, p), min(hi, q)
            bounds[key] = (lo, hi)
    return bounds


def _format(bounds):
    if any(max(x.numerator.bit_length(), x.denominator.bit_length()) > MAX_BITS for x in bounds):
        raise ValueError("arithmetic budget exceeded")
    return list(map(str, bounds))


def audit(receipt):
    if not isinstance(receipt, dict) or receipt.keys() != {"feature_ids", "axes"}:
        raise ValueError("expected feature_ids and exactly two preparation axes")
    ids, axes = receipt["feature_ids"], receipt["axes"]
    if (not isinstance(ids, list) or not 3 <= len(ids) <= MAX_FEATURES
            or any(not isinstance(key, str) or not ID.fullmatch(key) for key in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("expected three to sixteen unique bounded feature IDs")
    if not isinstance(axes, list) or len(axes) != 2:
        raise ValueError("exactly two preparation axes required")
    first, second = (_column(levels, ids) for levels in axes)
    entries = {key: (first[key], second[key]) for key in ids}
    conflicts = [{"feature_id": key, "axis_index": j}
                 for key, row in entries.items() for j, (lo, hi) in enumerate(row)
                 if lo > hi]
    report = {
        "scope": "LOCAL_DETERMINISTIC_SCALAR_MULTI_RESPONSE_CONDITIONAL_ON_DECLARED_BOUNDS",
        "feature_ids": ids, "levels_per_axis": list(map(len, axes)),
        "inconsistent_entries": conflicts, "jacobian_entry_intervals": None,
        "minors": None, "decision": "HOLD_INCONSISTENT_ENTRY_BOUNDS",
    }
    if conflicts:
        return report
    minors = []
    for i, j in combinations(ids, 2):
        a, b = entries[i]
        c, d = entries[j]
        adlo, adhi = _products(a, d)
        bclo, bchi = _products(b, c)
        lo, hi = adlo - bchi, adhi - bclo
        minors.append({"feature_pair": [i, j], "determinant_interval": _format((lo, hi)),
                       "excludes_zero": lo > 0 or hi < 0})
    report.update(
        jacobian_entry_intervals={key: [_format(pair) for pair in row] for key, row in entries.items()},
        minors=minors,
        decision=("CERTIFIED_RANK_TWO" if any(x["excludes_zero"] for x in minors)
                  else "UNRESOLVED_ALL_MINORS_ADMIT_ZERO_INDIVIDUALLY"),
    )
    return report


def main():
    try:
        raw = sys.stdin.buffer.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise ValueError("receipt exceeds byte limit")
        result = audit(json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields))
    except (ValueError, RecursionError) as error:
        print(f"multi-response rank audit unavailable: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return int(result["decision"] == "HOLD_INCONSISTENT_ENTRY_BOUNDS")


if __name__ == "__main__":
    raise SystemExit(main())
