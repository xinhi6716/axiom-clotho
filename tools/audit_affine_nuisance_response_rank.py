#!/usr/bin/env python3
"""Exact 2x2 response-rank audit with one shared affine calibration offset.

The determinant is a quadratic: the extrema on a closed bounded interval
occur at its endpoints or its stationary point. Continuity then makes zero
attainable exactly when it lies in that range. There are no independent
per-entry errors in this model. A rank result is conditional on the supplied
Jacobian representation and offset bounds, not a physical state count.
"""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

MAX_BYTES = 32_768
EXACT = re.compile(r"-?[0-9]+(?:\.[0-9]+|/[1-9][0-9]*)?")


def _number(s):
    if not isinstance(s, str) or len(s) > 80 or EXACT.fullmatch(s) is None:
        raise ValueError("use bounded exact rational strings")
    return Fraction(s)


def _pair(value):
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError("expected exactly two entries")
    return value


def _unique(pairs):
    obj = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError("duplicate JSON field")
        obj[k] = v
    return obj


def audit(raw, expected_sha256):
    if not isinstance(raw, bytes) or len(raw) > MAX_BYTES:
        raise ValueError("expected bounded raw receipt bytes")
    digest = sha256(raw).hexdigest()
    if digest != expected_sha256:
        raise ValueError("receipt bytes do not match the external SHA-256")
    obj = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    if not isinstance(obj, dict) or obj.keys() != {"offset_bounds", "jacobian"}:
        raise ValueError("expected exactly offset_bounds and jacobian")
    lo, hi = map(_number, _pair(obj["offset_bounds"]))
    if lo > hi:
        raise ValueError("offset bounds are reversed")
    (a, b), (c, d) = map(_pair, _pair(obj["jacobian"]))
    (a0, a1), (b0, b1), (c0, c1), (d0, d1) = [
        tuple(map(_number, _pair(q))) for q in (a, b, c, d)
    ]
    p0 = a0*d0 - b0*c0
    p1 = a0*d1 + a1*d0 - b0*c1 - b1*c0
    p2 = a1*d1 - b1*c1
    candidates = {lo, hi}
    if p2:
        vertex = -p1 / (2*p2)
        if lo <= vertex <= hi:
            candidates.add(vertex)
    points = [(x, (p2*x+p1)*x+p0) for x in sorted(candidates)]
    where_min, vmin = min(points, key=lambda item: item[1])
    where_max, vmax = max(points, key=lambda item: item[1])
    feasible = vmin <= 0 <= vmax
    exact_zero = next((x for x, y in points if y == 0), None)
    # Opposite signs at the endpoints of this bracket certify an attained
    # root without pretending the root itself is necessarily rational.
    root_evidence = None
    if exact_zero is not None:
        root_evidence = {"kind": "EXACT_RATIONAL_OFFSET", "offset": str(exact_zero)}
    elif feasible:
        root_evidence = {"kind": "OPPOSITE_SIGNS_CONTINUITY",
                         "negative_at": str(where_min), "positive_at": str(where_max)}
    return {
        "scope": "RANK_TWO_BY_A_PINNED_2X2_MINOR_WITH_ONE_DECLARED_SHARED_AFFINE_OFFSET",
        "receipt_sha256": digest,
        "offset_bounds": [str(lo), str(hi)],
        "determinant_coefficients": list(map(str, (p0, p1, p2))),
        "determinant_bounds": list(map(str, (vmin, vmax))),
        "attaining_offsets": {"minimum": str(where_min), "maximum": str(where_max)},
        "zero_level_feasible": feasible,
        "zero_evidence": root_evidence,
        "decision": ("COMPATIBLE_RANK_AT_MOST_ONE" if feasible else "EXCLUDED_RANK_AT_MOST_ONE"),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--expected-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        with args.receipt.open("rb") as stream:
            raw = stream.read(MAX_BYTES+1)
        result = audit(raw, args.expected_sha256)
    except (OSError, ValueError, RecursionError) as exc:
        parser.exit(2, f"affine nuisance response rank unavailable: {exc}\n")
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
