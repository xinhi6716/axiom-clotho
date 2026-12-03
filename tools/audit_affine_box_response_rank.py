#!/usr/bin/env python3
"""Exact selected 2×2 determinant range under affine calibration and box errors.

For a fixed shared offset, the determinant is multi-affine in the four
additive errors: each extremum has a box-corner witness. For each corner the
determinant is quadratic in the offset; evaluate endpoints and its vertex.
The closed parameter box is convex, so determinants along a segment joining
the extremizers attain every intermediate value, including zero when bracketed.
This assumes independently selectable errors, not independent random errors.
A conclusion applies only to the supplied minor and declared model.
"""
import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

if __package__:
    from .audit_affine_nuisance_response_rank import MAX_BYTES, _number, _pair, _unique
else:
    from audit_affine_nuisance_response_rank import MAX_BYTES, _number, _pair, _unique


def _ordered(pair):
    lo, hi = map(_number, _pair(pair))
    if lo > hi:
        raise ValueError("bounds must be ordered")
    return lo, hi


def _matrix(values):
    return [entry for row in _pair(values) for entry in _pair(row)]


def _det(coefficients, errors, x):
    a, b, c, d = [level + slope*x + e for (level, slope), e in zip(coefficients, errors)]
    return a*d - b*c


def audit(raw, expected_sha256):
    if not isinstance(raw, bytes) or len(raw) > MAX_BYTES:
        raise ValueError("expected bounded raw receipt bytes")
    digest = sha256(raw).hexdigest()
    if digest != expected_sha256:
        raise ValueError("receipt bytes do not match the external SHA-256")
    obj = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    if not isinstance(obj, dict) or obj.keys() != {"offset_bounds", "jacobian", "entry_error_bounds"}:
        raise ValueError("expected offset_bounds, jacobian and entry_error_bounds")
    lo, hi = _ordered(obj["offset_bounds"])
    coefs = [tuple(map(_number, _pair(entry))) for entry in _matrix(obj["jacobian"])]
    intervals = [_ordered(entry) for entry in _matrix(obj["entry_error_bounds"])]
    da, db, dc, dd = [slope for _, slope in coefs]
    quadratic = da*dd - db*dc

    # After fixing additive errors, only the constant and linear terms of the
    # corner determinant depend on that corner.
    low = high = None
    for errors in product(*(sorted(set(bounds)) for bounds in intervals)):
        a, b, c, d = [level+e for (level, _), e in zip(coefs, errors)]
        linear = a*dd+da*d-b*dc-db*c
        positions = {lo, hi}
        if quadratic:
            x = -linear/(2*quadratic)
            if lo <= x <= hi:
                positions.add(x)
        for x in sorted(positions):
            row = (_det(coefs, errors, x), x, errors)
            if low is None or row < low:
                low = row
            if high is None or row > high:
                high = row

    def witness(row):
        value, x, errors = row
        er = list(map(str, errors))
        return {"offset": str(x), "entry_errors": [er[:2], er[2:]], "determinant": str(value)}

    fits = low[0] <= 0 <= high[0]
    evidence = None
    if fits:
        zero_corner = low if low[0] == 0 else high if high[0] == 0 else None
        if zero_corner is not None:
            evidence = {"kind": "EXACT_RATIONAL_CONFIGURATION", "configuration": witness(zero_corner)}
        else:
            evidence = {"kind": "ATTAINED_BY_CONTINUOUS_SEGMENT_BETWEEN_EXTREMA"}

    return {
        "scope": "PINNED_2X2_MINOR_SHARED_AFFINE_OFFSET_WITH_DECLARED_CARTESIAN_ENTRY_ERRORS",
        "receipt_sha256": digest,
        "determinant_bounds": [str(low[0]), str(high[0])],
        "extrema_witnesses": {"minimum": witness(low), "maximum": witness(high)},
        "zero_level_feasible": fits,
        "zero_evidence": evidence,
        "decision": "COMPATIBLE_RANK_AT_MOST_ONE" if fits else "EXCLUDED_RANK_AT_MOST_ONE",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--expected-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        with args.receipt.open("rb") as stream:
            result = audit(stream.read(MAX_BYTES+1), args.expected_sha256)
    except (OSError, ValueError, RecursionError) as exc:
        parser.exit(2, f"affine box response rank unavailable: {exc}\n")
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
