#!/usr/bin/env python3
"""Certify an enclosure of minimax minor violation at one shared affine offset.

Caller is responsible for commensurate minor scaling. Bounds use exact rational
arithmetic, not a claim about physical rank or an exact minimizer. Over one cell,
max_i min_cell |p_i| <= min_cell max_i |p_i|. A single shared grid point
supplies an attainable upper bound. Finer nested meshes can only improve bounds.
"""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

if __package__:
    from .audit_affine_nuisance_response_rank import _number, _unique
    from .audit_common_affine_response_rank import MAX_BYTES, audit as rank_audit
else:
    from audit_affine_nuisance_response_rank import _number, _unique
    from audit_common_affine_response_rank import MAX_BYTES, audit as rank_audit

MAX_CELLS = 256


def _value(p, x):
    return (p[2]*x+p[1])*x+p[0]


def _abs_min(p, a, b):
    ys = [_value(p, a), _value(p, b)]
    if p[2]:
        v = -p[1]/(2*p[2])
        if a < v < b:
            ys.append(_value(p, v))
    lo, hi = min(ys), max(ys)
    return Fraction(0) if lo <= 0 <= hi else min(abs(lo), abs(hi))


def audit(raw, expected_sha256):
    if not isinstance(raw, bytes) or len(raw) > MAX_BYTES:
        raise ValueError("expected bounded raw receipt")
    digest = sha256(raw).hexdigest()
    if digest != expected_sha256:
        raise ValueError("receipt bytes do not match the external SHA-256")
    obj = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    if not isinstance(obj, dict) or obj.keys() != {"jacobian", "offset_bounds", "cells", "tolerance"}:
        raise ValueError("expected jacobian, offset_bounds, cells and tolerance")
    cells = obj["cells"]
    if type(cells) is not int or not 1 <= cells <= MAX_CELLS:
        raise ValueError("cells must be a bounded positive integer")
    tolerance = _number(obj["tolerance"])
    if tolerance < 0:
        raise ValueError("tolerance must be nonnegative")
    rank_raw = json.dumps({k: obj[k] for k in ("jacobian", "offset_bounds")},
                          separators=(",", ":")).encode("ascii")
    rank = rank_audit(rank_raw, sha256(rank_raw).hexdigest())
    lo, hi = map(Fraction, rank["offset_bounds"])
    grid = [lo + (hi-lo)*Fraction(i, cells) for i in range(cells+1)]
    polys = [tuple(map(Fraction, m["coefficients"])) for m in rank["minors"]]
    lower, lower_cell = min((max(_abs_min(p, a, b) for p in polys), i)
                            for i, (a, b) in enumerate(zip(grid, grid[1:])))
    upper, witness = min((max(abs(_value(p, x)) for p in polys), x) for x in grid)
    if lower > tolerance:
        decision = "CERTIFIED_ALL_OFFSETS_EXCEED_TOLERANCE"
    elif upper <= tolerance:
        decision = "WITNESS_WITHIN_TOLERANCE"
    else:
        decision = "UNRESOLVED_AT_DECLARED_MESH"
    return {"scope": "PINNED_SHARED_AFFINE_MINIMAX_ABSOLUTE_MINOR_ENCLOSURE_NO_RESIDUALS",
            "receipt_sha256": digest, "shape": rank["shape"], "cells": cells,
            "tolerance": str(tolerance), "minimum_lower": str(lower), "minimum_upper": str(upper),
            "bound_gap": str(upper-lower),
            "lower_bound_cell": [str(x) for x in grid[lower_cell:lower_cell+2]],
            "upper_witness_offset": str(witness), "decision": decision}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--expected-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        with args.receipt.open("rb") as stream:
            out = audit(stream.read(MAX_BYTES+1), args.expected_sha256)
    except (OSError, ValueError, RecursionError) as exc:
        parser.exit(2, f"affine minor violation unavailable: {exc}\n")
    print(json.dumps(out, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
