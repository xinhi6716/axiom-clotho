#!/usr/bin/env python3
"""Test rank at most one for a full affine Jacobian at one shared offset.

All order-two minors must vanish simultaneously. Their common zeros are
exactly the zeros of the polynomial GCD over Q, except that all-zero minors
leave the entire interval feasible. A single minor vanishing somewhere
does not suffice. No independent residuals or physical state inference.
"""
import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

if __package__:
    from .audit_affine_nuisance_response_rank import _number, _pair, _unique
else:
    from audit_affine_nuisance_response_rank import _number, _pair, _unique

MAX_BYTES = 32768
MAX_DIMENSION = 6


def trim(p):
    p = list(p)
    while p and not p[-1]:
        p.pop()
    return tuple(p)


def gcd(a, b):
    """Euclid over rational polynomials in ascending coefficient order."""
    while b:
        r = list(a)
        while r and len(r) >= len(b):
            shift = len(r) - len(b)
            scale = r[-1] / b[-1]
            for j, c in enumerate(b, shift):
                r[j] -= scale*c
            r = list(trim(r))
        a, b = b, tuple(r)
    return tuple(v/a[-1] for v in a) if a else ()


def minor(a, b, c, d):
    return (a[0]*d[0]-b[0]*c[0],
            a[0]*d[1]+a[1]*d[0]-b[0]*c[1]-b[1]*c[0],
            a[1]*d[1]-b[1]*c[1])


def root_witness(p, lo, hi):
    if not p:
        return {"kind": "ALL_OFFSETS"}
    if len(p) == 1:
        return None
    if len(p) == 2:
        x = -p[0]/p[1]
        return {"kind": "EXACT_RATIONAL_OFFSET", "offset": str(x)} if lo <= x <= hi else None
    c, b, a = p
    v = -b/(2*a)
    xs = sorted({lo, hi} | ({v} if lo <= v <= hi else set()))
    ys = [(a*x+b)*x+c for x in xs]
    for x, y in zip(xs, ys):
        if not y:
            return {"kind": "EXACT_RATIONAL_OFFSET", "offset": str(x)}
    for x, xp, y, yp in zip(xs, xs[1:], ys, ys[1:]):
        if y*yp < 0:
            return {"kind": "SIGN_CHANGE_BRACKET",
                    "offset_bracket": [str(x), str(xp)],
                    "polynomial_values": [str(y), str(yp)]}
    return None


def audit(raw, expected_sha256):
    if not isinstance(raw, bytes) or len(raw) > MAX_BYTES:
        raise ValueError("expected bounded raw receipt bytes")
    digest = sha256(raw).hexdigest()
    if digest != expected_sha256:
        raise ValueError("receipt bytes do not match the external SHA-256")
    obj = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    if not isinstance(obj, dict) or obj.keys() != {"jacobian", "offset_bounds"}:
        raise ValueError("expected exactly jacobian and offset_bounds")
    lo, hi = map(_number, _pair(obj["offset_bounds"]))
    if lo > hi:
        raise ValueError("offset bounds are reversed")
    data = obj["jacobian"]
    if not isinstance(data, list) or not 2 <= len(data) <= MAX_DIMENSION or not isinstance(data[0], list):
        raise ValueError("expected a bounded rectangular Jacobian")
    cols = len(data[0])
    if not 2 <= cols <= MAX_DIMENSION or any(not isinstance(r, list) or len(r) != cols for r in data):
        raise ValueError("expected a bounded rectangular Jacobian")
    data = [[tuple(map(_number, _pair(x))) for x in row] for row in data]
    rows = len(data)
    polys = []
    common = ()
    per_minor = True
    for i, j in combinations(range(rows), 2):
        for k, n in combinations(range(cols), 2):
            p = minor(data[i][k], data[i][n], data[j][k], data[j][n])
            common = gcd(common, trim(p))
            w = root_witness(trim(p), lo, hi)
            per_minor &= w is not None
            polys.append({"rows": [i,j], "columns": [k,n], "coefficients": list(map(str,p)),
                          "individual_zero_evidence": w})
    w = root_witness(common, lo, hi)
    return {"scope": "PINNED_FULL_AFFINE_JACOBIAN_ONE_SHARED_CALIBRATION_NO_RESIDUALS",
            "receipt_sha256": digest, "offset_bounds": [str(lo),str(hi)],
            "shape": [rows, cols], "minors": polys,
            "common_polynomial": list(map(str, common)),
            "individual_zero_feasible_for_every_minor": per_minor,
            "shared_zero_evidence": w,
            "decision": "COMPATIBLE_RANK_AT_MOST_ONE" if w else "EXCLUDED_RANK_AT_MOST_ONE"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--expected-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        with args.receipt.open("rb") as stream:
            out = audit(stream.read(MAX_BYTES+1), args.expected_sha256)
    except (OSError, ValueError, RecursionError) as exc:
        parser.exit(2, f"common affine response rank unavailable: {exc}\n")
    print(json.dumps(out, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
