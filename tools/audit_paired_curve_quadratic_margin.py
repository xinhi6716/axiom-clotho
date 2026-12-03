#!/usr/bin/env python3
"""Audit exact weighted held-curve SSE margin B minus A, without fitting.

Each matched row declares two frozen signed residuals and their loadings on
the SAME scalar calibration displacement. The external receipt pin covers
all rows, weights and certified support bands. Positive margins favor A.
The procedure does not certify calibration, residual units, or fit quality.
"""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

if __package__:
    from .audit_weighted_mean_power import decimal, unique_pairs
else:
    from audit_weighted_mean_power import decimal, unique_pairs

MAX_BYTES = 2_000_000
MAX_ROWS = 4096
MAX_BANDS = 256
ROW_ID = re.compile(r"[A-Za-z0-9_.:-]{1,80}\Z")


def _fields(obj, keys):
    if type(obj) is not dict or obj.keys() != keys:
        raise ValueError("unexpected receipt fields")


def _bands(raw):
    if type(raw) is not list or not 1 <= len(raw) <= MAX_BANDS:
        raise ValueError("expected a bounded nonempty list of support bands")
    result = []
    for item in raw:
        if type(item) is not list or len(item) != 2:
            raise ValueError("each support band needs two closed endpoints")
        left, right = map(decimal, item)
        if left > right or (result and left <= result[-1][1]):
            raise ValueError("support bands must be sorted, disjoint and ordered")
        result.append((left, right))
    return result


def _coefficients(rows):
    if type(rows) is not dict or not 1 <= len(rows) <= MAX_ROWS:
        raise ValueError("expected bounded nonempty matched rows")
    ca = cb = cc = Fraction()
    for row_id, row in rows.items():
        if ROW_ID.fullmatch(row_id) is None:
            raise ValueError("invalid matched row identifier")
        _fields(row, {"weight", "residual_a", "loading_a", "residual_b", "loading_b"})
        w, a, u, b, v = (decimal(row[k]) for k in
                        ("weight", "residual_a", "loading_a", "residual_b", "loading_b"))
        if w <= 0:
            raise ValueError("matched row weights must be positive")
        ca += w * (v*v-u*u)
        cb += 2 * w * (b*v-a*u)
        cc += w * (b*b-a*a)
    return ca, cb, cc


def _union(intervals):
    """Closed range images can overlap even when their preimages are disjoint."""
    merged = []
    for lo, hi in sorted(intervals):
        if merged and lo <= merged[-1][1]:
            merged[-1] = merged[-1][0], max(merged[-1][1], hi)
        else:
            merged.append((lo, hi))
    return merged


def audit(raw_bytes, expected_sha256):
    if type(raw_bytes) is not bytes or not 0 < len(raw_bytes) <= MAX_BYTES:
        raise ValueError("receipt must be nonempty bounded bytes")
    pin = sha256(raw_bytes).hexdigest()
    if pin != expected_sha256:
        raise ValueError("receipt SHA-256 differs from external pin")
    receipt = json.loads(raw_bytes.decode("utf-8"), object_pairs_hook=unique_pairs)
    _fields(receipt, {"support", "rows"})
    bands = _bands(receipt["support"])
    a, b, c = _coefficients(receipt["rows"])
    vertex = -b/(2*a) if a else None

    def score(x):
        return (a*x+b)*x+c

    per_band = []
    minima = []
    maxima = []
    for l, r in bands:
        points = {l, r}
        if vertex is not None and l < vertex < r:
            points.add(vertex)
        low, xlo = min((score(x), x) for x in points)
        high, nxhi = max((score(x), -x) for x in points)
        minima.append((low, xlo))
        maxima.append((high, nxhi))
        per_band.append({"support": [str(l), str(r)], "margin": [str(low), str(high)],
                         "minimum_displacement": str(xlo), "maximum_displacement": str(-nxhi)})
    lo, xlo = min(minima)
    hi, nxhi = max(maxima)
    image = _union((lower, upper) for (lower, _), (upper, _) in zip(minima, maxima))
    return {
        "scope": "FROZEN_PAIRED_WEIGHTED_SSE_SHARED_DISPLACEMENT_NO_FIT",
        "sha256": pin, "fits_performed": 0, "rows": len(receipt["rows"]),
        "margin_polynomial": {"quadratic": str(a), "linear": str(b), "constant": str(c)},
        "margin_support": [[str(left), str(right)] for left, right in image],
        "per_band": per_band,
        "minimum": {"margin": str(lo), "displacement": str(xlo)},
        "maximum": {"margin": str(hi), "displacement": str(-nxhi)},
        "possible": {"a_strictly_lower": hi > 0, "b_strictly_lower": lo < 0,
                     "tie": any(left <= 0 <= right for left, right in image)},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--expected-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        with args.receipt.open("rb") as handle:
            raw = handle.read(MAX_BYTES+1)
        result = audit(raw, args.expected_sha256)
    except (OSError, ValueError, RecursionError) as exc:
        print(f"paired curve quadratic margin unavailable: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
