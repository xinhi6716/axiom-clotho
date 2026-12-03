#!/usr/bin/env python3
"""Exact signed area of an explicitly closed, ordered polygon in V–I space."""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import re
import sys


def _si_decimal(value):
    if not isinstance(value, str) or len(value) > 64 or not re.fullmatch(r"-?[0-9]+(?:\.[0-9]+)?", value):
        raise ValueError("each V and I must be a plain exact decimal string in SI units")
    return Fraction(value)


def _unique(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def audit(payload):
    """No sorting, bridging of missing samples, or implicit closing segment."""
    if not isinstance(payload, dict) or set(payload) != {"ordered_vi_samples"}:
        raise ValueError("receipt must contain only ordered_vi_samples")
    rows = payload["ordered_vi_samples"]
    if not isinstance(rows, list) or not 4 <= len(rows) <= 10_000:
        raise ValueError("provide 4–10000 ordered samples including repeated closing sample")
    samples = []
    for row in rows:
        if not isinstance(row, list) or len(row) != 2:
            raise ValueError("each sample must be [voltage_v, current_a]")
        samples.append(tuple(map(_si_decimal, row)))
    if samples[0] != samples[-1]:
        raise ValueError("recorded path is open; neither endpoint may be silently joined")
    # Trapezoidal integral is exact for the polygon, not for unknown behavior between samples.
    segments = [(v1-v0)*(i0+i1)/2 for (v0,i0), (v1,i1) in zip(samples, samples[1:])]
    value = sum(segments)
    return {
        "signed_integral_i_dv_v_a": str(value),
        "absolute_net_integral_v_a": str(abs(value)),
        "net_orientation": "CLOCKWISE" if value > 0 else "COUNTERCLOCKWISE" if value < 0 else "ZERO",
        "ordered_segment_count": len(segments),
        "scope": "PIECEWISE_LINEAR_CLOSED_PATH_NOT_DISSIPATED_ENERGY",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    try:
        with args.receipt.open("rb") as handle:
            raw = handle.read(1_500_001)
        if len(raw) > 1_500_000:
            raise ValueError("oversized receipt")
        result = audit(json.loads(raw, object_pairs_hook=_unique))
    except (OSError, ValueError, RecursionError) as exc:
        print(f"invalid I–V polygon receipt: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
