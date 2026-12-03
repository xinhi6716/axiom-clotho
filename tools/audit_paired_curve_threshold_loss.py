#!/usr/bin/env python3
"""Exact difference in frozen held-curve tolerance misses (B minus A).

A row is acceptable when its absolute error is at or below its pinned
tolerance. Both recipes use one shared scalar calibration displacement.
The input pin covers matched residuals, loadings, tolerances and closed
support bands. No fitting, physical certification or model selection.
"""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

if __package__:
    from .audit_paired_curve_quadratic_margin import (
        MAX_BYTES, MAX_ROWS, ROW_ID, _bands, _fields, decimal, unique_pairs,
    )
else:
    from audit_paired_curve_quadratic_margin import (
        MAX_BYTES, MAX_ROWS, ROW_ID, _bands, _fields, decimal, unique_pairs,
    )


def _margin_events(rows):
    if type(rows) is not dict or not 1 <= len(rows) <= MAX_ROWS:
        raise ValueError("expected bounded nonempty matched rows")
    # misses_B - misses_A equals passes_A - passes_B.
    constant = 0
    events = defaultdict(lambda: [0, 0])
    for row_id, row in rows.items():
        if ROW_ID.fullmatch(row_id) is None:
            raise ValueError("invalid matched row identifier")
        _fields(row, {"tolerance", "residual_a", "loading_a", "residual_b", "loading_b"})
        tolerance = decimal(row["tolerance"])
        if tolerance < 0:
            raise ValueError("row tolerance must be nonnegative")
        for recipe, sign in (("a", 1), ("b", -1)):
            residual, loading = map(decimal, (row["residual_"+recipe], row["loading_"+recipe]))
            if loading == 0:
                if abs(residual) <= tolerance:
                    constant += sign
                continue
            left, right = sorted(((-tolerance-residual)/loading, (tolerance-residual)/loading))
            events[left][0] += sign
            events[right][1] += sign
    return constant, events


def audit(raw_bytes, expected_sha256):
    if type(raw_bytes) is not bytes or not 0 < len(raw_bytes) <= MAX_BYTES:
        raise ValueError("receipt must be nonempty bounded bytes")
    pin = sha256(raw_bytes).hexdigest()
    if pin != expected_sha256:
        raise ValueError("receipt SHA-256 differs from external pin")
    receipt = json.loads(raw_bytes.decode("utf-8"), object_pairs_hook=unique_pairs)
    _fields(receipt, {"support", "rows"})
    bands = _bands(receipt["support"])
    margin_left_cell, events = _margin_events(receipt["rows"])
    for lo, hi in bands:
        events[lo]
        events[hi]
    points = sorted(events)
    band_idx = 0
    witnesses = {}
    for i, point in enumerate(points):
        while band_idx < len(bands) and bands[band_idx][1] < point:
            band_idx += 1
        if band_idx == len(bands):
            break
        lo, hi = bands[band_idx]
        starts, ends = events[point]
        margin_at_point = margin_left_cell + starts
        margin_left_cell = margin_at_point - ends
        if not lo <= point <= hi:
            continue
        witnesses.setdefault(margin_at_point, (point, "CLOSED_POINT"))
        if point < hi:
            next_point = points[i+1]  # hi is itself in the event list
            witnesses.setdefault(margin_left_cell, ((point+next_point)/2, "OPEN_CELL"))
    attained = sorted(witnesses)
    return {
        "scope": "FROZEN_PAIRED_TOLERANCE_MISS_COUNT_SHARED_DISPLACEMENT_NO_FIT",
        "sha256": pin, "fits_performed": 0, "rows": len(receipt["rows"]),
        "attained_margins": attained,
        "witnesses": [{"margin": k, "displacement": str(witnesses[k][0]),
                       "cell_kind": witnesses[k][1]} for k in attained],
        "possible": {"a_strictly_lower": attained[-1] > 0, "b_strictly_lower": attained[0] < 0,
                     "tie": 0 in witnesses},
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
        print(f"paired curve tolerance miss audit unavailable: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
