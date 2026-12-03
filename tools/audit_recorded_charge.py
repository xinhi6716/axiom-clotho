#!/usr/bin/env python3
"""Integrate signed and absolute current on a recorded time polygon, not a charge meter."""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import sys

if __package__:
    from .audit_weighted_mean_power import decimal, unique_pairs
else:
    from audit_weighted_mean_power import decimal, unique_pairs


def audit(receipt):
    required = "ordered_time_current_samples"
    cap = "max_polygon_absolute_charge_c"
    if not isinstance(receipt, dict) or not {required} <= receipt.keys() <= {required, cap}:
        raise ValueError("unexpected current-time receipt fields")
    raw = receipt[required]
    if not isinstance(raw, list) or not 2 <= len(raw) <= 10_000:
        raise ValueError("provide 2–10000 ordered [time_s, current_a] samples")
    rows = []
    for row in raw:
        if not isinstance(row, list) or len(row) != 2:
            raise ValueError("expected [time_s, current_a]")
        rows.append(tuple(map(decimal, row)))
    signed = absolute = Fraction(0)
    crossings = 0
    for (t0, i0), (t1, i1) in zip(rows, rows[1:]):
        dt = t1 - t0
        if dt <= 0:
            raise ValueError("timestamps must be strictly increasing in recorded order")
        signed += dt * (i0 + i1) / 2
        a, b = abs(i0), abs(i1)
        if i0 * i1 < 0:
            # The interpolant crosses zero at a/(a+b). Sum the two triangular areas.
            absolute += dt * (a*a + b*b) / (2 * (a + b))
            crossings += 1
        else:
            absolute += dt * (a + b) / 2
    result = {
        "signed_polygon_charge_c": str(signed),
        "absolute_polygon_charge_c": str(absolute),
        "positive_polygon_charge_c": str((absolute + signed) / 2),
        "negative_polygon_charge_magnitude_c": str((absolute - signed) / 2),
        "interior_zero_crossings": crossings,
        "ordered_segment_count": len(rows)-1,
        "scope": "PIECEWISE_LINEAR_INTERPOLANT_NOT_PHYSICAL_CHARGE_BOUND",
        "status": "POLYGON_ONLY",
    }
    if cap in receipt:
        limit = decimal(receipt[cap])
        if limit < 0:
            raise ValueError("absolute polygon charge cap must be nonnegative")
        result[cap] = str(limit)
        result["status"] = "POLYGON_WITHIN_CAP" if absolute <= limit else "POLYGON_EXCEEDS_CAP"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    try:
        with args.receipt.open("rb") as stream:
            raw = stream.read(1_800_001)
        if len(raw) > 1_800_000:
            raise ValueError("oversized current-time receipt")
        data = audit(json.loads(raw, object_pairs_hook=unique_pairs))
    except (OSError, ValueError, RecursionError) as exc:
        print(f"invalid current-time receipt: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(data, sort_keys=True))
    return int(data["status"] == "POLYGON_EXCEEDS_CAP")


if __name__ == "__main__":
    raise SystemExit(main())
