#!/usr/bin/env python3
"""Exact signed current-band dwell of a time polygon, not measured exposure."""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import sys

if __package__:
    from .audit_weighted_mean_power import decimal, unique_pairs
else:
    from audit_weighted_mean_power import decimal, unique_pairs


def segment_fractions(i0, i1, low, high):
    """Partition elapsed time using a closed in-band interval."""
    minimum, maximum = sorted((i0, i1))
    if minimum == maximum:
        below = Fraction(int(minimum < low))
        above = Fraction(int(minimum > high))
    else:
        # Magnitude of the affine derivative is constant, so ratios of
        # current interval widths equal ratios of elapsed durations.
        span = maximum - minimum
        below = max(0, min(low, maximum) - minimum) / span
        above = max(0, maximum - max(high, minimum)) / span
    return below, 1 - below - above, above


def audit(receipt):
    fields = {"ordered_time_current_samples", "closed_current_band_a"}
    cap = "max_outside_band_fraction"
    if not isinstance(receipt, dict) or not fields <= receipt.keys() <= fields | {cap}:
        raise ValueError("unexpected current-time dwell receipt fields")
    band = receipt["closed_current_band_a"]
    if not isinstance(band, list) or len(band) != 2:
        raise ValueError("closed_current_band_a requires two exact bounds")
    low, high = map(decimal, band)
    if low > high:
        raise ValueError("current band must be ordered")
    samples = receipt["ordered_time_current_samples"]
    if not isinstance(samples, list) or not 2 <= len(samples) <= 10_000:
        raise ValueError("provide 2–10000 ordered [time_s, current_a] samples")
    rows = []
    for row in samples:
        if not isinstance(row, list) or len(row) != 2:
            raise ValueError("expected [time_s, current_a]")
        rows.append(tuple(map(decimal, row)))
    below = inside = above = Fraction(0)
    for (t0, i0), (t1, i1) in zip(rows, rows[1:]):
        dt = t1 - t0
        if dt <= 0:
            raise ValueError("timestamps must be strictly increasing in recorded order")
        b, m, a = segment_fractions(i0, i1, low, high)
        below += dt * b
        inside += dt * m
        above += dt * a
    elapsed = rows[-1][0] - rows[0][0]
    frac = (below + above) / elapsed
    result = {
        "above_band_time_s": str(above),
        "below_band_time_s": str(below),
        "elapsed_s": str(elapsed),
        "inside_band_time_s": str(inside),
        "ordered_segment_count": len(rows) - 1,
        "outside_band_fraction": str(frac),
        "scope": "PIECEWISE_LINEAR_INTERPOLANT_NOT_PHYSICAL_DWELL_BOUND",
        "status": "POLYGON_ONLY",
    }
    if cap in receipt:
        limit = decimal(receipt[cap])
        if not 0 <= limit <= 1:
            raise ValueError("outside-band fraction cap must be in [0,1]")
        result[cap] = str(limit)
        result["status"] = "POLYGON_WITHIN_CAP" if frac <= limit else "POLYGON_EXCEEDS_CAP"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    try:
        with args.receipt.open("rb") as stream:
            raw = stream.read(1_800_001)
        if len(raw) > 1_800_000:
            raise ValueError("oversized current-time dwell receipt")
        result = audit(json.loads(raw, object_pairs_hook=unique_pairs))
    except (OSError, ValueError, RecursionError) as exc:
        print(f"invalid current-time dwell receipt: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return int(result["status"] == "POLYGON_EXCEEDS_CAP")


if __name__ == "__main__":
    raise SystemExit(main())
