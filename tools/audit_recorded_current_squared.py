#!/usr/bin/env python3
"""Calculate I²t and mean square on a piecewise-linear recorded current trace."""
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
    samples = "ordered_time_current_samples"
    cap = "max_polygon_current_squared_exposure_a2_s"
    if not isinstance(receipt, dict) or not {samples} <= receipt.keys() <= {samples, cap}:
        raise ValueError("unexpected current-time receipt fields")
    rows = receipt[samples]
    if not isinstance(rows, list) or not 2 <= len(rows) <= 10_000:
        raise ValueError("provide 2–10000 ordered [time_s, current_a] samples")
    values = []
    for row in rows:
        if not isinstance(row, list) or len(row) != 2:
            raise ValueError("expected [time_s, current_a]")
        values.append(tuple(map(decimal, row)))

    exposure = Fraction(0)
    for (t0, i0), (t1, i1) in zip(values, values[1:]):
        dt = t1 - t0
        if dt <= 0:
            raise ValueError("timestamps must be strictly increasing in recorded order")
        # Integrate (i0 + (i1 - i0)u)^2 for normalized time 0 <= u <= 1.
        exposure += dt * (i0 * i0 + i0 * i1 + i1 * i1) / 3
    duration = values[-1][0] - values[0][0]
    result = {
        "polygon_current_squared_exposure_a2_s": str(exposure),
        "polygon_mean_squared_current_a2": str(exposure / duration),
        "elapsed_recorded_s": str(duration),
        "ordered_segment_count": len(values) - 1,
        "scope": "LINEAR_CURRENT_INTERPOLANT_ONLY_NOT_MEASURED_HEAT_OR_SAFETY_BOUND",
        "status": "POLYGON_ONLY",
    }
    if cap in receipt:
        limit = decimal(receipt[cap])
        if limit < 0:
            raise ValueError("I²t cap must be nonnegative")
        result[cap] = str(limit)
        result["status"] = "POLYGON_WITHIN_CAP" if exposure <= limit else "POLYGON_EXCEEDS_CAP"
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
