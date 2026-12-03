#!/usr/bin/env python3
"""Audit time-weighted residuals to a declared constant current reference."""

import argparse
from fractions import Fraction
import json
from pathlib import Path
import sys

if __package__:
    from .audit_weighted_mean_power import decimal, unique_pairs
else:
    from audit_weighted_mean_power import decimal, unique_pairs


SAMPLES = "ordered_time_current_samples"
BASELINE = "declared_baseline_current_a"
GAP = "max_adjacent_sample_gap_s"
MAX_BYTES = 1_800_000


def audit(receipt):
    required = {SAMPLES, BASELINE}
    if not isinstance(receipt, dict) or not required <= receipt.keys() <= required | {GAP}:
        raise ValueError("expected ordered samples and a declared constant baseline")
    rows = receipt[SAMPLES]
    if not isinstance(rows, list) or not 2 <= len(rows) <= 10_000:
        raise ValueError("provide 2–10000 ordered [time_s, current_a] samples")
    baseline = decimal(receipt[BASELINE])
    limit = decimal(receipt[GAP]) if GAP in receipt else None
    if limit is not None and limit <= 0:
        raise ValueError("sample gap cap must be strictly positive")
    values = []
    for row in rows:
        if not isinstance(row, list) or len(row) != 2:
            raise ValueError("expected [time_s, current_a]")
        values.append((decimal(row[0]), decimal(row[1]) - baseline))

    integrated_bias = exposure = largest = Fraction(0)
    largest_pair = None
    over_count = 0
    for n, ((t0, r0), (t1, r1)) in enumerate(zip(values, values[1:]), start=1):
        dt = t1 - t0
        if dt <= 0:
            raise ValueError("timestamps must be strictly increasing in recorded order")
        if dt > largest:
            largest, largest_pair = dt, [n, n + 1]
        if limit is not None and dt > limit:
            over_count += 1
        integrated_bias += dt * (r0 + r1) / 2
        exposure += dt * (r0*r0 + r0*r1 + r1*r1) / 3
    elapsed = values[-1][0] - values[0][0]
    bias = integrated_bias / elapsed
    mse = exposure / elapsed
    result = {
        "scope": "RECORDED_LINEAR_INTERPOLANT_AGAINST_DECLARED_CONSTANT_NOT_ANALOG_ERROR_BOUND",
        BASELINE: str(baseline),
        "elapsed_recorded_s": str(elapsed),
        "ordered_segment_count": len(values) - 1,
        "integrated_signed_residual_a_s": str(integrated_bias),
        "time_weighted_mean_residual_a": str(bias),
        "integrated_squared_residual_a2_s": str(exposure),
        "time_weighted_mean_squared_residual_a2": str(mse),
        "squared_mean_residual_a2": str(bias**2),
        "time_weighted_residual_variance_a2": str(mse - bias**2),
        "largest_adjacent_gap_s": str(largest),
        "first_largest_gap_sample_ordinals": largest_pair,
        "status": "POLYGON_ONLY",
    }
    if limit is not None:
        result[GAP] = str(limit)
        result["segments_above_gap_cap"] = over_count
        result["status"] = "GAP_CAP_EXCEEDED" if over_count else "WITHIN_DECLARED_GAP_CAP"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    try:
        with args.receipt.open("rb") as stream:
            raw = stream.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise ValueError("oversized current-reference receipt")
        report = audit(json.loads(raw, object_pairs_hook=unique_pairs))
    except (OSError, ValueError, RecursionError) as exc:
        print(f"invalid current-reference receipt: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, sort_keys=True))
    return int(report["status"] == "GAP_CAP_EXCEEDED")


if __name__ == "__main__":
    raise SystemExit(main())
