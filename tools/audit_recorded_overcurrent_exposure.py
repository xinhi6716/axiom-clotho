#!/usr/bin/env python3
"""Separate strict overcurrent I²t and duration by polarity on a recorded polygon."""

import argparse
from fractions import Fraction
import json
from pathlib import Path
import sys

if __package__:
    from .audit_weighted_mean_power import decimal, unique_pairs
else:
    from audit_weighted_mean_power import decimal, unique_pairs


def segment(t0, i0, t1, i1, threshold):
    """Yield polarity, elapsed seconds and I²t for each threshold-clipped piece."""
    dt = t1 - t0
    if dt <= 0:
        raise ValueError("timestamps must be strictly increasing in recorded order")
    di = i1 - i0
    cuts = {Fraction(0), Fraction(1)}
    if di:
        for limit in (-threshold, threshold):
            u = (limit - i0) / di
            if 0 < u < 1:
                cuts.add(u)
    ordered = sorted(cuts)
    for a, b in zip(ordered, ordered[1:]):
        left, right = i0 + a * di, i0 + b * di
        middle = (left + right) / 2
        polarity = "positive" if middle > threshold else "negative" if middle < -threshold else "within"
        duration = dt * (b - a)
        yield polarity, duration, duration * (left * left + left * right + right * right) / 3


def audit(receipt):
    samples_key, threshold_key = "ordered_time_current_samples", "absolute_current_threshold_a"
    if not isinstance(receipt, dict) or receipt.keys() != {samples_key, threshold_key}:
        raise ValueError("unexpected overcurrent receipt fields")
    threshold = decimal(receipt[threshold_key])
    if threshold < 0:
        raise ValueError("absolute current threshold must be nonnegative")
    raw = receipt[samples_key]
    if not isinstance(raw, list) or not 2 <= len(raw) <= 10_000:
        raise ValueError("provide 2–10000 ordered [time_s, current_a] samples")
    values = []
    for row in raw:
        if not isinstance(row, list) or len(row) != 2:
            raise ValueError("expected [time_s, current_a]")
        values.append(tuple(map(decimal, row)))

    seconds = {key: Fraction(0) for key in ("positive", "negative", "within")}
    exposure = seconds.copy()
    for (t0, i0), (t1, i1) in zip(values, values[1:]):
        for key, duration, area in segment(t0, i0, t1, i1, threshold):
            seconds[key] += duration
            exposure[key] += area
    outside = seconds["positive"] + seconds["negative"]
    over_exposure = exposure["positive"] + exposure["negative"]
    return {
        "absolute_current_threshold_a": str(threshold),
        "elapsed_recorded_s": str(values[-1][0] - values[0][0]),
        "ordered_segment_count": len(values) - 1,
        "strict_overcurrent_elapsed_s": str(outside),
        "strict_overcurrent_i2t_a2_s": str(over_exposure),
        "strict_overcurrent_excess_i2t_a2_s": str(over_exposure - outside * threshold**2),
        "by_region": {key: {"elapsed_s": str(seconds[key]), "i2t_a2_s": str(exposure[key])}
                      for key in seconds},
        "scope": "DECLARED_THRESHOLD_ON_RECORDED_LINEAR_CURRENT_ONLY_NOT_HEAT_OR_SAFETY",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    try:
        with args.receipt.open("rb") as stream:
            raw = stream.read(1_800_001)
        if len(raw) > 1_800_000:
            raise ValueError("oversized overcurrent receipt")
        result = audit(json.loads(raw, object_pairs_hook=unique_pairs))
    except (OSError, ValueError, RecursionError) as exc:
        print(f"invalid overcurrent receipt: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
