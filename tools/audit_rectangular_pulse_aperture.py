#!/usr/bin/env python3
"""Bound a declared rectangular excursion's normalized aperture responses.

The unknown onset ranges over one closed interval in the common time
coordinate (seconds). The unit-height pulse is [onset, onset + duration);
it may extend beyond the aperture. Digital samples are exact, distinct,
and equally weighted. The continuous boxcar weights time uniformly.
The returned bounds are sharp separately, not a joint rectangular set,
and do not model an instrument's response, jitter, or switching physics.
"""
import argparse
from bisect import bisect_left
from fractions import Fraction
import json
from pathlib import Path

if __package__:
    from .audit_paired_current_dwell import number
    from .predict_curve_from_saved_ridge import pinned
else:
    from audit_paired_current_dwell import number
    from predict_curve_from_saved_ridge import pinned


FIELDS = {"aperture_s", "sample_offsets_s", "onset_interval_s", "duration_s"}
SCOPE = "DECLARED_UNIT_RECTANGULAR_PULSE_MARGINAL_BOUNDS_NOT_FIRMWARE"


def endpoints(value, name):
    if type(value) is not list or len(value) != 2:
        raise ValueError(f"{name} needs exactly two endpoints")
    return tuple(map(number, value))


def bounds(candidates, score):
    """Return extrema and the earliest supplied witness for each."""
    by_value = [(score(a), a) for a in candidates]
    return (min(by_value), max(by_value, key=lambda pair: (pair[0], -pair[1])))


def audit(plan):
    if type(plan) is not dict or plan.keys() != FIELDS:
        raise ValueError("unexpected rectangular pulse plan fields")
    start, stop = endpoints(plan["aperture_s"], "aperture")
    lower, upper = endpoints(plan["onset_interval_s"], "onset interval")
    duration = number(plan["duration_s"])
    if start >= stop or lower > upper or duration <= 0:
        raise ValueError("need positive aperture and pulse widths and ordered onset interval")
    width = stop - start
    raw = plan["sample_offsets_s"]
    if type(raw) is not list or not 1 <= len(raw) <= 1024:
        raise ValueError("expected 1 to 1024 sample offsets")
    offsets = list(map(number, raw))
    if offsets[0] < 0 or offsets[-1] >= width or any(
        a >= b for a, b in zip(offsets, offsets[1:])
    ):
        raise ValueError("sample offsets must strictly increase inside the half-open aperture")
    times = [start + offset for offset in offsets]
    cuts = sorted({lower, upper} | {
        a for s in times for a in (s - duration, s) if lower <= a <= upper
    })
    # A sample enters/leaves at the cuts. Check exact cuts and open cells
    # separately so a single feasible boundary is not lost.
    candidates = cuts + [(a + b) / 2 for a, b in zip(cuts, cuts[1:])]
    digital = bounds(candidates, lambda a: bisect_left(times, a + duration) - bisect_left(times, a))

    breaks = {lower, upper} | {
        a for a in (start - duration, start, stop - duration, stop) if lower <= a <= upper
    }
    # The overlap is continuous and affine between these breaks.
    continuous = bounds(breaks, lambda a: max(Fraction(0), min(stop, a + duration) - max(start, a)) / width)
    return {
        "scope": SCOPE,
        "sample_count": len(times),
        "digital": {
            "active_sample_count_bounds": [v for v, _ in digital],
            "mean_fraction_bounds": [str(Fraction(v, len(times))) for v, _ in digital],
            "witness_onsets_s": [str(a) for _, a in digital],
        },
        "continuous": {
            "mean_fraction_bounds": [str(v) for v, _ in continuous],
            "witness_onsets_s": [str(a) for _, a in continuous],
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--expected-plan-sha256", required=True)
    a = parser.parse_args(argv)
    try:
        result = audit(pinned(a.plan, a.expected_plan_sha256))
    except (OSError, ValueError, ArithmeticError, RecursionError) as exc:
        parser.exit(2, f"rectangular pulse aperture audit unavailable: {exc}\n")
    print(json.dumps({**result, "plan_sha256": a.expected_plan_sha256}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
