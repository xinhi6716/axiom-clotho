#!/usr/bin/env python3
"""Audit current-derived charge in declared windows without bridging long gaps.

Usage: python -m tools.audit_recorded_charge_windows receipt.json
Signed-prefix extrema start at each declared window boundary and are emitted
only for complete coverage; no extrapolation or stitching through gaps.
Exit 0 if all windows have complete interpolant coverage, 1 if any is
incomplete, and 2 for invalid input. Exact outputs are rational strings.
"""
import argparse
from bisect import bisect_right
from fractions import Fraction
import json
from pathlib import Path
import sys

if __package__:
    from .audit_weighted_mean_power import decimal, unique_pairs
else:
    from audit_weighted_mean_power import decimal, unique_pairs


FIELDS = {
    "ordered_time_current_samples",
    "ordered_analysis_windows_s",
    "max_adjacent_gap_s",
}
CAP_BYTES = 1_800_000
MAX_BITS = 6000


def _pairs(data, minimum, maximum, label):
    if not isinstance(data, list) or not minimum <= len(data) <= maximum:
        raise ValueError(f"provide {minimum}–{maximum} {label} pairs")
    pairs = []
    for row in data:
        if not isinstance(row, list) or len(row) != 2:
            raise ValueError(f"expected {label} pair")
        pairs.append(tuple(map(decimal, row)))
    return pairs


def _charge(a, b, width):
    """Positive and negative magnitudes for an affine current segment."""
    signed = width * (a + b) / 2
    if a >= 0 and b >= 0:
        return signed, Fraction(0)
    if a <= 0 and b <= 0:
        return Fraction(0), -signed
    # Zero splits the integral into two triangles with the same slope magnitude.
    scale = width / (2 * abs(b - a))
    return scale * max(a, b) ** 2, scale * min(a, b) ** 2


def _channels(positive, negative):
    return {
        "signed_c": str(positive - negative),
        "positive_c": str(positive),
        "negative_magnitude_c": str(negative),
        "absolute_c": str(positive + negative),
    }


def _prefix_report(minimum, maximum, terminal):
    # Tuples carry exact signed charge and earliest time for ties.
    peak = min((minimum, maximum), key=lambda x: (-abs(x[0]), x[1]))
    backlash = abs(peak[0]) - abs(terminal)
    reversal = None
    if minimum[0] < 0 < maximum[0]:
        reversal = [_prefix_point(x) for x in sorted((minimum, maximum), key=lambda x: x[1])]
    return {
        "minimum": _prefix_point(minimum),
        "maximum": _prefix_point(maximum),
        "peak_absolute_witness": _prefix_point(peak),
        "peak_absolute_c": str(abs(peak[0])),
        "endpoint_cancellation_c": str(backlash),
        "opposite_sign_witnesses_in_time_order": reversal,
    }


def _prefix_point(point):
    charge, time = point
    return {"t_s": str(time), "signed_c": str(charge)}


def _window(rows, times, lo, hi, cap):
    usable = denied = positive = negative = Fraction(0)
    admitted_segments = denied_segments = 0
    prefix_unbroken = times[0] <= lo and hi <= times[-1]
    minimum = maximum = (Fraction(0), lo)
    j = max(0, bisect_right(times, lo) - 1)
    while j + 1 < len(rows) and times[j] < hi:
        t0, i0 = rows[j]
        t1, i1 = rows[j + 1]
        j += 1
        a, b = max(lo, t0), min(hi, t1)
        if a >= b:
            continue
        dt = t1 - t0
        if dt > cap:  # The ORIGINAL sample gap governs, not its clipped width.
            denied += b - a
            denied_segments += 1
            prefix_unbroken = False
            continue
        slope = (i1 - i0) / dt
        ia, ib = i0 + (a - t0) * slope, i0 + (b - t0) * slope
        p, n = _charge(ia, ib, b - a)
        prefix_before = positive - negative
        usable += b - a
        positive += p
        negative += n
        admitted_segments += 1
        if any(max(x.numerator.bit_length(), x.denominator.bit_length()) > MAX_BITS
               for x in (positive, negative)):
            raise ValueError("exact accumulated charge exceeded arithmetic budget")
        if prefix_unbroken:
            end = (positive - negative, b)
            extrema = [end]
            # Signed charge has derivative I(t). The only interior extremum on
            # a nonconstant affine segment is its exact current-zero time.
            if ia * ib < 0:
                zero = a - ia / slope
                extrema.append((prefix_before + ia * (zero - a) / 2, zero))
            for q, time in extrema:
                if any(max(v.numerator.bit_length(), v.denominator.bit_length()) > MAX_BITS
                       for v in (q, time)):
                    raise ValueError("exact prefix extremum exceeded arithmetic budget")
                if q < minimum[0] or (q == minimum[0] and time < minimum[1]):
                    minimum = (q, time)
                if q > maximum[0] or (q == maximum[0] and time < maximum[1]):
                    maximum = (q, time)
    duration = hi - lo
    complete = usable == duration
    charge = _channels(positive, negative) if usable else None
    return {
        "window_s": [str(lo), str(hi)],
        "window_duration_s": str(duration),
        "admitted_duration_s": str(usable),
        "over_gap_duration_s": str(denied),
        "outside_sample_span_duration_s": str(duration - usable - denied),
        "admitted_segment_count": admitted_segments,
        "over_gap_segment_count": denied_segments,
        "admitted_charge": charge,
        "complete_window_charge": charge if complete else None,
        "complete_window_signed_prefix": _prefix_report(minimum, maximum, positive - negative)
        if complete else None,
        "complete_interpolant_coverage": complete,
    }


def audit(receipt):
    if not isinstance(receipt, dict) or set(receipt) != FIELDS:
        raise ValueError("expected ordered samples, ordered windows and an exact gap cap")
    rows = _pairs(receipt["ordered_time_current_samples"], 2, 10_000, "[time_s,current_a]")
    times = [time for time, _ in rows]
    if any(a >= b for a, b in zip(times, times[1:])):
        raise ValueError("timestamps must increase strictly in recorded order")
    windows = _pairs(receipt["ordered_analysis_windows_s"], 1, 512, "[start_s,end_s]")
    if (any(lo >= hi for lo, hi in windows) or
            any(hi > next_lo for (_, hi), (next_lo, _) in zip(windows, windows[1:]))):
        raise ValueError("windows must have positive duration and be ordered without overlap")
    cap = decimal(receipt["max_adjacent_gap_s"])
    if cap <= 0:
        raise ValueError("gap cap must be positive")
    out = [_window(rows, times, lo, hi, cap) for lo, hi in windows]
    return {
        "scope": "GAP_ADMITTED_RECORDED_INTERPOLANT_ONLY_NOT_PHYSICAL_CHARGE_BOUND",
        "max_adjacent_gap_s": str(cap),
        "all_windows_complete": all(x["complete_interpolant_coverage"] for x in out),
        "windows": out,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    try:
        with args.receipt.open("rb") as stream:
            raw = stream.read(CAP_BYTES + 1)
        if len(raw) > CAP_BYTES:
            raise ValueError("oversized current window receipt")
        out = audit(json.loads(raw, object_pairs_hook=unique_pairs))
    except (OSError, ValueError, RecursionError) as exc:
        print(f"invalid current window receipt: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(out, sort_keys=True))
    return int(not out["all_windows_complete"])


if __name__ == "__main__":
    raise SystemExit(main())
