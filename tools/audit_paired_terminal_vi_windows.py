#!/usr/bin/env python3
"""Exact paired terminal V*I comparison of recorded piecewise-linear channels.

Each arm's voltage and current are already paired at its recorded timestamps.
Both arms must cover the same declared window on a common time coordinate,
using their own original-neighbor gap caps. No alignment, hardware aperture,
analog waveform or physical dissipation is verified. Difference is A minus B.
"""
import argparse
from bisect import bisect_right
from fractions import Fraction
import json
from pathlib import Path
import sys

if __package__:
    from .audit_trace_split_digests import read_bounded
    from .audit_weighted_mean_power import decimal, unique_pairs
else:
    from audit_trace_split_digests import read_bounded
    from audit_weighted_mean_power import decimal, unique_pairs

MAX_ROWS = 10_000
MAX_BITS = 6000
ZERO = Fraction(0)
FIELDS = {"time_basis", "window_s", "arm_a", "arm_b"}
ARM_FIELDS = {"samples", "max_adjacent_gap_s"}
BASIS = "EXTERNALLY_ESTABLISHED_COMMON_CLOCK_AND_PAIRED_VI"


def parse_arm(arm):
    if not isinstance(arm, dict) or arm.keys() != ARM_FIELDS:
        raise ValueError("expected samples and gap cap for each arm")
    raw = arm["samples"]
    if not isinstance(raw, list) or not 2 <= len(raw) <= MAX_ROWS:
        raise ValueError("each arm requires 2–10000 samples")
    rows = []
    for row in raw:
        if not isinstance(row, list) or len(row) != 3:
            raise ValueError("expected [time_s, voltage_v, current_a]")
        rows.append(tuple(map(decimal, row)))
    times = [row[0] for row in rows]
    if any(a >= b for a, b in zip(times, times[1:])):
        raise ValueError("recorded times must strictly increase")
    cap = decimal(arm["max_adjacent_gap_s"])
    if cap <= 0:
        raise ValueError("gap caps must be positive")
    return rows, times, cap


def bracket(rows, times, cap, left):
    j = bisect_right(times, left) - 1
    if j < 0 or j >= len(rows) - 1:
        return "outside", None
    before, after = rows[j:j+2]
    if after[0] - before[0] > cap:
        return "over_gap", None
    return "admitted", (before, after)


def power_coefficients(span, left, right):
    """Power coefficients in the local normalized coordinate u in [0,1]."""
    (t0, v0, i0), (t1, v1, i1) = span
    shift, scale = (left-t0)/(t1-t0), (right-left)/(t1-t0)
    v, i = v0 + shift*(v1-v0), i0 + shift*(i1-i0)
    dv, di = scale*(v1-v0), scale*(i1-i0)
    return v*i, v*di+i*dv, dv*di


def peak_abs(q):
    a, b, c = q
    peaks = [abs(a), abs(a+b+c)]
    if c:
        x = -b/(2*c)
        if 0 < x < 1:
            peaks.append(abs(a+x*(b+x*c)))
    return max(peaks)


def audit(receipt):
    if not isinstance(receipt, dict) or receipt.keys() != FIELDS:
        raise ValueError("invalid paired terminal V-I receipt fields")
    if receipt["time_basis"] != BASIS:
        raise ValueError("paired channels and shared time coordinate must be established externally")
    window = receipt["window_s"]
    if not isinstance(window, list) or len(window) != 2:
        raise ValueError("expected one common [start_s, end_s] window")
    lo, hi = map(decimal, window)
    if lo >= hi:
        raise ValueError("common window must have positive duration")
    arms = [parse_arm(receipt[key]) for key in ("arm_a", "arm_b")]
    cuts = sorted({lo, hi} | {t for _, times, _ in arms for t in times if lo < t < hi})
    coverage = [dict.fromkeys(("admitted", "over_gap", "outside"), ZERO) for _ in arms]
    common = ZERO
    segments = []
    for left, right in zip(cuts, cuts[1:]):
        width = right - left
        spans = []
        for cov, arm in zip(coverage, arms):
            kind, span = bracket(*arm, left)
            cov[kind] += width
            spans.append(span)
        if all(span is not None for span in spans):
            common += width
            segments.append((left, right, spans))

    complete = common == hi-lo
    metrics = None
    if complete:
        energies = [ZERO, ZERO]
        peak = ZERO
        for left, right, spans in segments:
            qa, qb = [power_coefficients(span, left, right) for span in spans]
            for k, (a, b, c) in enumerate((qa, qb)):
                energies[k] += (right-left) * (a+b/2+c/3)
            peak = max(peak, peak_abs(tuple(a-b for a, b in zip(qa, qb))))
            if any(max(abs(x.numerator).bit_length(), x.denominator.bit_length()) > MAX_BITS
                   for x in (*energies, peak)):
                raise ValueError("exact energy or power exceeded arithmetic budget")
        delta = energies[0]-energies[1]
        metrics = {
            "arm_a_signed_energy_j": str(energies[0]),
            "arm_b_signed_energy_j": str(energies[1]),
            "a_minus_b_signed_energy_j": str(delta),
            "a_minus_b_mean_signed_power_w": str(delta/(hi-lo)),
            "peak_abs_power_difference_w": str(peak),
        }
    return {
        "scope": "DECLARED_COMMON_CLOCK_RECORDED_VI_INTERPOLANTS_NOT_ANALOG_ENERGY",
        "window_s": [str(lo), str(hi)],
        "arm_a_coverage_s": {key: str(v) for key, v in coverage[0].items()},
        "arm_b_coverage_s": {key: str(v) for key, v in coverage[1].items()},
        "common_admitted_s": str(common),
        "complete_window": complete,
        "complete_window_metrics": metrics,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args(argv)
    try:
        report = audit(json.loads(read_bounded(args.receipt), object_pairs_hook=unique_pairs))
    except (OSError, ValueError, RecursionError) as exc:
        print(f"paired terminal V-I audit unavailable: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, sort_keys=True))
    return int(not report["complete_window"])


if __name__ == "__main__":
    raise SystemExit(main())
