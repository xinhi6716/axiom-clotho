#!/usr/bin/env python3
"""Compare strict |I| threshold dwell on recorded, paired current traces.

Input times must already share a justified time coordinate; each trace has
its own original adjacency cap. This is piecewise-linear interpolant dwell,
not an analog bound, clock alignment, or device safety assessment. Incomplete
coverage withholds all comparative dwell values. CLI: JSON on stdin.
"""
from bisect import bisect_right
from fractions import Fraction
import json
import re
import sys

MAX_BYTES = 1_500_000
MAX_ROWS = 10000
MAX_BITS = 6000
BASIS = "EXTERNALLY_ESTABLISHED_COMMON_CLOCK"
EXACT = re.compile(r"[+-]?[0-9]+(?:\.[0-9]+|/[1-9][0-9]*)?\Z")


def number(x):
    if type(x) is int and x.bit_length() <= 128:
        return Fraction(x)
    if isinstance(x, str) and len(x) <= 48 and EXACT.fullmatch(x):
        return Fraction(x)
    raise ValueError("expected bounded exact number")


def arm(item):
    if not isinstance(item, dict) or item.keys() != {"samples", "max_adjacent_gap_s"}:
        raise ValueError("each arm needs samples and an original gap cap")
    cap = number(item["max_adjacent_gap_s"])
    rows = item["samples"]
    if cap <= 0 or not isinstance(rows, list) or not 2 <= len(rows) <= MAX_ROWS:
        raise ValueError("need a positive cap and 2 to 10000 samples per arm")
    if any(not isinstance(r, list) or len(r) != 2 for r in rows):
        raise ValueError("expected [time_s, current_a] samples")
    points = [tuple(map(number, row)) for row in rows]
    times = [t for t, _ in points]
    if any(u >= v for u, v in zip(times, times[1:])):
        raise ValueError("timestamps must strictly increase inside each arm")
    return times, [i for _, i in points], cap


def span(trace, left, right):
    times, current, cap = trace
    j = bisect_right(times, left) - 1
    if not 0 <= j < len(times) - 1:
        return "outside", None
    width = times[j+1] - times[j]
    if width > cap:
        return "over_gap", None
    slope = (current[j+1] - current[j]) / width
    return "admitted", tuple(current[j] + (t - times[j]) * slope for t in (left, right))


def budget(*values):
    if any(max(x.numerator.bit_length(), x.denominator.bit_length()) > MAX_BITS
           for x in values):
        raise ValueError("exact dwell exceeded arithmetic budget")


def partition(a, b, t, width, totals):
    # Work in normalized u to compute exact crossings within each common atom.
    cuts = {Fraction(0), Fraction(1)}
    for start, end in (a, b):
        if start != end:
            for target in (-t, t):
                u = (target - start) / (end - start)
                if 0 < u < 1:
                    cuts.add(u)
    edges = sorted(cuts)
    for u, v in zip(edges, edges[1:]):
        mid = (u + v) / 2
        aa, bb = (abs(x + (y - x) * mid) > t for x, y in (a, b))
        key = ("both" if bb else "only_a") if aa else ("only_b" if bb else "neither")
        totals[key] += width * (v-u)
        budget(totals[key])


def audit(receipt):
    fields = {"time_basis", "window_s", "threshold_a", "arm_a", "arm_b"}
    if not isinstance(receipt, dict) or receipt.keys() != fields:
        raise ValueError("invalid paired current receipt fields")
    if receipt["time_basis"] != BASIS:
        raise ValueError("shared time coordinate must be established externally")
    window = receipt["window_s"]
    if not isinstance(window, list) or len(window) != 2:
        raise ValueError("expected [start_s, end_s] window")
    lo, hi = map(number, window)
    threshold = number(receipt["threshold_a"])
    if lo >= hi or threshold < 0:
        raise ValueError("require positive window duration and nonnegative threshold")
    traces = [arm(receipt[key]) for key in ("arm_a", "arm_b")]
    cuts = sorted({lo, hi} | {t for times, _, _ in traces for t in times if lo < t < hi})
    zero = Fraction(0)
    cover = [dict.fromkeys(("outside", "over_gap", "admitted"), zero) for _ in traces]
    common = zero
    supported = []
    for left, right in zip(cuts, cuts[1:]):
        width = right-left
        segments = []
        for trace, counts in zip(traces, cover):
            kind, values = span(trace, left, right)
            counts[kind] += width
            budget(counts[kind])
            segments.append(values)
        if all(values is not None for values in segments):
            common += width
            budget(common)
            supported.append((segments, width))

    metrics = None
    complete = common == hi-lo
    if complete:
        totals = dict.fromkeys(("only_a", "only_b", "both", "neither"), zero)
        for (a, b), width in supported:
            partition(a, b, threshold, width, totals)
        a, b, both = (totals[k] for k in ("only_a", "only_b", "both"))
        budget(a+b, a-b, a+both, b+both)
        metrics = {key + "_s": str(value) for key, value in totals.items()}
        metrics.update(disagreement_s=str(a+b), a_minus_b_above_s=str(a-b),
                       a_above_s=str(a+both), b_above_s=str(b+both))
    return {
        "scope": "PAIRED_RECORDED_CURRENT_INTERPOLANTS_NOT_ANALOG_DWELL",
        "window_s": [str(lo), str(hi)],
        "threshold_a": str(threshold),
        "arm_a_coverage_s": {key: str(value) for key, value in cover[0].items()},
        "arm_b_coverage_s": {key: str(value) for key, value in cover[1].items()},
        "common_admitted_s": str(common),
        "complete_window": complete,
        "complete_window_dwell": metrics,
    }


def unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON field")
        result[key] = value
    return result


def main():
    try:
        raw = sys.stdin.buffer.read(MAX_BYTES+1)
        if len(raw) > MAX_BYTES:
            raise ValueError("receipt exceeds byte limit")
        result = audit(json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields))
    except (ValueError, RecursionError) as exc:
        print(f"paired current threshold dwell unavailable: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return int(not result["complete_window"])


if __name__ == "__main__":
    raise SystemExit(main())
