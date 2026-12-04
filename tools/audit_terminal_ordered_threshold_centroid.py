#!/usr/bin/env python3
"""Describe when signed threshold exposure occurs on recorded PWL voltages.

Times must already share an externally verified coordinate. For a fixed
window [start,end] and a predeclared interior split, integrate the positive
excess (V-threshold)+, its first moment about start, and early/late masses.
Strictly above-threshold dwell is also reported. Do not bridge a gap longer
than the respective original adjacency cap, even if the requested window
clips that gap. No extrapolation, between-sample analog or mechanism claim.

Input carries two [time_s,voltage_v] arrays and exact SI values. CLI requires
the expected SHA-256 of the exact receipt bytes, not an inferred clock seal.
"""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

if __package__:
    from .audit_paired_current_dwell import MAX_BYTES, arm, span, number, budget, unique_fields
else:
    from audit_paired_current_dwell import MAX_BYTES, arm, span, number, budget, unique_fields


FIELDS = {"observed_a", "observed_b", "window_s", "split_s", "threshold_v",
          "max_gap_a_s", "max_gap_b_s"}
SCOPE = "DECLARED_COMMON_CLOCK_SIGNED_RECORDED_PWL_EXPOSURE_ONLY"


def _exposed(a, b, y0, y1, origin):
    """Return exact area, first moment and dwell of the clipped affine leg."""
    if max(y0, y1) <= 0:
        return Fraction(0), Fraction(0), Fraction(0)
    if y0 < 0:
        a += (b-a) * (-y0) / (y1-y0)
        y0 = Fraction(0)
    elif y1 < 0:
        b = a + (b-a) * y0 / (y0-y1)
        y1 = Fraction(0)
    width = b-a
    area = width * (y0+y1) / 2
    first = (a-origin) * area + width*width * (y0+2*y1) / 6
    budget(area, first, width)
    return area, first, width


def _measure(trace, start, stop, split, threshold):
    times = trace[0]
    cuts = sorted({start, stop, split} | {t for t in times if start < t < stop})
    coverage = {key: Fraction(0) for key in ("admitted", "outside", "over_gap")}
    early = late = first = dwell = Fraction(0)
    for a, b in zip(cuts, cuts[1:]):
        state, voltages = span(trace, a, b)
        coverage[state] += b-a
        budget(coverage[state])
        if voltages is None:
            continue
        area, moment, above = _exposed(a, b, voltages[0]-threshold,
                                       voltages[1]-threshold, start)
        if b <= split:
            early += area
        else:
            late += area
        first += moment
        dwell += above
        budget(early, late, first, dwell)
    mass = early+late
    centroid = first/mass if mass else None
    budget(mass)
    if centroid is not None:
        budget(centroid)
    return coverage, {"excess_area_vs": mass, "first_moment_vs2": first,
                      "centroid_from_start_s": centroid, "early_area_vs": early,
                      "late_area_vs": late, "dwell_s": dwell}


def _out(row):
    return {key: str(x) if x is not None else None for key, x in row.items()}


def audit(payload):
    if type(payload) is not dict or payload.keys() != FIELDS:
        raise ValueError("unexpected ordered exposure fields")
    w = payload["window_s"]
    if type(w) is not list or len(w) != 2:
        raise ValueError("expected one exact window pair")
    start, stop = map(number, w)
    split, threshold = (number(payload[k]) for k in ("split_s", "threshold_v"))
    if not start < split < stop:
        raise ValueError("require start < split < stop")
    coverage = {}
    metrics = {}
    for k in ("a", "b"):
        trace = arm({"samples": payload["observed_"+k],
                     "max_adjacent_gap_s": payload["max_gap_"+k+"_s"]})
        coverage[k], metrics[k] = _measure(trace, start, stop, split, threshold)
    complete = all(row["admitted"] == stop-start for row in coverage.values())
    result = {"scope": SCOPE, "status": "BOUNDED" if complete else "HOLD",
              "window_s": [str(start), str(stop)], "split_s": str(split),
              "threshold_v": str(threshold),
              "coverage_s": {k: _out(row) for k, row in coverage.items()},
              "arm_a": None, "arm_b": None, "b_minus_a": None}
    if complete:
        a, b = metrics["a"], metrics["b"]
        delta = {k: b[k]-a[k] if b[k] is not None and a[k] is not None else None
                 for k in a}
        budget(*(v for v in delta.values() if v is not None))
        result.update(arm_a=_out(a), arm_b=_out(b), b_minus_a=_out(delta))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--expected-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        with args.receipt.open("rb") as f:
            raw = f.read(MAX_BYTES+1)
        if not 0 < len(raw) <= MAX_BYTES or sha256(raw).hexdigest() != args.expected_sha256:
            raise ValueError("receipt size or external SHA-256 mismatch")
        result = audit(json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields))
    except (OSError, ValueError, ArithmeticError, RecursionError) as exc:
        result = {"status": "HOLD", "reason": str(exc)}
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "BOUNDED" else 2


if __name__ == "__main__":
    raise SystemExit(main())
