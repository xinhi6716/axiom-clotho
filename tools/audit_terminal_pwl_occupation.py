#!/usr/bin/env python3
"""Exact voltage-occupation W1 for declared continuous PWL at-risk paths.

A flat segment places its time mass at one voltage; a ramp spreads its mass
uniformly between its endpoint voltages, irrespective of direction. The
integral of the absolute CDF difference gives W1 (Vallender 1974,
https://doi.org/10.1137/1118101). This is conditional on declared PWL and
common terminal reference, not an assertion of unsampled analog behavior,
clock calibration, or a post-switch counterfactual waveform.
"""
import argparse
from collections import defaultdict
from fractions import Fraction
import json
from pathlib import Path

if __package__:
    from .predict_curve_from_saved_ridge import IDENT, exact, fields, items, match, pinned, query_number
else:
    from predict_curve_from_saved_ridge import IDENT, exact, fields, items, match, pinned, query_number

SEGMENT = {"start_s", "end_s", "start_v", "end_v"}
MAX_SEGMENTS = 2048


def parse_arm(obj, horizon):
    if obj is None:
        return None, "MISSING_TRACE"
    fields(obj, {"path", "segments"})
    if obj["path"] not in ("AT_RISK_CONTROLLED_PWL", "DOWNSTREAM_FEEDBACK", "UNRESOLVED"):
        raise ValueError("invalid terminal PWL provenance")
    if obj["path"] != "AT_RISK_CONTROLLED_PWL":
        return None, obj["path"]
    segments = items(obj["segments"], 0, MAX_SEGMENTS)
    if not segments:
        return None, "MISSING_SEGMENTS"
    previous = Fraction(0), None
    out = []
    for row in segments:
        fields(row, SEGMENT)
        if any(row[k] is None for k in SEGMENT):
            return None, "MISSING_SEGMENT_VALUES"
        start, end, v0, v1 = map(query_number, (row["start_s"], row["end_s"],
                                               row["start_v"], row["end_v"]))
        if start < 0 or end <= start:
            raise ValueError("nonpositive or invalid segment time")
        if start != previous[0]:
            return None, "GAP_OR_OVERLAP"
        if previous[1] is not None and v0 != previous[1]:
            return None, "VOLTAGE_DISCONTINUITY"
        previous = end, v1
        out.append((exact(end - start), v0, v1))
    if previous[0] != horizon:
        return None, "HORIZON_MISMATCH"
    return out, None


def unnormalized_w1(a, b):
    atom = defaultdict(Fraction)
    slope_change = defaultdict(Fraction)
    for segments, sign in ((a, 1), (b, -1)):
        for weight, start, end in segments:
            lo, hi = sorted((start, end))
            if lo == hi:
                atom[lo] = exact(atom[lo] + sign * weight)
            else:
                slope = exact(sign * weight / (hi - lo))
                slope_change[lo] = exact(slope_change[lo] + slope)
                slope_change[hi] = exact(slope_change[hi] - slope)

    cdf = slope = area = Fraction(0)
    previous = None
    for v in sorted(atom.keys() | slope_change.keys()):
        if previous is not None:
            width = exact(v - previous)
            right = exact(cdf + slope * width)
            if cdf * right < 0:
                # Two triangles split by the affine CDF difference's zero.
                x, y = abs(cdf), abs(right)
                piece = exact(width * (x*x + y*y) / (2 * (x+y)))
            else:
                piece = exact(width * (abs(cdf) + abs(right)) / 2)
            area = exact(area + piece)
            cdf = right
        cdf = exact(cdf + atom[v])
        slope = exact(slope + slope_change[v])
        previous = v
    if cdf or slope:
        raise ValueError("invalid occupation mass balance")
    return area


def audit(plan):
    fields(plan, {"reference_plane", "horizon_s", "a", "b"})
    ref = plan["reference_plane"]
    if not match(ref, IDENT):
        raise ValueError("invalid terminal reference plane ID")
    horizon = query_number(plan["horizon_s"])
    if horizon <= 0:
        raise ValueError("common horizon must be positive")
    a, why_a = parse_arm(plan["a"], horizon)
    b, why_b = parse_arm(plan["b"], horizon)
    holds = {arm: why for arm, why in (("a", why_a), ("b", why_b)) if why is not None}
    result = {"scope": "DECLARED_CONTROLLED_AT_RISK_CONTINUOUS_PWL_NOT_ANALOG_ATTESTATION",
              "reference_plane": ref, "horizon_s": str(horizon), "hold_reasons": holds,
              "status": "HOLD" if holds else "COMPARABLE",
              "w1_v": None, "time_scaled_w1_v_s": None}
    if not holds:
        area = unnormalized_w1(a, b)
        result.update(w1_v=str(exact(area / horizon)), time_scaled_w1_v_s=str(area))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    p.add_argument("--expected-plan-sha256", required=True)
    args = p.parse_args()
    try:
        r = audit(pinned(args.plan, args.expected_plan_sha256))
    except (OSError, ValueError, RecursionError, ArithmeticError) as exc:
        p.exit(2, f"terminal PWL occupation unavailable: {exc}\n")
    print(json.dumps(r, sort_keys=True))
    return int(r["status"] == "HOLD")


if __name__ == "__main__":
    raise SystemExit(main())
