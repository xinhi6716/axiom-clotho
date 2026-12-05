#!/usr/bin/env python3
"""Exact adjacent recorded |ΔV/Δt| bounds for independently declared time boxes.

A common translation of all timestamp intervals changes neither gaps nor
secants. Independent *enclosing intervals* here mean a Cartesian uncertainty
set before intersecting with ordered minimum and optional maximum spacing,
not a statistical
independence claim. This is not a bound on analog slew or ADC aperture.
"""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import sys

if __package__:
    from .audit_weighted_mean_power import decimal, unique_pairs
else:
    from audit_weighted_mean_power import decimal, unique_pairs


def earliest(boxes, gaps):
    """Componentwise earliest feasible schedule, or None."""
    result = [boxes[0][0]]
    for (low, high), gap in zip(boxes[1:], gaps):
        time = max(low, result[-1] + gap)
        if time > high:
            return None
        result.append(time)
    return result


def reach(boxes, mins, maxs):
    """Prefix-reachable timestamp intervals for a path with bounded gaps."""
    out = [boxes[0]]
    for (lo, hi), low_gap, high_gap in zip(boxes[1:], mins, maxs, strict=True):
        if low_gap > high_gap:
            return None
        oldlo, oldhi = out[-1]
        left, right = max(lo, oldlo + low_gap), min(hi, oldhi + high_gap)
        if left > right:
            return None
        out.append((left, right))
    return out


def bounded_witness(boxes, mins, ceiling, fixed_gap=None):
    # A designated exact gap joins endpoints from the same schedule.
    upper = [ceiling] * len(mins)
    if fixed_gap is not None:
        edge, gap = fixed_gap
        upper[edge] = gap
        mins = list(mins)
        mins[edge] = gap
    out = reach(boxes, mins, upper)
    if out is None:
        return None
    values = [out[-1][0]]
    for (lo, _), hi_gap in zip(reversed(out[:-1]), reversed(upper), strict=True):
        values.append(max(lo, values[-1] - hi_gap))
    return values[::-1]


def envelope(boxes, voltages, spacing, limit=None, *, max_gap=None):
    if len(boxes) != len(voltages) or len(boxes) < 2:
        raise ValueError("each ordered sample requires one timestamp box and voltage")
    if spacing <= 0 or (limit is not None and limit < 0):
        raise ValueError("spacing must be positive and the ceiling nonnegative")
    if any(low > high for low, high in boxes):
        raise ValueError("timestamp boxes must have ordered endpoints")
    mins = [spacing] * (len(boxes) - 1)
    if max_gap is not None and max_gap < spacing:
        raise ValueError("maximum spacing cannot be below minimum spacing")
    if max_gap is None:
        e = earliest(boxes, mins)
        if e is None:
            raise ValueError("no full timestamp schedule satisfies the declared spacing")
        b = [box[1] for box in boxes]
        for i in range(len(b) - 2, -1, -1):
            b[i] = min(b[i], b[i + 1] - spacing)
        prefix = suffix = list(zip(e, b, strict=True))
    else:
        upper = [max_gap] * len(mins)
        prefix = reach(boxes, mins, upper)
        if prefix is None:
            raise ValueError("no full timestamp schedule satisfies the declared spacing")
        # Reverse and negate to turn suffix feasibility into prefix reach.
        backwards = reach([(-hi, -lo) for lo, hi in reversed(boxes)], mins, upper)
        suffix = [(-hi, -lo) for lo, hi in reversed(backwards)]

    changes = [abs(Fraction(y) - Fraction(x)) for x, y in zip(voltages, voltages[1:])]
    segments = []
    for i, change in enumerate(changes):
        # Prefix through i and suffix from i+1 are independently extendible.
        # Join them only with this edge's lower and upper gap constraints.
        left_min, left_max = prefix[i]
        right_min, right_max = suffix[i + 1]
        short = max(spacing, right_min - left_max)
        long = right_max - left_min
        if max_gap is not None:
            long = min(long, max_gap)
        segments.append((short, long, change / long, change / short))
    index = max(range(len(segments)), key=lambda i: segments[i][3])
    gap = segments[index][0]
    if max_gap is None:
        t = min(b[index], b[index + 1] - gap)
        attaining = e[:index] + [t, t + gap] + b[index + 2:]
    else:
        attaining = bounded_witness(boxes, mins, max_gap, (index, gap))
    result = {
        "status": "ENVELOPE_ONLY",
        "scope": "DECLARED_FULL_SCHEDULE_RECORDED_SECANTS_NOT_ANALOG_SLEW",
        "segments": [{"from_sample": i + 1, "to_sample": i + 2,
                      "gap_s": [str(s), str(l)],
                      "abs_secant_v_per_s": [str(a), str(z)]}
                     for i, (s, l, a, z) in enumerate(segments)],
        "sharp_max_abs_secant_v_per_s": str(segments[index][3]),
        "attaining_from_sample": index + 1,
        "attaining_schedule_s": list(map(str, attaining)),
    }
    if max_gap is not None:
        result["max_adjacent_spacing_s"] = str(max_gap)
    if limit is not None:
        result["max_abs_secant_v_per_s"] = str(limit)
        if segments[index][3] <= limit:
            result["status"] = "EVERY_FEASIBLE_SCHEDULE_WITHIN_CEILING"
        else:
            # A per-edge cap translates to an additional minimum gap, so
            # simultaneous feasibility is one more forward pass.
            safe = None
            if limit:
                required_gaps = [max(spacing, d / limit) for d in changes]
                safe = (earliest(boxes, required_gaps) if max_gap is None else
                        bounded_witness(boxes, required_gaps, max_gap))
            if safe is None:
                result["status"] = "EVERY_FEASIBLE_SCHEDULE_EXCEEDS_CEILING"
            else:
                result["status"] = "BOTH_WITHIN_AND_EXCEEDING_SCHEDULES"
                result["within_ceiling_schedule_s"] = list(map(str, safe))
    return result


def audit(receipt):
    required = {"timestamp_model", "min_adjacent_spacing_s", "ordered_samples"}
    cap = "max_abs_secant_v_per_s"
    max_spacing = "max_adjacent_spacing_s"
    if not isinstance(receipt, dict) or not required <= receipt.keys() <= required | {cap, max_spacing}:
        raise ValueError("invalid timestamp secant receipt fields")
    if receipt["timestamp_model"] != "DECLARED_CARTESIAN_BOXES_WITH_MINIMUM_SPACING":
        raise ValueError("externally declared timestamp boxes and spacing are required")
    samples = receipt["ordered_samples"]
    if not isinstance(samples, list) or not 2 <= len(samples) <= 10000:
        raise ValueError("provide 2–10000 ordered samples")
    boxes, volts = [], []
    for row in samples:
        if not isinstance(row, list) or len(row) != 3:
            raise ValueError("each sample must be [time_low_s, time_high_s, voltage_v]")
        low, high, volt = map(decimal, row)
        boxes.append((low, high))
        volts.append(volt)
    return envelope(boxes, volts, decimal(receipt["min_adjacent_spacing_s"]),
                    decimal(receipt[cap]) if cap in receipt else None,
                    max_gap=decimal(receipt[max_spacing]) if max_spacing in receipt else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    arg = parser.parse_args()
    try:
        with arg.receipt.open("rb") as handle:
            raw = handle.read(2700001)
        if len(raw) > 2700000:
            raise ValueError("oversized receipt")
        result = audit(json.loads(raw, object_pairs_hook=unique_pairs))
    except (OSError, ValueError, RecursionError) as exc:
        print(f"invalid timestamp secant receipt: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return int(result["status"] in {"EVERY_FEASIBLE_SCHEDULE_EXCEEDS_CEILING",
                                    "BOTH_WITHIN_AND_EXCEEDING_SCHEDULES"})


if __name__ == "__main__":
    raise SystemExit(main())
