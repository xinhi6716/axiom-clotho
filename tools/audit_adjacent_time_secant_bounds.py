#!/usr/bin/env python3
"""Exact adjacent recorded |ΔV/Δt| bounds for independently declared time boxes.

A common translation of all timestamp intervals changes neither gaps nor
secants. Independent *enclosing intervals* here mean a Cartesian uncertainty
set before intersecting with ordered minimum spacing, not a statistical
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


def envelope(boxes, voltages, spacing, limit=None):
    if len(boxes) != len(voltages) or len(boxes) < 2:
        raise ValueError("each ordered sample requires one timestamp box and voltage")
    if spacing <= 0 or (limit is not None and limit < 0):
        raise ValueError("spacing must be positive and the ceiling nonnegative")
    if any(low > high for low, high in boxes):
        raise ValueError("timestamp boxes must have ordered endpoints")
    e = earliest(boxes, [spacing] * (len(boxes) - 1))
    if e is None:
        raise ValueError("no full timestamp schedule satisfies the declared spacing")
    b = [box[1] for box in boxes]
    for i in range(len(b) - 2, -1, -1):
        b[i] = min(b[i], b[i + 1] - spacing)

    changes = [abs(Fraction(y) - Fraction(x)) for x, y in zip(voltages, voltages[1:])]
    segments = []
    for i, change in enumerate(changes):
        # Prefix extends by e[:i], suffix by b[i+2:]; the sole remaining
        # constraint on this pair of projected boxes is the edge spacing.
        short = max(spacing, e[i + 1] - b[i])
        long = b[i + 1] - e[i]
        segments.append((short, long, change / long, change / short))
    index = max(range(len(segments)), key=lambda i: segments[i][3])
    gap = segments[index][0]
    t = min(b[index], b[index + 1] - gap)
    attaining = e[:index] + [t, t + gap] + b[index + 2:]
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
    if limit is not None:
        result["max_abs_secant_v_per_s"] = str(limit)
        if segments[index][3] <= limit:
            result["status"] = "EVERY_FEASIBLE_SCHEDULE_WITHIN_CEILING"
        else:
            # A per-edge cap translates to an additional minimum gap, so
            # simultaneous feasibility is one more forward pass.
            safe = (earliest(boxes, [max(spacing, d / limit) for d in changes])
                    if limit else None)
            if safe is None:
                result["status"] = "EVERY_FEASIBLE_SCHEDULE_EXCEEDS_CEILING"
            else:
                result["status"] = "BOTH_WITHIN_AND_EXCEEDING_SCHEDULES"
                result["within_ceiling_schedule_s"] = list(map(str, safe))
    return result


def audit(receipt):
    required = {"timestamp_model", "min_adjacent_spacing_s", "ordered_samples"}
    cap = "max_abs_secant_v_per_s"
    if not isinstance(receipt, dict) or not required <= receipt.keys() <= required | {cap}:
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
                    decimal(receipt[cap]) if cap in receipt else None)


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
