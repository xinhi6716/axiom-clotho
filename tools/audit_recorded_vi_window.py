#!/usr/bin/env python3
"""Clip recorded affine V–I energy to a window without bridging long gaps."""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import sys

if __package__:
    from .audit_recorded_vi_energy import segment_energy
    from .audit_weighted_mean_power import decimal, unique_pairs
else:
    from audit_recorded_vi_energy import segment_energy
    from audit_weighted_mean_power import decimal, unique_pairs


FIELDS = {"pairing", "ordered_time_voltage_current_samples", "analysis_window_s", "max_adjacent_gap_s"}
CAP = 2_600_000


def audit(receipt):
    if not isinstance(receipt, dict) or set(receipt) != FIELDS:
        raise ValueError("expected paired samples, analysis window, and exact gap cap")
    if receipt["pairing"] != "EXTERNALLY_ESTABLISHED_COMMON_TIMEPOINTS":
        raise ValueError("paired common timepoints must be externally established")
    window = receipt["analysis_window_s"]
    if not isinstance(window, list) or len(window) != 2:
        raise ValueError("expected exact [start_s,end_s] analysis window")
    lo, hi = map(decimal, window)
    cap = decimal(receipt["max_adjacent_gap_s"])
    if lo >= hi or cap <= 0:
        raise ValueError("analysis duration and gap cap must be positive")
    src = receipt["ordered_time_voltage_current_samples"]
    if not isinstance(src, list) or not 2 <= len(src) <= 10_000:
        raise ValueError("provide 2–10000 [time_s,V,A] samples")
    rows = []
    for x in src:
        if not isinstance(x, list) or len(x) != 3:
            raise ValueError("expected [time_s,V,A] samples")
        rows.append(tuple(map(decimal, x)))
    allowed = long_gap = positive = negative = Fraction(0)
    n_used = n_omitted = 0
    for (t0, v0, i0), (t1, v1, i1) in zip(rows, rows[1:]):
        dt = t1 - t0
        if dt <= 0:
            raise ValueError("timestamps must increase strictly in recorded order")
        a, b = max(lo, t0), min(hi, t1)
        if a >= b:
            continue
        if dt > cap:
            long_gap += b - a
            n_omitted += 1
            continue
        x, y = (a - t0) / dt, (b - t0) / dt
        dv, di = v1 - v0, i1 - i0
        p, n, _ = segment_energy(v0 + x*dv, i0 + x*di, v0 + y*dv, i0 + y*di, b - a)
        positive += p
        negative += n
        allowed += b - a
        n_used += 1
        if max(positive.numerator.bit_length(), positive.denominator.bit_length(),
               negative.numerator.bit_length(), negative.denominator.bit_length()) > 6000:
            raise ValueError("exact accumulated energy exceeded arithmetic budget")
    duration = hi - lo
    outside = duration - allowed - long_gap
    signed = positive - negative
    return {
        "scope": "GAP_ADMITTED_RECORDED_INTERPOLANT_ONLY_NOT_ANALOG_ENERGY",
        "window_duration_s": str(duration),
        "admitted_duration_s": str(allowed),
        "over_gap_duration_s": str(long_gap),
        "outside_sample_span_duration_s": str(outside),
        "admitted_segment_count": n_used,
        "over_gap_segment_count": n_omitted,
        "admitted_signed_energy_j": str(signed) if allowed else None,
        "admitted_positive_energy_j": str(positive) if allowed else None,
        "admitted_negative_energy_magnitude_j": str(negative) if allowed else None,
        "complete_window_signed_energy_j": str(signed) if allowed == duration else None,
        "complete_interpolant_coverage": allowed == duration,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    try:
        with args.receipt.open("rb") as stream:
            raw = stream.read(CAP + 1)
        if len(raw) > CAP:
            raise ValueError("oversized V–I window receipt")
        report = audit(json.loads(raw, object_pairs_hook=unique_pairs))
    except (OSError, ValueError, RecursionError) as exc:
        print(f"invalid V–I window receipt: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, sort_keys=True))
    return int(not report["complete_interpolant_coverage"])


if __name__ == "__main__":
    raise SystemExit(main())
