#!/usr/bin/env python3
"""Certify a whole terminal-voltage window under an external slew bound.

Receipt fields: time_basis, window_s, target_v, slew_policy and samples
([{t_s, dut_voltage_v:[lo,hi]}, ...]). Use exact seconds, volts and V/s.
The policy pins max_slew_v_per_s, max_adjacent_gap_s and calibration_sha256
(the external calibration record's SHA-256). Both policy and receipt digests
must be supplied separately to the CLI.

Sample bounds must constrain true instantaneous terminal voltage at the
stated common-clock times; averaged readings need separate reconstruction.
The certified slew bound must apply throughout the submitted trace. Digests
verify identity, not calibration validity. No between-sample straight-line
assumption, extrapolation, or hardware safety determination is made.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

if __package__:
    from .audit_paired_current_dwell import BASIS, MAX_BYTES, MAX_ROWS, budget, number, unique_fields
else:
    from audit_paired_current_dwell import BASIS, MAX_BYTES, MAX_ROWS, budget, number, unique_fields


def _pair(value, label):
    if type(value) is not list or len(value) != 2:
        raise ValueError(f"expected exact bounds for {label}")
    lo, hi = map(number, value)
    if lo > hi:
        raise ValueError(f"reversed bounds for {label}")
    return lo, hi


def _digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value)


def _policy(value):
    if type(value) is not dict or value.keys() != {
        "max_slew_v_per_s", "max_adjacent_gap_s", "calibration_sha256",
    }:
        raise ValueError("expected exact SI slew/gap caps and external calibration SHA-256")
    k = number(value["max_slew_v_per_s"])
    gap = number(value["max_adjacent_gap_s"])
    calibration = value["calibration_sha256"]
    if k < 0 or gap <= 0 or not _digest(calibration):
        raise ValueError("need nonnegative slew, positive gap and external calibration SHA-256")
    canonical = f"clotho.slew-bounded-plateau.v1\n{k}\n{gap}\n{calibration}\n"
    return k, gap, sha256(canonical.encode("ascii")).hexdigest()


def policy_sha256(value):
    """Canonical digest of the supplied policy (to be frozen independently)."""
    return _policy(value)[2]


def _envelope_bounds(a, b, lo0, lo1, hi0, hi1, k, left, right):
    if not k:
        return lo0, hi0
    # The extrema of max/min of two opposing lines are at their crossing,
    # clipped to the requested segment. The tightened knot values already
    # incorporate all earlier/later anchors, not just these two.
    mid = (a + b) / 2
    t_lo = min(right, max(left, mid + (lo0 - lo1) / (2 * k)))
    t_hi = min(right, max(left, mid + (hi1 - hi0) / (2 * k)))
    return (max(lo0 - k * (t_lo - a), lo1 - k * (b - t_lo)),
            min(hi0 + k * (t_hi - a), hi1 + k * (b - t_hi)))


def audit(receipt, *, expected_policy_sha256):
    if type(receipt) is not dict or receipt.keys() != {
        "time_basis", "window_s", "target_v", "slew_policy", "samples",
    }:
        raise ValueError("expected common-clock trace, window, voltage band and slew policy")
    if receipt["time_basis"] != BASIS:
        raise ValueError("shared time coordinate must be established externally")
    k, gap, policy_id = _policy(receipt["slew_policy"])
    if policy_id != expected_policy_sha256:
        raise ValueError("slew policy differs from externally pinned SHA-256")
    start, stop = _pair(receipt["window_s"], "window_s")
    target_lo, target_hi = _pair(receipt["target_v"], "target_v")
    rows = receipt["samples"]
    if start == stop or type(rows) is not list or not 2 <= len(rows) <= MAX_ROWS:
        raise ValueError("require positive requested span and 2 to 10000 samples")
    times, lower, upper = [], [], []
    for row in rows:
        if type(row) is not dict or row.keys() != {"t_s", "dut_voltage_v"}:
            raise ValueError("expected exact t_s and dut_voltage_v rows")
        t = number(row["t_s"])
        if times and times[-1] >= t:
            raise ValueError("timestamps must strictly increase")
        lo, hi = _pair(row["dut_voltage_v"], "dut_voltage_v")
        times.append(t)
        lower.append(lo)
        upper.append(hi)

    result = {
        "scope": "CONDITIONAL_ALL_FEASIBLE_TERMINAL_VOLTAGE_PATHS_UNDER_PINNED_SLEW",
        "policy_sha256": policy_id,
        "window_s": [str(start), str(stop)],
        "status": "HOLD",
        "full_span_voltage_bounds_v": None,
    }
    if times[0] > start or times[-1] < stop:
        return dict(result, reason="WINDOW_NOT_BRACKETED")

    n = len(times)
    widths = [r - l for l, r in zip(times, times[1:])]
    segments = [i for i in range(n - 1) if times[i] < stop and start < times[i + 1]]
    for i in segments:
        if widths[i] > gap:
            return dict(result, reason="ORIGINAL_GAP_EXCEEDS_CAP",
                        first_interval_s=list(map(str, times[i:i + 2])))

    # At every knot evaluate max_j(lo_j - k * |t-t_j|) and
    # min_j(hi_j + k * |t-t_j|) in two linear sweeps. If the lower
    # exceeds upper at any knot there is no feasible bridge anywhere.
    for i in range(1, n):
        d = k * widths[i - 1]
        lower[i] = max(lower[i], lower[i - 1] - d)
        upper[i] = min(upper[i], upper[i - 1] + d)
        budget(lower[i], upper[i])
    for i in reversed(range(n - 1)):
        d = k * widths[i]
        lower[i] = max(lower[i], lower[i + 1] - d)
        upper[i] = min(upper[i], upper[i + 1] + d)
        budget(lower[i], upper[i])
    for t, lo, hi in zip(times, lower, upper):
        if lo > hi:
            return dict(result, reason="SAMPLES_CONTRADICT_SLEW_CAP", first_conflict_s=str(t))

    # If feasible the full lower and upper envelopes are each themselves
    # feasible Lipschitz trajectories, so the extremes are attainable.
    extrema = []
    for i in segments:
        a, b = times[i:i + 2]
        lo, hi = _envelope_bounds(a, b, lower[i], lower[i + 1], upper[i], upper[i + 1],
                                  k, max(a, start), min(b, stop))
        budget(lo, hi)
        extrema.append((lo, hi))
    lo, hi = min(x[0] for x in extrema), max(x[1] for x in extrema)
    result.update(full_span_voltage_bounds_v=[str(lo), str(hi)], segment_count=len(segments))
    if target_lo <= lo and hi <= target_hi:
        return dict(result, status="QUALIFIED")
    return dict(result, reason="FEASIBLE_EXCURSION_OUTSIDE_TARGET")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--expected-policy-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        with args.receipt.open("rb") as handle:
            raw = handle.read(MAX_BYTES + 1)
        if not 0 < len(raw) <= MAX_BYTES or sha256(raw).hexdigest() != args.expected_sha256:
            raise ValueError("receipt length or pinned SHA-256 mismatch")
        result = audit(json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields),
                       expected_policy_sha256=args.expected_policy_sha256)
    except (OSError, ValueError, RecursionError) as exc:
        print(json.dumps({"status": "HOLD", "reason": str(exc)}, sort_keys=True))
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "QUALIFIED" else 2


if __name__ == "__main__":
    raise SystemExit(main())
